"""Re-evaluate the magnetic-field experiments on held-out points.

Every setup in ``output/results.pkl`` is rebuilt from its stored seed. Trained PINN
ensembles and HMC chains are loaded from disk (never retrained) and GPs are refitted.
Metrics are computed against the noise-free MagTense field at the points that were
not observed, see ``calc_res_eval``.
"""

import argparse
import copy
import warnings
from pathlib import Path

import bpinn_ensemble
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pandas as pd
from bayesian_inference import run_exp_gp
from bpinn_ensemble import run_exp_hmc, run_exp_pinn

from hb.utils.data_utils import get_path
from hb.utils.exp_utils import calc_res_eval, get_exp_data

SETUP_KEYS = ["data", "percentage", "noise", "size_seg", "field_idx"]
MODES = ["pinn", "hmc", "standard", "curl-free", "div-free", "curl-free-msp"]


def load_only_train(cfg) -> None:
    """Replacement of ``train`` that refuses to retrain a missing PINN."""
    if not (get_path(cfg) / "params.npy").exists():
        msg = f"Missing PINN parameters: {get_path(cfg)}"
        raise FileNotFoundError(msg)


def load_only_train_hmc(cfg, arch_seeds=None) -> jnp.ndarray:
    """Replacement of ``train_hmc`` that refuses to resample a missing chain."""
    cfg.arch.setup = "bayes-hmc-msp-circ"
    chain_path = get_path(cfg) / "chain.npy"
    if not chain_path.exists():
        msg = f"Missing HMC chain: {chain_path}"
        raise FileNotFoundError(msg)
    return jnp.load(chain_path)


bpinn_ensemble.train = load_only_train
bpinn_ensemble.train_hmc = load_only_train_hmc


def to_numpy(value):
    return np.asarray(value) if isinstance(value, jnp.ndarray) else value


def predict_setup(row: pd.Series, modes: list[str], n_gp: int):
    """Rebuild a setup from its seed and return the predictions of every mode.

    Returns:
        data (tuple): Output of ``get_exp_data``
        outputs (dict): mode -> (results, {suffix: (field samples, polar samples)})
    """
    seed = int(row["seed"])
    field_idx = -1 if row["field_idx"] == "fn" else int(row["field_idx"])
    key, mask_key = jr.split(jr.PRNGKey(seed), num=2)
    data = get_exp_data(
        mask_key,
        percentage=row["percentage"],
        noise=row["noise"],
        size_seg=int(row["size_seg"]),
        data_type=row["data"],
        field_idx=field_idx,
        plotting=False,
    )
    cfg, *inputs, base = data

    outputs = {}
    for mode in modes:
        print(f"===== MODE: {mode} =====")
        run_exp = {"pinn": run_exp_pinn, "hmc": run_exp_hmc}.get(mode, run_exp_gp)
        cfg_mode = copy.deepcopy(cfg)
        cfg_mode.eval.n_samples_GP = n_gp
        outputs[mode] = run_exp(
            cfg_mode,
            *inputs,
            dict(base, mode=mode, seed=seed),
            key=key,
            mode=mode,
            stats=False,
            return_preds=True,
        )

    return data, outputs


def eval_setup(row: pd.Series, df_old: pd.DataFrame, modes: list[str], n_gp: int):
    data, outputs = predict_setup(row, modes, n_gp)
    cfg, _, gt_set, _, idx_obs, _, base = data
    idx_eval = np.setdiff1d(np.arange(gt_set.Y.shape[0]), np.asarray(idx_obs))
    y_true = jnp.asarray(gt_set.Y)[idx_eval]

    rows = []
    for mode, (results, preds) in outputs.items():
        # Reproduction check: observed-point MSE of the original run
        old = df_old[
            (df_old["mode"] == mode)
            & np.all([df_old[k] == row[k] for k in SETUP_KEYS], axis=0)
        ]
        mse_obs = float(np.mean(results["mse"]))
        mse_old = float(np.mean(old["mse"].values[0])) if len(old) else np.nan
        # Regenerated HMC chains are not bit-identical to the original ones (hardware,
        # JAX version), so a difference is reported but does not stop the evaluation
        if mode in ["pinn", "hmc"] and not np.isclose(mse_obs, mse_old, rtol=1e-3):
            warnings.warn(
                f"{mode}: observed MSE {mse_obs:.3e} differs from the stored "
                f"{mse_old:.3e}; results may differ slightly from the paper",
                stacklevel=2,
            )

        out = {k: results[k] for k in [*base, "mode", "seed"]}
        # Runtimes of the original runs (PINN and HMC are only loaded here)
        for k in ["runtime", "runtime_model"]:
            out[k] = float(old[k].values[0]) if len(old) else np.nan
        out["runtime_eval"] = results["runtime"]
        out["mse_obs"], out["mse_obs_old"] = mse_obs, mse_old
        out["n_eval"] = len(idx_eval)
        for suffix, (y_pred, y_polar) in preds.items():
            calc_res_eval(
                jnp.asarray(y_pred)[:, idx_eval],
                y_true,
                jnp.asarray(y_polar),
                jnp.asarray(gt_set.Y_polar),
                cfg.eval.cov_bins,
                out,
                suffix,
            )
        rows.append({k: to_numpy(v) for k, v in out.items()})

    return rows


def shard_path(out_path: Path, shard: int) -> Path:
    return out_path.with_name(f"{out_path.stem}_{shard}{out_path.suffix}")


def merge_shards(out_path: Path) -> None:
    """Combine ``<out>_<i>.pkl`` shard files (and their failure logs) into ``out``."""
    files = sorted(out_path.parent.glob(f"{out_path.stem}_[0-9]*{out_path.suffix}"))
    if not files:
        msg = f"No shard files matching {out_path.stem}_<i>{out_path.suffix}"
        raise FileNotFoundError(msg)
    df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=[*SETUP_KEYS, "mode"], keep="last")
    df.to_pickle(out_path)
    print(f"Merged {len(files)} shards into {out_path.name}: {len(df)} rows.")

    failed = sorted(out_path.parent.glob(f"{out_path.stem}_[0-9]*.failed.txt"))
    if failed:
        lines = [line for f in failed for line in f.read_text().splitlines()]
        out_path.with_suffix(".failed.txt").write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} failed setups listed in {out_path.stem}.failed.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["db", "db_2d"])
    parser.add_argument("--field-idx", nargs="+", type=int, default=None)
    parser.add_argument("--percentage", nargs="+", type=float, default=None)
    parser.add_argument("--noise", nargs="+", type=float, default=None)
    parser.add_argument("--size-seg", nargs="+", type=int, default=None)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--n-samples-gp", type=int, default=100)
    parser.add_argument("--out", default="results_eval.pkl")
    # Split the setups over jobs, e.g. an LSF job array with --shard $LSB_JOBINDEX
    parser.add_argument("--shard", type=int, default=1, help="1-based shard index")
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--merge", action="store_true", help="Merge shard files into --out and exit"
    )
    args = parser.parse_args()

    output_folder = Path(__file__).parent.resolve() / ".." / "output"
    out_path = output_folder / args.out

    if args.merge:
        merge_shards(out_path)
        raise SystemExit

    if args.n_shards > 1:
        out_path = shard_path(out_path, args.shard)
    df_old = pd.read_pickle(output_folder / "results.pkl")

    setups = df_old[(df_old["mode"] == "pinn") & df_old["data"].isin(args.data)]
    for col, values in [
        ("field_idx", args.field_idx),
        ("percentage", args.percentage),
        ("noise", args.noise),
        ("size_seg", args.size_seg),
    ]:
        if values is not None:
            setups = setups[setups[col].isin(values)]
    # Every n-th setup, so slow (db_2d) and fast (db) setups mix across shards
    setups = setups.iloc[args.shard - 1 :: args.n_shards]

    df_eval = pd.read_pickle(out_path) if out_path.exists() else pd.DataFrame()
    print(f"{len(setups)} setups, {len(df_eval)} rows already evaluated.")

    for i, (_, row) in enumerate(setups.iterrows()):
        done_modes = []
        if len(df_eval):
            done = df_eval[np.all([df_eval[k] == row[k] for k in SETUP_KEYS], axis=0)]
            done_modes = done["mode"].tolist()
        modes = [m for m in args.modes if m not in done_modes]
        if not modes:
            continue

        print(
            f"===== [{i + 1}/{len(setups)}] ",
            ", ".join(f"{k}={row[k]}" for k in SETUP_KEYS),
            " =====",
        )
        try:
            new_rows = eval_setup(row, df_old, modes, args.n_samples_gp)
        except Exception as e:  # noqa: BLE001
            # Log and continue so one failing setup does not stop a long run
            print(f"FAILED: {e!r}")
            with Path.open(out_path.with_suffix(".failed.txt"), "a") as file:
                setup = ", ".join(f"{k}={row[k]}" for k in SETUP_KEYS)
                file.write(f"{setup}, seed={row['seed']}: {e!r}\n")
            continue
        df_eval = pd.concat([df_eval, pd.DataFrame(new_rows)], ignore_index=True)
        df_eval.to_pickle(out_path)
