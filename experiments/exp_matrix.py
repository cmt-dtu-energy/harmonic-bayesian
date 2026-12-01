import argparse
from pathlib import Path

import jax.random as jr
import pandas as pd
from bayesian_inference import run_exp_gp
from bpinn_ensemble import run_exp_hmc, run_exp_pinn

from hb.utils.exp_utils import get_exp_data


def single_run(
    percentage: float,
    noise: float,
    size_seg: int,
    data_type: str,
    field_idx: int,
    modes: list,
    res: pd.DataFrame,
    stats: bool,
    output_folder: Path,
    seed_in: int | None = None,
) -> pd.DataFrame:
    if seed_in is None:
        pkl_path = output_folder / "results.pkl"
        if pkl_path.exists():
            df = pd.read_pickle(pkl_path)
            df = df[df["data"] == data_type]
            df = df[df["percentage"] == percentage]
            df = df[df["noise"] == noise]
            df = df[df["size_seg"] == size_seg]
            df = df[df["field_idx"] == field_idx]
            df = df[df["mode"] == "pinn"]
            seed = int(df["seed"].values[0])
        else:
            seed = 0
    else:
        seed = seed_in

    print(
        "===== SETUP: ",
        f"Percentage={percentage}, noise={noise}, seg={size_seg}, ",
        f"data_type={data_type}, seed={seed}",
        " =====",
    )
    key, mask_key = jr.split(jr.PRNGKey(seed), num=2)
    data = get_exp_data(
        mask_key,
        percentage=percentage,
        noise=noise,
        size_seg=size_seg,
        data_type=data_type,
        field_idx=field_idx,
        plotting=stats,
    )
    # Save seed for reproducibility
    data[-1]["seed"] = seed

    for mode in modes:
        print(f"===== MODE: {mode} =====")
        if mode == "pinn":
            run_exp = run_exp_pinn
        elif mode == "hmc":
            run_exp = run_exp_hmc
        else:
            run_exp = run_exp_gp
        data[-1]["mode"] = mode
        res.loc[len(res)] = run_exp(*data, key=key, mode=mode, stats=stats)

    return res


if __name__ == "__main__":
    output_folder = Path(__file__).parent.resolve() / ".." / "output"
    if not output_folder.exists():
        output_folder.mkdir(parents=True, exist_ok=True)

    res = pd.DataFrame(
        [],
        columns=[
            "mode",
            "noise",
            "percentage",
            "size_seg",
            "data",
            "field_idx",
            "div",
            "curl",
            "mse",
            "mae_rel",
            "div_fourier",
            "curl_fourier",
            "mse_fourier",
            "mae_rel_fourier",
            "cov",
            "cov_fourier",
            "runtime_model",
            "runtime",
            "seed",
        ],
    )
    # E.g. `python exp_matrix.py --modes hmc` regenerates only the HMC chains
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["pinn", "hmc", "standard", "curl-free", "div-free", "curl-free-msp"],
    )
    modes = parser.parse_args().modes

    # res = single_run(
    #     percentage=0.1,
    #     noise=1e-3,
    #     size_seg=20,
    #     data_type="db",
    #     field_idx=3,
    #     modes=modes,
    #     res=res,
    #     stats=True,
    #     output_folder=output_folder,
    # )
    # print(res)

    stats = False
    seed = 0
    for percentage in [0.01, 0.05, 0.1, 0.2]:
        for noise in [1e-3, 1e-2, 5e-2]:
            for size_seg in [1, 20]:
                if size_seg == 20 and percentage == 0.01:
                    continue
                for data_type in ["db", "db_2d", "fn"]:
                    for field_idx in range(15):
                        seed += 1
                        if data_type == "fn" and field_idx > 0:
                            continue
                        if data_type != "fn" and (field_idx < 6 or field_idx > 10):
                            continue

                        try:
                            res = single_run(
                                percentage,
                                noise,
                                size_seg,
                                data_type,
                                -1 if data_type == "fn" else field_idx,
                                modes,
                                res,
                                stats,
                                output_folder,
                                seed,
                            )
                        except Exception as e:
                            print(
                                f"Error in setup: percentage={percentage}, "
                                f"noise={noise}, size_seg={size_seg}, "
                                f"data_type={data_type}, field_idx={field_idx}, "
                                f"seed={seed}, mode={modes}"
                            )
                            print(e)
    res.to_pickle(output_folder / "results_fn.pkl")
