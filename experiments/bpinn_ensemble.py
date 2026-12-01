import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array
from matplotlib import pyplot as plt
from ml_collections import ConfigDict

from hb.models import load_model
from hb.train import train, train_hmc
from hb.utils.data_utils import (
    f_laplace_fn,
    get_path,
    get_polar_angle_2D,
    get_polar_field_2D,
)
from hb.utils.exp_utils import calc_res
from hb.utils.gp_utils import Dataset
from hb.utils.plot_utils import plt_bnd_obs, plt_obs, print_physics

jax.config.update("jax_enable_x64", True)


def predict_from_params(
    params_list: list[Array] | Array, cfg: ConfigDict, X_test: Array
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boundary potentials and harmonically extended fields from network weights.

    Returns:
        preds (np.ndarray): Boundary potentials of shape (S, circ_res)
        B_preds (np.ndarray): Field at the evaluation points of shape (S, N, 2)
        dB_polar (np.ndarray): Polar field on the boundary of shape (S, 2, circ_res)
    """
    n_samples = len(params_list)
    preds = np.zeros((n_samples, cfg.data.circ_res))
    B_preds = np.zeros(
        (
            n_samples,
            cfg.data.circ_res_2d if cfg.data.arbitrary else cfg.data.circ_res,
            2,
        )
    )
    dB_polar = np.zeros((n_samples, 2, cfg.data.circ_res))

    for i in range(n_samples):
        msp_predict = load_model(params_list[i], cfg.arch)
        # For comparison move predicted potential curve to dphi
        dphi_offset = msp_predict(X_test[0:1])[0]
        preds[i] = msp_predict(X_test[: cfg.data.circ_res]) - dphi_offset

        if cfg.data.arbitrary:
            # Predictions inside domain
            B_preds_all = f_laplace_fn(preds[i], X_test, cfg.data.n_modes)
            B_preds[i] = B_preds_all[cfg.data.circ_res :]
            dB_preds_bnd = B_preds_all[: cfg.data.circ_res]
            dB_polar[i] = get_polar_field_2D(dB_preds_bnd, X_test[: cfg.data.circ_res])

        else:
            B_preds[i] = f_laplace_fn(preds[i], X_test, cfg.data.n_modes)
            dB_polar[i] = get_polar_field_2D(B_preds[i], X_test)

    return preds, B_preds, dB_polar


def run_exp_pinn(
    cfg: ConfigDict,
    training_set: Dataset,
    ground_truth_set: Dataset,
    X_test: Array,
    idx_obs: Array,
    ffolder: str,
    results: dict[str, Array],
    key: Array,
    mode: str = "pinn",
    stats: bool = False,
    return_preds: bool = False,
) -> dict[str, Array] | tuple[dict[str, Array], dict[str, tuple]]:
    results["runtime_model"] = 0
    start_time = time.time()
    params_list = []
    for _ in range(cfg.eval.n_ensemble):
        key, pinn_key = jr.split(key, num=2)
        cfg.arch.seed = int(jr.randint(pinn_key, (1,), 0, 1000)[0])
        print(f"===== ARCH SEED: {cfg.arch.seed} =====")
        start_time_model = time.time()
        train(cfg)
        results["runtime_model"] += time.time() - start_time_model
        params_list.append(jnp.load(get_path(cfg) / "params.npy"))

    preds, B_preds, dB_polar = predict_from_params(params_list, cfg, X_test)

    results["runtime"] = time.time() - start_time
    results["runtime_model"] /= cfg.eval.n_ensemble

    # Calculate results
    results = calc_res(
        B_preds[:, idx_obs],
        jnp.array(training_set.Y),
        jnp.array(ground_truth_set.Y[idx_obs]),
        dB_polar,
        cfg.eval.cov_bins,
        results,
    )

    # Plotting predictions in x- and y-directions
    if stats:
        print(f"MSE (PINN): {results['mse'].mean():.4f}")
        print_physics(dB_polar, ground_truth_set.Y_polar)

        if cfg.data.arbitrary:
            for i in range(2):
                plt_obs(
                    ground_truth_set.X,
                    ground_truth_set.Y[:, i],
                    c_obs=training_set.X,
                    dphi_ensemble=B_preds[..., i],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                    ffolder=ffolder,
                    fname=f"{mode}_{['Bx', 'By'][i]}_2d",
                )
        else:
            plt_bnd_obs(
                get_polar_angle_2D(training_set.X),
                training_set.U,
                get_polar_angle_2D(ground_truth_set.X),
                ground_truth_set.U,
                dphi_ensemble=preds,
                c="g",
                label=r"$\psi(\theta)$",
                ffolder=ffolder,
                fname=f"{mode}_msp",
            )

            for i in range(2):
                plt_bnd_obs(
                    get_polar_angle_2D(training_set.X),
                    training_set.Y[:, i],
                    get_polar_angle_2D(ground_truth_set.X),
                    ground_truth_set.Y[:, i],
                    dphi_ensemble=B_preds[..., i],
                    c=["y", "b"][i],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                    ffolder=ffolder,
                    fname=f"{mode}_B{['x', 'y'][i]}",
                )

    if return_preds:
        return results, {"": (B_preds, dB_polar)}
    return results


def run_exp_hmc(
    cfg: ConfigDict,
    training_set: Dataset,
    ground_truth_set: Dataset,
    X_test: Array,
    idx_obs: Array,
    ffolder: str,
    results: dict[str, Array],
    key: Array,
    mode: str = "hmc",
    stats: bool = False,
    return_preds: bool = False,
) -> dict[str, Array] | tuple[dict[str, Array], dict[str, tuple]]:

    results["runtime_model"] = 0
    arch_seeds = []
    # Pretraining of chain starting points
    for _ in range(cfg.train.n_chains):
        key, pinn_key = jr.split(key, num=2)
        cfg.arch.seed = int(jr.randint(pinn_key, (1,), 0, 1000)[0])
        arch_seeds.append(cfg.arch.seed)
        print(f"===== ARCH SEED: {cfg.arch.seed} =====")
        train(cfg)

    # Start HMC from parameters of trained PINN
    if cfg.data.noise == 1e-3:
        cfg.scalings.lambs.mse = 0.5
    elif cfg.data.noise == 1e-2:
        cfg.scalings.lambs.mse = 10
    elif cfg.data.noise == 0.05:
        cfg.scalings.lambs.mse = 400
    else:
        msg = f"Noise level {cfg.data.noise} not implemented for scaling of likelihood."
        raise NotImplementedError(msg)
    start_time = time.time()
    start_time_model = time.time()
    chain = train_hmc(cfg, arch_seeds)
    results["runtime_model"] += time.time() - start_time_model

    preds, B_preds, dB_polar = predict_from_params(chain, cfg, X_test)

    results["runtime"] = time.time() - start_time

    # Calculate results
    results = calc_res(
        B_preds[:, idx_obs],
        jnp.array(training_set.Y),
        jnp.array(ground_truth_set.Y[idx_obs]),
        dB_polar,
        cfg.eval.cov_bins,
        results,
    )

    # Plotting predictions in x- and y-directions
    if stats:
        # Create calibration plot
        plt.clf()
        # Calibration curve
        plt.plot(
            [0, 1],
            [0, 1],
            "k--",
            alpha=0.5,
            label="Perfect calibration",
        )
        plt.plot(
            np.linspace(0.1, 0.9, 10),
            results["cov"],
            "o-",
            label="Observed",
        )
        plt.xlabel("Expected Coverage")
        plt.ylabel("Observed Coverage")
        plt.title("Calibration Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])

        plt.savefig(
            ffolder / f"calibration_curve_{mode}.jpg",
            bbox_inches="tight",
        )
        plt.close()

        print(f"MSE (HMC): {results['mse'].mean():.4f}")
        print_physics(dB_polar, ground_truth_set.Y_polar)

        if cfg.data.arbitrary:
            for i in range(2):
                plt_obs(
                    ground_truth_set.X,
                    ground_truth_set.Y[:, i],
                    c_obs=training_set.X,
                    dphi_ensemble=B_preds[..., i],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                    ffolder=ffolder,
                    fname=f"{mode}_{['Bx', 'By'][i]}_2d",
                )
        else:
            plt_bnd_obs(
                get_polar_angle_2D(training_set.X),
                training_set.U,
                get_polar_angle_2D(ground_truth_set.X),
                ground_truth_set.U,
                dphi_ensemble=preds,
                c="g",
                label=r"$\psi(\theta)$",
                ffolder=ffolder,
                fname=f"{mode}_msp",
            )

            for i in range(2):
                plt_bnd_obs(
                    get_polar_angle_2D(training_set.X),
                    training_set.Y[:, i],
                    get_polar_angle_2D(ground_truth_set.X),
                    ground_truth_set.Y[:, i],
                    dphi_ensemble=B_preds[..., i],
                    c=["y", "b"][i],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                    ffolder=ffolder,
                    fname=f"{mode}_B{['x', 'y'][i]}",
                )

    if return_preds:
        return results, {"": (B_preds, dB_polar)}
    return results
