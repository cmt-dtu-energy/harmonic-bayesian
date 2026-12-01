import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array
from ml_collections import ConfigDict

from hb.models import load_model
from hb.train import train, train_hmc
from hb.utils.data_utils import (
    Dataset,
    f_laplace_fn,
    get_polar_angle_2D,
    get_polar_field_2D,
)
from hb.utils.exp_utils import calc_res, get_exp_data
from hb.utils.plot_utils import mcmc_multichain_trace_gif

jax.config.update("jax_enable_x64", True)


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
) -> None:
    # Train PINN to match field observation
    arch_seeds = []
    if cfg.arch.pretrained:
        if stats:
            print("Pretraining model...")
        for _ in range(cfg.train.n_chains):
            key, pinn_key = jr.split(key, num=2)
            cfg.arch.seed = int(jr.randint(pinn_key, (1,), 0, 1000)[0])
            train(cfg)
            arch_seeds.append(cfg.arch.seed)
    else:
        arch_seeds = None

    ### Actual HMC training ###
    chain = train_hmc(cfg, arch_seeds)

    # Calculate results
    # results = calc_res(
    #     B_preds[:, idx_obs],
    #     np.array(training_set.Y),
    #     np.array(ground_truth_set.Y[idx_obs]),
    #     dB_polar,
    #     cfg.eval.cov_bins,
    #     results,
    # )

    if stats:
        skip = 5  # Thinning factor
        n_ensemble = (
            (cfg.train.mcmc_steps - cfg.train.burn_in) * cfg.train.n_chains
        ) // skip

        preds = np.zeros((n_ensemble, cfg.data.circ_res))
        B_preds = np.zeros(
            (
                n_ensemble,
                cfg.data.circ_res_2d if cfg.data.arbitrary else cfg.data.circ_res,
                2,
            )
        )
        dB_polar = np.zeros((n_ensemble, 2, cfg.data.circ_res))

        for i in range(n_ensemble):
            params = chain[::skip][i]
            msp_predict = load_model(params, cfg.arch)
            # For comparison move predicted potential curve to dphi
            dphi_offset = msp_predict(X_test[0:1])
            preds[i] = msp_predict(X_test[: cfg.data.circ_res]) - dphi_offset

            if cfg.data.arbitrary:
                # Predictions inside domain
                B_preds_all = f_laplace_fn(preds[i], X_test, cfg.data.n_modes)
                B_preds[i] = B_preds_all[cfg.data.circ_res :]
                dB_preds_bnd = B_preds_all[: cfg.data.circ_res]
                dB_polar[i] = get_polar_field_2D(
                    dB_preds_bnd, X_test[: cfg.data.circ_res]
                )

            else:
                B_preds[i] = f_laplace_fn(preds[i], X_test, cfg.data.n_modes)
                dB_polar[i] = get_polar_field_2D(B_preds[i], X_test)

        for i in range(2):
            mcmc_multichain_trace_gif(
                samples=B_preds[: n_ensemble - n_ensemble % cfg.train.n_chains, :, i],
                n_chains=cfg.train.n_chains,
                theta_obs=get_polar_angle_2D(training_set.X),
                dphi_obs=training_set.Y[:, i],
                theta=get_polar_angle_2D(ground_truth_set.X),
                dphi=ground_truth_set.Y[:, i],
                filename="trace_multichain_B" + ["x", "y"][i] + ".gif",
                fps=20,
                min_alpha=0.05,
                max_alpha=0.9,
                figsize=(6, 2),
                label=[r"$F_{x}(\theta)$", r"$F_{y}(\theta)$"][i],
                y_max=1,
                ffolder=ffolder,
            )


if __name__ == "__main__":
    stats = True
    seed = 0
    modes = "hmc"

    for percentage in [0.05]:  # [0.01, 0.05, 0.1, 0.2]:
        for noise in [1e-2]:  # [1e-3, 1e-2, 5e-2]:
            for size_seg in [20]:
                if size_seg == 20 and percentage == 0.01:
                    continue
                for data_type in ["db"]:  # ["db", "db_2d", "fn"]:
                    key, mask_key = jr.split(jr.PRNGKey(seed), num=2)
                    print(
                        "===== SETUP: ",
                        f"Percentage={percentage}, noise={noise}, seg={size_seg}, ",
                        f"data_type={data_type}, seed={seed}",
                        " =====",
                    )
                    if "db" in data_type:
                        for field_idx in [10]:  # range(15):
                            data = get_exp_data(
                                mask_key,
                                percentage=percentage,
                                noise=noise,
                                size_seg=size_seg,
                                data_type=data_type,
                                field_idx=field_idx,
                                plotting=stats,
                            )

                            run_exp_hmc(*data, key=key, mode=modes, stats=stats)
