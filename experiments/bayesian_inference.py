import time

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array
from ml_collections import ConfigDict

from hb.utils.data_utils import (
    Dataset,
    collocation_pts,
    f_laplace_field_fn,
    get_circular_data,
    get_polar_angle_2D,
    get_polar_field_2D,
)
from hb.utils.exp_utils import calc_res
from hb.utils.gp_utils import fit_and_predict, get_optimiser
from hb.utils.plot_utils import plt_bnd_obs, plt_obs, print_params, print_physics

jax.config.update("jax_enable_x64", True)


def run_exp_gp(
    cfg: ConfigDict,
    training_set: Dataset,
    ground_truth_set: Dataset,
    X_test: Array,
    idx_obs: Array,
    ffolder: str,
    results: dict[str, Array],
    key: Array,
    mode: str,
    stats: bool = False,
    return_preds: bool = False,
) -> dict[str, Array] | tuple[dict[str, Array], dict[str, tuple]]:
    key, gp_key, gp_key_x, gp_key_y = jr.split(key, num=4)
    initial_params = {
        "log_lengthscale": jnp.zeros(2),
        "log_variance": jnp.log(1.0),
        "log_likelihood_variance": jnp.log(1.0),
    }
    start_time = time.time()
    if "standard" in mode:
        params_x, _, predictions_x, _ = fit_and_predict(
            params=initial_params,
            training_set=Dataset(X=training_set.X, Y=training_set.Y[:, 0:1]),
            X_test=X_test,
            optimiser=get_optimiser(cfg.optim.optimizer, cfg.optim.learning_rate),
            num_epochs=cfg.optim.num_epochs,
            num_samples=cfg.eval.n_samples_GP,
            mode=mode,
            key=gp_key_x,
            printing=stats,
        )

        params_y, _, predictions_y, _ = fit_and_predict(
            params=initial_params,
            training_set=Dataset(X=training_set.X, Y=training_set.Y[:, 1:2]),
            X_test=X_test,
            optimiser=get_optimiser(cfg.optim.optimizer, cfg.optim.learning_rate),
            num_epochs=cfg.optim.num_epochs,
            num_samples=cfg.eval.n_samples_GP,
            mode=mode,
            key=gp_key_y,
            printing=stats,
        )
        results["runtime_model"] = time.time() - start_time

        B_preds_all = jnp.array(
            [
                jnp.concatenate([Bx.Y, By.Y], axis=-1)
                for Bx, By in zip(predictions_x, predictions_y, strict=True)
            ]
        )

    elif "msp" in mode:
        # Test points
        X_2d = collocation_pts(cfg.eval.res_s, cfg.data.lim, indexing="ij")
        # Reconstruction with 2d scalar potential
        params, _, predictions, _ = fit_and_predict(
            params=initial_params,
            training_set=Dataset(X=training_set.X, Y=-jnp.array(training_set.Y)),
            X_test=X_2d,
            optimiser=get_optimiser(cfg.optim.optimizer, cfg.optim.learning_rate),
            num_epochs=cfg.optim.num_epochs,
            num_samples=cfg.eval.n_samples_GP,
            mode=mode,
            key=gp_key,
            printing=stats,
        )
        results["runtime_model"] = time.time() - start_time

        phi_area = jnp.array([sample.U for sample in predictions]).reshape(
            cfg.eval.n_samples_GP, cfg.eval.res_s, cfg.eval.res_s
        )
        step_size = jnp.abs(cfg.data.lim[0] - cfg.data.lim[1]) / cfg.eval.res_s
        B_preds_all = jnp.array(
            [
                get_circular_data(
                    X_test,
                    jnp.stack(
                        (
                            (-1) * jnp.gradient(phi_area[i], step_size, axis=0),
                            (-1) * jnp.gradient(phi_area[i], step_size, axis=1),
                        ),
                        axis=0,
                    ),
                    cfg.eval.res_s,
                    cfg.data.lim,
                )
                for i in range(cfg.eval.n_samples_GP)
            ]
        )

    else:
        params, _, predictions, _ = fit_and_predict(
            params=initial_params,
            training_set=training_set,
            X_test=X_test,
            optimiser=get_optimiser(cfg.optim.optimizer, cfg.optim.learning_rate),
            num_epochs=cfg.optim.num_epochs,
            num_samples=cfg.eval.n_samples_GP,
            mode=mode,
            key=gp_key,
            printing=stats,
        )
        results["runtime_model"] = time.time() - start_time
        B_preds_all = jnp.array([sample.Y for sample in predictions])

    if stats:
        if "standard" in mode:
            print_params(params_x)
            print_params(params_y)
            for i in range(min(3, cfg.eval.n_samples_GP)):
                plt_obs(
                    X_test[cfg.data.circ_res :] if cfg.data.arbitrary else X_test,
                    predictions_y[i].Y[cfg.data.circ_res :, 0]
                    if cfg.data.arbitrary
                    else predictions_y[i].Y[:, 0],
                    label=r"$F_y(\theta)$",
                    ffolder=ffolder,
                    fname=f"{mode}_B_y_GP{i}",
                )
        else:
            print_params(params)

    # Predictions inside domain
    if cfg.data.arbitrary:
        # Predictions at boundary
        dB_preds_bnd = B_preds_all[:, : cfg.data.circ_res]
        X_test_bnd = X_test[: cfg.data.circ_res]

        dB_polar = jax.vmap(get_polar_field_2D, in_axes=(0, None))(
            dB_preds_bnd, X_test_bnd
        )

        dB_fourier_bnd = jax.vmap(f_laplace_field_fn, in_axes=(0, None, None))(
            -dB_polar[:, 0],
            X_test_bnd,
            cfg.data.n_modes,
        )

        dB_polar_fourier = jax.vmap(get_polar_field_2D, in_axes=(0, None))(
            dB_fourier_bnd, X_test_bnd
        )

        dB_preds = B_preds_all[:, cfg.data.circ_res :]
        X_test_2d = X_test[cfg.data.circ_res :]

        # Harmonic extension into the domain from the Fourier coefficients of the
        # radial field on the (uniformly sampled) boundary
        dB_fourier = jax.vmap(f_laplace_field_fn, in_axes=(0, None, None))(
            -dB_polar[:, 0],
            X_test_2d,
            cfg.data.n_modes,
        )

    else:
        dB_preds = B_preds_all
        dB_polar = jax.vmap(get_polar_field_2D, in_axes=(0, None))(dB_preds, X_test)
        dB_fourier = jax.vmap(f_laplace_field_fn, in_axes=(0, None, None))(
            -dB_polar[:, 0],
            X_test,
            cfg.data.n_modes,
        )
        dB_polar_fourier = jax.vmap(get_polar_field_2D, in_axes=(0, None))(
            dB_fourier, X_test
        )
    results["runtime"] = time.time() - start_time

    # Polar components on the circular boundary
    y_polar = [dB_polar, dB_polar_fourier]
    # Predictions of the method
    y = [dB_preds, dB_fourier]

    # Calculate results
    for i, suffix in enumerate(["", "_fourier"]):
        results = calc_res(
            y[i][:, idx_obs],
            training_set.Y,
            ground_truth_set.Y[idx_obs],
            y_polar[i],
            cfg.eval.cov_bins,
            results,
            suffix,
        )

    # Plotting predictions in x- and y-directions
    if stats:
        print(
            f"MSE (GP, GP + Fourier): {results['mse'].mean():.4f}, ",
            f"{results['mse_fourier'].mean():.4f}",
        )
        print("GP")
        print_physics(dB_polar, ground_truth_set.Y_polar)
        print("GP + Fourier coefficients")
        print_physics(dB_polar_fourier, ground_truth_set.Y_polar)

        for i in range(4):
            if cfg.data.arbitrary:
                plt_obs(
                    ground_truth_set.X,
                    ground_truth_set.Y[:, i % 2],
                    c_obs=training_set.X,
                    dphi_ensemble=[dB_preds[..., i % 2], dB_fourier[..., i % 2]][
                        i // 2
                    ],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i % 2],
                    ffolder=ffolder,
                    fname=f"{mode}_{['B_x', 'B_y', 'Bf_x', 'Bf_y'][i]}",
                )
            else:
                plt_bnd_obs(
                    get_polar_angle_2D(training_set.X),
                    training_set.Y[:, i % 2],
                    get_polar_angle_2D(ground_truth_set.X),
                    ground_truth_set.Y[:, i % 2],
                    dphi_ensemble=[dB_preds[:, :, i % 2], dB_fourier[:, :, i % 2]][
                        i // 2
                    ],
                    c=["y", "b"][i % 2],
                    label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i % 2],
                    ffolder=ffolder,
                    fname=f"{mode}_{['dB_x', 'dB_y', 'dBf_x', 'dBf_y'][i]}",
                )

    if return_preds:
        return results, {
            "": (dB_preds, dB_polar),
            "_fourier": (dB_fourier, dB_polar_fourier),
        }
    return results
