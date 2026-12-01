from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import torch
from jaxtyping import Array, PRNGKeyArray
from ml_collections import config_dict

from hb.configs.circ_gpr import get_config
from hb.utils.data_utils import (
    Dataset,
    collocation_pts,
    f_laplace_fn,
    get_data,
    get_polar_angle_2D,
    get_polar_field_2D,
)
from hb.utils.gp_utils import (
    EPGP,
    # epgp_nlml,
    epgp_nlml_torch,
    epgp_phi,
    epgp_phi_torch,
    fit_epgp,
    get_optimiser,
    sample_from_epgp,
    sample_from_epgp_torch,
)
from hb.utils.plot_utils import plt_bnd_obs, print_physics

jax.config.update("jax_enable_x64", True)


def train(params, data, epoch_max=1000) -> None:
    opt = torch.optim.Adam(
        [params["c"], params["log_Sigma"], params["log_sigma_n"]], lr=1e-2
    )
    # sched = torch.optim.lr_scheduler.StepLR(opt, epoch_max, gamma=0.1)
    for epoch in range(epoch_max):
        nlml = epgp_nlml_torch(params, data)
        print(
            f"Epoch {epoch + 1}/{epoch_max}\tNLML {nlml.detach():.3f}",
            f"\tsigma0 {params['log_sigma_n'].exp():.3f}\t",
            f"c std {params['c'].std():.3f}",
            # f"\tlr {sched.get_last_lr()[0]}",
            end="\r",
        )
        opt.zero_grad()
        nlml.backward()
        opt.step()
        # sched.step()


def get_exp_data(
    noise_key: PRNGKeyArray,
    percentage: float = 0.05,
    noise: float = 1e-2,
    seed: int = 0,
) -> tuple[
    config_dict.ConfigDict, Dataset, Dataset, Array | torch.Tensor, Array | torch.Tensor
]:
    # mask_seed = int(jr.randint(mask_key, (1,), 0, 100000)[0])
    cfg = get_config()
    cfg.data.percentage = percentage
    cfg.data.noise = noise
    cfg.data.mask_seed = seed
    data = get_data(cfg)

    # Potential at boundary from trained PINN with p=1
    pretrain_path = Path(__file__).parent.resolve() / ".." / "data"
    dphi = np.load(pretrain_path / f"msp_bnd_pinn_{cfg.data.circ_res}.npy")[:-1]
    # Precalculated magnetic scalar potential
    indices_obs = np.where(np.isin(data.c_gt, data.c_obs).all(axis=1))[0]
    dphi_obs = dphi[indices_obs]

    noise = float(jr.normal(noise_key, shape=dphi_obs.shape[0]) * cfg.data.noise)
    dphi_obs_n = dphi_obs + noise

    # Test points
    X_2d = collocation_pts(cfg.eval.res_s, cfg.data.lim, indexing="ij")

    dphi_obs = dphi[np.where(np.isin(data.c_gt, data.c_obs)[:, 1])[0]]
    dB_polar_obs = get_polar_field_2D(data.f_obs, data.c_obs)

    X_2d = None
    X_test = None
    training_set = None
    ground_truth_set = None

    if framework == "jax":
        X_2d = jnp.asarray(X_2d, dtype=jnp.complex128)
        X_test = jnp.asarray(data.c_gt, dtype=jnp.complex128)
        training_set = Dataset(
            X=jnp.asarray(data.c_obs, dtype=jnp.complex128),
            Y=jnp.asarray(data.f_obs, dtype=jnp.complex128),
            Y_polar=jnp.asarray(dB_polar_obs, dtype=jnp.complex128),
            U=jnp.asarray(dphi_obs_n, dtype=jnp.complex128).reshape(-1, 1),
        )

    elif framework == "torch":
        X_2d = torch.from_numpy(np.array(X_2d)).to(torch.complex128)
        X_test = torch.from_numpy(np.array(data.c_gt)).to(torch.complex128)
        training_set = Dataset(
            X=torch.from_numpy(np.array(data.c_obs)).to(torch.complex128),
            Y=torch.from_numpy(np.array(data.f_obs)).to(torch.complex128),
            Y_polar=torch.from_numpy(np.array(dB_polar_obs)).to(torch.complex128),
            U=torch.from_numpy(np.array(dphi_obs_n))
            .to(torch.complex128)
            .reshape(-1, 1),
        )

    else:
        error_message = "Framework must be either 'jax' or 'torch'."
        raise ValueError(error_message)

    # Ground-truth
    ground_truth_set = Dataset(
        X=data.c_gt,
        Y=data.f_gt,
        Y_polar=get_polar_field_2D(data.f_gt, data.c_gt),
        U=jnp.array(dphi),
    )

    return cfg, training_set, ground_truth_set, X_test, X_2d


if __name__ == "__main__":
    mode = "s-epgp"
    framework = "torch"
    num_samples = 10
    num_epochs = 3000
    key = jr.PRNGKey(42)
    key, noise_key, gp_key, gp_key_2d = jr.split(key, num=4)
    cfg, training_set, ground_truth_set, X_test, X_2d = get_exp_data(
        noise_key, seed=49913
    )
    ffolder = (
        Path(__file__).parent.resolve()
        / ".."
        / "figs"
        / f"{cfg.data.mask_seed!s}_{cfg.data.percentage!s}_{cfg.data.noise!s}"
    )
    if not Path(ffolder).exists():
        Path(ffolder).mkdir(parents=True, exist_ok=True)

    m = 8
    params = {
        "log_Sigma": jnp.full((2 * m,), -jnp.log(2 * m)),
        "log_sigma_n": jnp.log(1e-3),
        "c": jr.normal(gp_key, shape=(2 * m,), dtype=jnp.complex128),
    }
    u_preds = None
    if framework == "jax":
        # Plotting ground-truth with observations
        plt_bnd_obs(
            get_polar_angle_2D(np.array(training_set.X.real)),
            np.array(training_set.U.real),
            get_polar_angle_2D(ground_truth_set.X),
            ground_truth_set.U,
            label=r"$\partial \phi_r(\theta)$",
            ffolder=ffolder,
            fname="dphi",
        )
        # print(epgp_nlml(training_set, params))
        optimiser = get_optimiser(cfg.optim.optimizer, 1e-2)
        params, logger = fit_epgp(params, training_set, optimiser, num_epochs)
        print("Sigma0 (Noise coefficient):", logger["sigma_n"][-1])

        # Initialize EPGP
        phi = epgp_phi(params["c"], training_set.X)
        A = phi @ phi.conj().T + jnp.diag(
            jnp.exp(params["log_sigma_n"] - params["log_Sigma"])
        )
        L = jnp.linalg.cholesky(A)
        alpha = jax.scipy.linalg.solve_triangular(L, phi @ training_set.U, lower=True)
        epgp = EPGP(
            params["c"],
            params["log_Sigma"],
            params["log_sigma_n"],
            A,
            L,
            alpha,
            training_set,
        )

        u_preds = sample_from_epgp(gp_key, training_set, X_test, epgp, num_samples)
        # u_2d = sample_from_epgp(gp_key_2d, training_set, X_2d, epgp, num_samples)

    elif framework == "torch":
        # Plotting ground-truth with observations
        plt_bnd_obs(
            get_polar_angle_2D(training_set.X.real.numpy()),
            training_set.U.real.numpy(),
            get_polar_angle_2D(ground_truth_set.X),
            ground_truth_set.U,
            label=r"$\partial \phi_r(\theta)$",
            ffolder=ffolder,
            fname="dphi",
        )

        params_t = {
            "log_Sigma": torch.from_numpy(
                np.array(params["log_Sigma"])
            ).requires_grad_(),
            "log_sigma_n": torch.from_numpy(
                np.array(params["log_sigma_n"])
            ).requires_grad_(),
            "c": torch.from_numpy(np.array(params["c"]))
            .to(torch.complex128)
            .requires_grad_(),
        }
        # print(epgp_nlml_torch(params_t, training_set))
        train(params_t, training_set, num_epochs)
        print("Sigma0 (Noise coefficient):", params_t["log_sigma_n"].exp().item())

        phi = epgp_phi_torch(params_t["c"], training_set.X)
        A = phi @ phi.H + torch.diag_embed(
            (params_t["log_sigma_n"] - params_t["log_Sigma"]).exp()
        )
        L = torch.linalg.cholesky(A)
        alpha = torch.linalg.solve_triangular(L, phi @ training_set.U, upper=False)
        epgp = EPGP(
            params_t["c"],
            params_t["log_Sigma"],
            params_t["log_sigma_n"],
            A,
            L,
            alpha,
            training_set,
        )

        u_preds = sample_from_epgp_torch(training_set, X_test, epgp, num_samples)
        # u_preds_2d = sample_from_epgp_torch(training_set, X_2d, epgp, num_samples)

    # dB_preds = jnp.array(
    #     [
    #         jnp.gradient(sample.reshape(cfg.eval.res_s, cfg.eval.res_s), axis=(0, 1))
    #         for sample in u_preds_2d
    #     ]
    # )
    # dB_circle = jnp.array(
    #     [
    #         get_circular_data(
    #              ground_truth_set.X, dB_preds[i], cfg.eval.res_s, cfg.data.lim
    #         )
    #         for i in range(num_samples)
    #     ]
    # )
    # dB_polar = jax.vmap(get_polar_field_2D, in_axes=(0, None))(
    #     dB_preds.reshape(num_samples, 2, -1).swapaxes(1, 2), X_2d.numpy()
    # )

    dB_fourier, _ = jax.vmap(f_laplace_fn, in_axes=(0, None, None))(
        u_preds, ground_truth_set.X, cfg.data.n_modes
    )
    dB_polar = jax.vmap(get_polar_field_2D, in_axes=(0, None))(
        dB_fourier, ground_truth_set.X
    )
    print(ffolder)
    if framework == "jax":
        plt_bnd_obs(
            get_polar_angle_2D(np.array(training_set.X.real)),
            np.array(training_set.U.real),
            get_polar_angle_2D(ground_truth_set.X),
            ground_truth_set.U,
            sample=u_preds[0],
            dphi_ensemble=u_preds,
            label=r"$\partial \phi_r(\theta)$",
            ffolder=ffolder,
            fname="s-epgp_dphi",
        )

        # Plotting predictions in x- and y-directions
        for i in range(2):
            plt_bnd_obs(
                get_polar_angle_2D(np.array(training_set.X.real)),
                np.array(training_set.Y[:, i].real),
                get_polar_angle_2D(ground_truth_set.X),
                ground_truth_set.Y[:, i],
                sample=dB_fourier[0, :, i],
                dphi_ensemble=dB_fourier[:, :, i],
                c=["y", "b"][i],
                label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                ffolder=ffolder,
                fname=f"s-epgp_{['dB_x', 'dB_y'][i]}",
            )
    elif framework == "torch":
        plt_bnd_obs(
            get_polar_angle_2D(training_set.X.real.numpy()),
            training_set.U.real.numpy(),
            get_polar_angle_2D(ground_truth_set.X),
            ground_truth_set.U,
            sample=u_preds[0],
            dphi_ensemble=u_preds,
            label=r"$\partial \phi_r(\theta)$",
            ffolder=ffolder,
            fname="s-epgp_dphi",
        )

        # Plotting predictions in x- and y-directions
        for i in range(2):
            plt_bnd_obs(
                get_polar_angle_2D(training_set.X.real.numpy()),
                training_set.Y[:, i].real.numpy(),
                get_polar_angle_2D(ground_truth_set.X),
                ground_truth_set.Y[:, i],
                sample=dB_fourier[0, :, i],
                dphi_ensemble=dB_fourier[:, :, i],
                c=["y", "b"][i],
                label=[r"$F_x(\theta)$", r"$F_y(\theta)$"][i],
                ffolder=ffolder,
                fname=f"s-epgp_{['dB_x', 'dB_y'][i]}",
            )

    print("GP")
    print_physics(dB_polar, ground_truth_set.Y_polar)
