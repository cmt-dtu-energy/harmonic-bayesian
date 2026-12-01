from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import wandb
from ml_collections import config_dict

from .utils.calc_utils import (
    curl_numerical,
    div_numerical,
    jacobian_curl,
    jacobian_diag,
)
from .utils.data_utils import Batch, collocation_pts, f_laplace_fn
from .utils.plot_utils import plt_adf, plt_magfield, plt_sample_bnd, plt_sample_field


def make_logging(
    msp_predict: Callable | None,
    field_predict: Callable,
    out_path: Path,
    batch: Batch,
    cfg: config_dict.ConfigDict,
) -> tuple[Callable, Callable]:
    losses = {}
    bnd_ratio = cfg.data.n_eval // 128

    plt_sample_bnd(
        batch.c_gt[::bnd_ratio],
        batch.f_gt[::bnd_ratio],
        out_path,
        lim=cfg.data.lim,
        fname="bnd_gt",
    )
    losses["bnd_gt"] = wandb.Image(str(out_path) + "/bnd_gt.jpg")

    plt_sample_bnd(
        batch.c_obs,
        batch.f_obs,
        out_path,
        lim=cfg.data.lim,
        fname="bnd_obs",
    )
    losses["bnd_obs"] = wandb.Image(str(out_path) + "/bnd_obs.jpg")

    def logging(step: int, params: eqx.Module, loss_dict: dict, lambs: dict) -> None:
        if not ((step % cfg.train.print_every) == 0 or (step == cfg.train.steps - 1)):
            return

        losses.update(loss_dict)
        if msp_predict is not None:
            dphi = msp_predict(params, batch.c_gt[: cfg.data.circ_res])
            f_bnd = jax.vmap(f_laplace_fn, (0, None, None))(
                jnp.array(dphi), batch.c_gt[: cfg.data.circ_res], cfg.data.n_modes
            )
            if len(f_bnd) > 1:
                f_bnd = (jnp.mean(f_bnd, axis=0), jnp.std(f_bnd, axis=0))

        else:
            f_bnd = field_predict(params, batch.c_gt)

        plt_sample_bnd(
            batch.c_gt[: cfg.data.circ_res][::bnd_ratio],
            f_bnd[0][::bnd_ratio],
            out_path,
            lim=cfg.data.lim,
            fname="bnd",
        )

        if len(f_bnd) == 2:
            plt_sample_bnd(
                batch.c_gt[: cfg.data.circ_res][::bnd_ratio],
                f_bnd[1][: cfg.data.circ_res][::bnd_ratio],
                out_path,
                lim=cfg.data.lim,
                fname="bnd_std",
            )

        if cfg.train.wandb:
            losses["bnd"] = wandb.Image(str(out_path) + "/bnd.jpg")
            wandb.log(data=losses, step=step)
            if "bnd_gt" in losses:
                del losses["bnd_gt"]
                del losses["bnd_obs"]
        else:
            res = f"{step=}, "
            for key, val in losses.items():
                if "bnd" in key or "comp" in key:
                    continue
                res += f"{key}={val:.7f}, "

            if cfg.train.log_lambs:
                for lam_key in ["div", "curl", "mse"]:
                    res += f"lam_{lam_key}={lambs[lam_key]:.2f}, "
            print(res)

    def final_logging(params: eqx.Module) -> None:
        c_ij = collocation_pts(cfg.data.n_eval, cfg.data.lim, indexing="ij")
        if msp_predict is not None:
            dphi = jnp.array(msp_predict(params, batch.c_gt[: cfg.data.circ_res]))
            f = jax.vmap(f_laplace_fn, (0, None, None))(dphi, c_ij, cfg.data.n_modes)
            f_bnd = jax.vmap(f_laplace_fn, (0, None, None))(
                dphi, batch.c_gt[: cfg.data.circ_res], cfg.data.n_modes
            )

            jnp.save(out_path / "msp_bnd.npy", dphi[0])
            jnp.save(out_path / "f_bnd.npy", f_bnd[0])

            if len(f) > 1:
                f = (np.mean(np.array(f), axis=0), np.std(np.array(f), axis=0))
                f[0][
                    c_ij[:, 0] ** 2 + c_ij[:, 1] ** 2
                    > ((cfg.data.lim[1] - cfg.data.lim[0]) / 2) ** 2
                ] = np.nan
                f[1][
                    c_ij[:, 0] ** 2 + c_ij[:, 1] ** 2
                    > ((cfg.data.lim[1] - cfg.data.lim[0]) / 2) ** 2
                ] = np.nan
                f_bnd = (jnp.mean(f_bnd, axis=0), jnp.std(f_bnd, axis=0))

        else:
            f = field_predict(params, c_ij)
            f_bnd = field_predict(params, batch.c_gt[: cfg.data.circ_res])

        plt_sample_field(c_ij, f[0], out_path, vmax=0.25, fname="f")
        jnp.save(out_path / "f.npy", f[0])

        if len(f) == 2:
            jnp.save(out_path / "pred_std.npy", f[1])
            plt_sample_field(
                c_ij,
                f[1],
                out_path,
                bc_coords=batch.c_obs[0]
                if isinstance(batch.c_obs, list)
                else batch.c_obs,
                vmax=[0, 0.1],
                cmap="cividis",
                fname="f_std",
            )

        plt_sample_bnd(
            batch.c_gt[: cfg.data.circ_res][::bnd_ratio],
            f_bnd[0][::bnd_ratio],
            out_path,
            lim=cfg.data.lim,
            fname="bnd",
        )
        if len(f_bnd) == 2:
            plt_sample_bnd(
                batch.c_gt[: cfg.data.circ_res][::bnd_ratio],
                f_bnd[1][::bnd_ratio],
                out_path,
                lim=cfg.data.lim,
                fname="bnd_std",
            )

        if cfg.train.wandb:
            losses["bnd"] = wandb.Image(str(out_path) + "/bnd.jpg")
            losses["field"] = wandb.Image(str(out_path) + "/f.jpg")
            if len(f) == 2:
                losses["field_std"] = wandb.Image(str(out_path) + "/f_std.jpg")
                losses["bnd_std"] = wandb.Image(str(out_path) + "/bnd_std.jpg")
            # cfg.train.mcmc_steps for HMC
            wandb.log(data=losses, step=cfg.train.steps - 1)

    return logging, final_logging


def test_bc_pinn(
    adf,
    h,
    f_masked,
    c_masked,
    n_eval,
    f_fn=None,  # noqa: PT028
    f_num=None,  # noqa: PT028
) -> None:
    f_val = jnp.concatenate(f_masked, axis=0)
    coords = jnp.concatenate(c_masked, axis=0)
    f_pred = None
    # Comparison between analytical and numerical div / curl calculations
    if f_fn is not None:
        c_vol = collocation_pts(n_eval)

        div_vol = jax.vmap(lambda x: jacobian_diag(f_fn, x))(c_vol)
        curl_vol = jax.vmap(lambda x: jacobian_curl(f_fn, x))(c_vol)
        jax.debug.print("Div {x:.2e}", x=jnp.sum(div_vol))
        jax.debug.print("Curl {x:.2e}", x=jnp.sum(curl_vol))

        f_pred = jax.vmap(f_fn)(c_vol)
        f_pred = jnp.swapaxes(f_pred, 0, 1).reshape(2, n_eval, n_eval)

    if f_num is not None:
        f_pred = f_num

    if f_num is not None or f_fn is not None:
        jax.debug.print("Div Numerical: {x:.2e}", x=div_numerical(f_pred))
        jax.debug.print("Curl Numerical: {x:.2e}", x=curl_numerical(f_pred))

    plt_magfield(f_pred, vmax=0.25)

    if adf is not None:
        plt_adf(adf, coords, fname="adf")
        plt_adf(jax.grad(adf), coords, grad=0, fname="grad_x_adf")
        plt_adf(jax.grad(adf), coords, grad=1, fname="grad_y_adf")
        plt_adf(jax.jacfwd(jax.grad(adf)), coords, fname="grad_xx_adf")

    if h is not None:
        plt_adf(h, fname="hx_bc")
        plt_adf(h, grad=1, fname="hy_bc")
        # plt_adf(jax.grad(h), grad=0, fname="h_dx")
        # plt_adf(jax.grad(h), grad=1, fname="h_dy")
        jax.debug.print(
            "Ground truth: {x}, {y}, {z}", x=f_val[0], y=f_val[1], z=f_val[2]
        )
        jax.debug.print(
            "Interpolation: {x}, {y}, {z}",
            x=h(coords[0] + jnp.array([0.01, 0.01])),
            y=h(coords[1] + jnp.array([0.001, 0])),
            z=h(coords[2] + jnp.array([0.001, 0])),
        )
