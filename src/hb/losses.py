# https://github.com/google-research/google-research/blob/master/bnn_hmc/utils/losses.py

import math
import operator
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree
from ml_collections import config_dict

from .utils.calc_utils import (
    curl_numerical,
    div_numerical,
)
from .utils.data_utils import (
    bnd_collocation_pts,
    collocation_pts,
    f_laplace_fn,
)


def tree_dot(a, b) -> PyTree:
    """Utility function for jax pytree manipulations."""
    return sum(
        jnp.sum(e1 * e2)
        for e1, e2 in zip(
            jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=False
        )
    )


def make_gaussian_log_prior(weight_decay: float = 1.0) -> tuple[Callable, Callable]:
    """Returns the Gaussian log-density and delta given weight decay."""

    def log_prior(params: PyTree) -> float:
        """Computes the Gaussian prior log-density."""
        n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
        log_prob = -(
            0.5 * tree_dot(params, params) * weight_decay
            + 0.5 * n_params * jnp.log((2 * math.pi) / weight_decay)
        )
        return log_prob

    def log_prior_diff(params1: PyTree, params2: PyTree) -> float:
        """Computes the delta in Gaussian prior log-density."""
        diff = sum(
            jnp.sum(p1**2 - p2**2)
            for p1, p2 in zip(
                jax.tree_util.tree_leaves(params1),
                jax.tree_util.tree_leaves(params2),
                strict=False,
            )
        )
        return -0.5 * weight_decay * (float)(diff)

    return log_prior, log_prior_diff


def make_gaussian_likelihood(cfg, setup, sigma_noise=0.1) -> Callable:
    if "circ" in setup:
        cllctn_pts = bnd_collocation_pts(cfg.circ_res)
    else:
        cllctn_pts = collocation_pts(cfg.n_eval, lim=cfg.lim)

    def gaussian_log_likelihood(net_apply, params, batch) -> dict:
        """Computes the log-likelihood."""
        losses = {}
        coords, gt, lam = batch

        if "circ" in setup:
            phi_bnd = net_apply(params, cllctn_pts)
            y = f_laplace_fn(phi_bnd, coords, cfg.n_modes)
            losses["mse"] = jnp.mean((y - gt) ** 2)

            losses["log_likelihood"] = (
                -0.5 * (1 / sigma_noise**2) * lam["mse"] * losses["mse"]
            )

        else:
            y = net_apply(params, coords)
            losses["mse"] = jnp.nanmean((y - gt) ** 2)
            y_dense = net_apply(params, cllctn_pts)
            y_dense = jnp.reshape(
                jnp.swapaxes(y_dense, 0, 1), (2, cfg.n_eval, cfg.n_eval)
            )
            losses["div"] = jnp.nanmean(jnp.abs(div_numerical(y_dense)))
            losses["curl"] = jnp.nanmean(jnp.abs(curl_numerical(y_dense)))

            if "msp" in setup:
                losses["log_likelihood"] = (
                    -0.5 * (1 / sigma_noise**2) * lam["mse"] * losses["mse"]
                    - 0.5 * lam["div"] * losses["div"]
                )
            elif "field-bc" in setup:
                losses["log_likelihood"] = (
                    -0.5 * lam["div"] * losses["div"]
                    - 0.5 * lam["curl"] * losses["curl"]
                )
            else:
                raise NotImplementedError

        return losses

    return gaussian_log_likelihood


def make_kl_divergence() -> Callable:
    def gaussian_kl(mu, logvar) -> float:
        """Computes mean KL between parameterized Gaussian and Normal distributions.

        Gaussian parameterized by mu and logvar. Mean over the batch.
        NOTE: See Appendix B from VAE paper (Kingma 2014):
        https://arxiv.org/abs/1312.6114
        """
        kl_divergence = jnp.sum(jnp.exp(logvar) + mu**2 - 1 - logvar) / 2
        kl_divergence /= mu.shape[0]

        return kl_divergence

    def post_process_kl(posterior: PyTree) -> dict:
        losses = {}
        losses["kl_divergence"] = jax.tree.reduce(
            operator.add,
            jax.tree_map(gaussian_kl, posterior["mu"], posterior["logvar"]),
        )
        return losses

    return post_process_kl


def make_pinn_loss_fn(cfg: config_dict.ConfigDict, make_msp: Callable) -> Callable:
    loss_dict = {}
    cllctn_pts = bnd_collocation_pts(cfg.circ_res, R=cfg.r)

    # if cfg.circular:
    #     cllctn_pts = bnd_collocation_pts(cfg.circ_res, R=cfg.r)
    # else:
    #     cllctn_pts = jnp.concatenate(
    #         [
    #             bnd_collocation_pts(cfg.circ_res, R=cfg.r),
    #             collocation_pts(cfg.n_eval, lim=cfg.lim, circular=True),
    #         ]
    #     )

    @eqx.filter_jit
    def loss(model: eqx.Module, batch: tuple[Array, Array, dict]) -> tuple[Array, dict]:
        msp = jax.vmap(make_msp(model))

        coords, gt, lam = batch
        y = f_laplace_fn(msp(cllctn_pts), coords, cfg.n_modes, R=cfg.r)
        loss_dict["mse"] = jnp.mean((gt - y) ** 2)
        loss_dict["train_loss"] = lam["mse"] * loss_dict["mse"]

        return loss_dict["train_loss"], loss_dict

    return loss
