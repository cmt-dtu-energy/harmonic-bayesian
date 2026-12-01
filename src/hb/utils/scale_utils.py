from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PyTree


def jacobian_fn(apply_fn, model, x) -> PyTree:
    # apply_fn needs to be a scalar function
    _, J = eqx.filter_value_and_grad(apply_fn)(model, x)
    J, _ = jax.flatten_util.ravel_pytree(J)
    return J


def ntk_fn(apply_fn, model, x) -> PyTree:
    # apply_fn needs to be a scalar function
    J = jacobian_fn(apply_fn, model, x)
    K = jnp.dot(J, J)
    return K


def make_relobralo(cfg) -> Callable:
    def compute_lambs(losses, prev_losses, l0, lam, key) -> dict:
        """ReLoBRaLo: https://github.com/rbischof/relative_balancing"""
        rho = (jr.uniform(key, shape=(1,)) < cfg.rho).astype(int).astype(jnp.float32)
        alpha = lam["alpha"]
        lam = [lam["div"], lam["curl"], lam["mse"]]

        lambs_hat = jax.lax.stop_gradient(
            jax.nn.softmax(
                jnp.array(
                    [
                        losses[i] / (prev_losses[i] * cfg.T + 1e-12)
                        for i in range(len(losses))
                    ]
                )
            )
            * len(losses)
        )

        lambs0_hat = jax.lax.stop_gradient(
            jax.nn.softmax(
                jnp.array(
                    [losses[i] / (l0[i] * cfg.T + 1e-12) for i in range(len(losses))]
                )
            )
            * len(losses)
        )

        new_lam = [
            rho * alpha * lam[i]
            + (1 - rho) * alpha * lambs0_hat[i]
            + (1 - alpha) * lambs_hat[i]
            for i in range(len(losses))
        ]
        new_lam = {
            "div": new_lam[0][0],
            "curl": new_lam[1][0],
            "mse": new_lam[2][0],
            "alpha": alpha,
        }

        return new_lam

    def update_rebralo(losses, prev_losses, l0, lam, key) -> tuple[dict, Array]:
        key, subkey = jr.split(key, 2)
        new_lam = compute_lambs(losses, prev_losses, l0, lam, subkey)
        return new_lam, key

    return update_rebralo


def make_ntk(cfg, setup, fn_dict) -> Callable:
    X, Y = jnp.meshgrid(
        jnp.linspace(cfg.lim[0], cfg.lim[1], cfg.n_eval),
        jnp.linspace(cfg.lim[0], cfg.lim[1], cfg.n_eval),
        indexing="ij",
    )
    cllctn_pts = jnp.stack([X.flatten(), Y.flatten()], axis=-1)
    ntk_dict = {}

    if setup == "field-bc":
        fn_keys = ["div", "curl"]
    elif setup == "msp":
        fn_keys = ["div", "mse"]

    def compute_diag_ntk(model, coords) -> Array:
        for key in fn_keys:
            c = coords if key == "mse" else cllctn_pts
            ntk_dict[key] = jax.vmap(ntk_fn, (None, None, 0))(fn_dict[key], model, c)

        # Compute the mean of the diagonal NTK corresponding to each loss
        mean_ntk_dict = jax.tree_map(lambda x: jnp.nanmean(x), ntk_dict)
        # Compute the average over all ntk means
        mean_ntk = jnp.nanmean(jnp.stack(jax.tree_util.tree_leaves(mean_ntk_dict)))
        # NTK Weighting
        w = jax.tree_map(lambda x: (mean_ntk / x), mean_ntk_dict)

        return w

    def running_avg(old_w, new_w) -> Array:
        return old_w * cfg.momentum + (1 - cfg.momentum) * new_w

    def update_ntk(model, coords, lambs) -> dict:
        ntk_lambs = {}
        for key in fn_keys:
            ntk_lambs[key] = lambs[key]
        w = compute_diag_ntk(model, coords)
        weights = jax.tree_map(running_avg, ntk_lambs, w)
        new_lambs = jax.lax.stop_gradient(weights)

        return new_lambs

    return update_ntk
