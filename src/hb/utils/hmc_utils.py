"""
https://github.com/martin-marek/mini-hmc-jax/blob/main/hmc.py
"""

import operator as op
from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.tree_util import tree_leaves, tree_map, tree_reduce
from jax_tqdm import scan_tqdm
from jaxtyping import Array, PyTree


def random_split_like_tree(rng_key, target=None, treedef=None) -> PyTree:
    if treedef is None:
        treedef = jax.tree_util.tree_structure(target)
    keys = jax.random.split(rng_key, treedef.num_leaves)
    return jax.tree_util.tree_unflatten(treedef, keys)


def normal_like_tree(rng_key, target, mean=0, std=1) -> PyTree:
    # https://github.com/google/jax/discussions/9508#discussioncomment-2144076
    keys_tree = random_split_like_tree(rng_key, target)
    return tree_map(
        lambda l, k: mean + std * jax.random.normal(k, l.shape, l.dtype),  # noqa: E741
        target,
        keys_tree,
    )


def ifelse(cond, val_true: Array, val_false: Array) -> Array:
    return jax.lax.cond(cond, lambda x: x[0], lambda x: x[1], (val_true, val_false))


def leapfrog(
    params: Array,
    momentum: PyTree,
    log_prob_fn: Callable,
    step_size: float,
    n_steps: int,
) -> tuple[Array, PyTree]:
    """Approximates Hamiltonian dynamics using the leapfrog algorithm."""

    # define a single step
    def step(i, args) -> tuple[Array, PyTree]:
        params, momentum = args

        # update momentum
        grad = jax.grad(log_prob_fn)(params)
        momentum = tree_map(lambda m, g: m + 0.5 * step_size * g, momentum, grad)

        # update params
        params = tree_map(lambda p, m: p + m * step_size, params, momentum)

        # update momentum
        grad = jax.grad(log_prob_fn)(params)
        momentum = tree_map(lambda m, g: m + 0.5 * step_size * g, momentum, grad)

        return params, momentum

    # do 'n_steps'
    new_params, new_momentum = jax.lax.fori_loop(0, n_steps, step, (params, momentum))

    return new_params, new_momentum


def sample(
    params_init: Array, log_prob_fn: Callable, cfg: dict, n_chain: int = 0
) -> Array:
    """
    Runs HMC and returns the full Markov chain as a Pytree.
    - log_prob_fn: function that takes params as the only argument, returns a scalar
    """
    key = jr.PRNGKey(cfg.hmc_seed + n_chain)

    # define a single step
    # @scan_tqdm(cfg.mcmc_steps, print_rate=min(cfg.mcmc_steps, cfg.print_every))
    def step_fn(carry, x) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        params, key = carry
        key, uniform_key = jax.random.split(key, 2)

        momentum = normal_like_tree(key, params)
        new_params, new_momentum = leapfrog(
            params, momentum, log_prob_fn, cfg.lf_step_size, cfg.leapfrog_steps
        )

        # Metropolis-Hastings correction
        potential_energy_diff = log_prob_fn(new_params) - log_prob_fn(params)
        momentum_dot = tree_reduce(
            op.add, tree_map(lambda x: (x**2).sum(), tree_leaves(momentum))
        )
        new_momentum_dot = tree_reduce(
            op.add, tree_map(lambda x: (x**2).sum(), tree_leaves(new_momentum))
        )
        kinetic_energy_diff = 0.5 * (momentum_dot - new_momentum_dot)
        log_accept_prob = potential_energy_diff + kinetic_energy_diff
        log_accept_prob = jnp.nan_to_num(log_accept_prob, nan=-jnp.inf)
        accept_prob = jnp.minimum(1, jnp.exp(log_accept_prob))
        accept = jax.random.uniform(uniform_key) < accept_prob
        params = ifelse(accept, new_params, params)

        return (params, key), (params, accept_prob)

    # do 'n_steps'
    _, (chain, accept_prob) = jax.lax.scan(
        step_fn, (params_init, key), jnp.arange(cfg.mcmc_steps)
    )

    print(f"accept={accept_prob.mean():.2%}")
    return chain
