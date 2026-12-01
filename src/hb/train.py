"""Utility functions for DNN training."""

from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import yaml
from jaxtyping import Array
from ml_collections import config_dict

from .logging import make_logging
from .losses import (
    make_gaussian_likelihood,
    make_gaussian_log_prior,
    make_pinn_loss_fn,
)
from .models import (
    create_optimizer,
    get_biases,
    get_weights,
    make_bayesian_mlp,
    make_mlp,
)
from .utils.data_utils import get_data, get_path
from .utils.hmc_utils import sample


def prepare_run(
    cfg: config_dict.ConfigDict,
) -> tuple[
    tuple[Array, Array],
    eqx.Module,
    optax.OptState,
    Callable,
    Callable,
    Callable,
]:
    optim = create_optimizer(cfg.optim)

    model, make_field, make_msp = make_mlp(cfg.arch)
    loss_fn = make_pinn_loss_fn(cfg.data, make_msp)

    def field_predict(model: eqx.Module, x: Array) -> tuple[Array,]:
        return (jax.vmap(make_field(model))(x),)

    if "circ" in cfg.arch.setup:

        def msp_predict(model: eqx.Module, x: Array) -> tuple[Array,]:
            return (jax.vmap(make_msp(model))(x),)

    @eqx.filter_jit
    def step_fn(
        model: eqx.Module, batch: tuple, opt_state: optax.OptState
    ) -> tuple[eqx.Module, optax.OptState, dict]:
        (_, loss_dict), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            model, batch
        )
        updates, opt_state = optim.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss_dict

    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    batch = get_data(cfg)
    logging, final_logging = make_logging(
        msp_predict if "circ" in cfg.arch.setup else None,  # type: ignore
        field_predict,
        get_path(cfg),
        batch,
        cfg,
    )

    return (
        (batch.c_obs, batch.f_obs),
        model,
        opt_state,
        step_fn,
        logging,
        final_logging,
    )


def prepare_hmc_run(
    cfg: config_dict.ConfigDict, arch_seeds: Array
) -> tuple[list[Array], Callable, Callable]:
    batch = get_data(cfg)
    cfg.arch.seed = int(arch_seeds[0])
    prediction, msp_predict, field_predict, params_init = make_bayesian_mlp(cfg)
    list_params_init = [jnp.array(params_init)]

    for i in range(1, cfg.train.n_chains):
        # Ensure different inits for multiple chains
        cfg.arch.seed = int(arch_seeds[i])
        list_params_init.append(jnp.array(make_bayesian_mlp(cfg)[-1]))

    batch_hmc = (batch.c_obs, batch.f_obs, cfg.scalings.lambs.to_dict())

    def step_fn(params) -> float:
        """Computes the potential energy for HMC.

        Potential: -log(prior(params))  - log(likelihood(params|data))

        Algorithm 1 from Izmailov et al., "What Are Bayesian Neural Network
        Posteriors Really Like?", https://arxiv.org/pdf/2104.14421.
        f(w) = log(likelihood(params|data)) + log(prior(params))
        And MH correction with factor f(w') / f(w)
        """
        # losses = {}
        log_prior, _ = make_gaussian_log_prior()
        log_likelihood = make_gaussian_likelihood(
            cfg.data, cfg.arch.setup, max(1e-3, cfg.data.noise)
        )
        # losses.update(log_likelihood(prediction, params, batch_hmc))
        # losses.update(log_prior(params))
        potential = log_likelihood(prediction, params, batch_hmc)[
            "log_likelihood"
        ] + log_prior(params)

        return potential

    final_logging = make_logging(msp_predict, field_predict, get_path(cfg), batch, cfg)[
        1
    ]

    return (
        list_params_init,
        step_fn,
        final_logging,
    )


def train(cfg: config_dict.ConfigDict) -> None:
    out_path = get_path(cfg)
    with Path.open(out_path / "cfg.yaml", "w") as file:
        yaml.dump(cfg.to_dict(), file)

    if (out_path / "params.npy").exists():
        print(
            f"Model [...]{str(out_path)[-30:]} has already been trained.",
            "\nUsing existing parameters.",
        )
    else:
        obs, model, opt_state, step_fn, logging, final_logging = prepare_run(cfg)
        coords, gt = obs
        lambs = cfg.scalings.lambs.to_dict()

        for step in range(cfg.train.steps):
            model, opt_state, loss_dict = step_fn(
                model,
                (coords, gt, lambs),
                opt_state,
            )

            logging(step, model, loss_dict, lambs)

        final_logging(model)

        params = jnp.concatenate(
            [w.flatten() for w in get_weights(model)]
            + [b.flatten() for b in get_biases(model)]
        )
        jnp.save(out_path / "params.npy", params)


def train_hmc(cfg: config_dict.ConfigDict, arch_seeds: Array | None = None) -> Array:
    cfg.arch.setup = "bayes-hmc-msp-circ"
    out_path = get_path(cfg)
    if (out_path / "chain.npy").exists():
        print(
            f"Model [...]{str(out_path)[-30:]} has already been trained.",
            "\nUsing existing parameters.",
        )
        chain = jnp.load(out_path / "chain.npy")
    else:
        with Path.open(out_path / "cfg.yaml", "w") as file:
            yaml.dump(cfg.to_dict(), file)

        if arch_seeds is None:
            arch_seeds = jnp.arange(cfg.train.n_chains)
        list_params_init, step_fn, final_logging = prepare_hmc_run(cfg, arch_seeds)

        chain = jnp.concatenate(
            [
                sample(list_params_init[i], step_fn, cfg.train, n_chain=i)[
                    cfg.train.burn_in :
                ]
                for i in range(cfg.train.n_chains)
            ]
        )
        jnp.save(out_path / "params.npy", jnp.mean(chain, axis=0))
        jnp.save(out_path / "chain.npy", chain)
        final_logging(jnp.mean(chain, axis=0, keepdims=True))

    return chain
