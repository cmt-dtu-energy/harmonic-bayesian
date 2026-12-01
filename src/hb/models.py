import math
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, Float, PRNGKeyArray
from ml_collections import config_dict

from .utils.data_utils import get_path

activation_fn = {
    "relu": jax.nn.relu,
    "silu": jax.nn.silu,
    "gelu": jax.nn.gelu,
    "swish": jax.nn.swish,
    "sigmoid": jax.nn.sigmoid,
    "tanh": jnp.tanh,
    "sin": jnp.sin,
}


def _get_activation(s: str) -> Callable:
    if s in activation_fn:
        return activation_fn[s]

    else:
        raise NotImplementedError


def create_optimizer(cfg) -> optax.GradientTransformation:
    lr = optax.exponential_decay(
        init_value=cfg.learning_rate,
        transition_steps=cfg.decay_steps,
        decay_rate=cfg.decay_rate,
    )
    return optax.adamw(learning_rate=lr)


def get_wavenumber(order, lim) -> Array:
    logmodes = jnp.squeeze(jnp.linspace(lim[0], lim[1], order - 1))
    # Append zero mode
    k = jnp.concatenate((jnp.zeros(1), 2 * math.pi * 10**logmodes))
    return k


def basis_term(fn0: Callable, fn1: Callable, k: Array, r: Array) -> Array:
    """Compute basis terms for the Fourier series expansion."""
    return fn0(k[:, None] * r[0]) * fn1(k[None, :] * r[1])


def make_basis_fn(lim, order) -> Callable:
    k = get_wavenumber(lim, order)

    @jax.jit
    def evaluate_basis(r) -> Array:
        return jnp.stack(
            [
                basis_term(jnp.cos, jnp.cos, k, r),
                basis_term(jnp.sin, jnp.cos, k, r),
                basis_term(jnp.cos, jnp.sin, k, r),
                basis_term(jnp.sin, jnp.sin, k, r),
            ],
            axis=0,
        )

    return evaluate_basis


def count_params(model) -> int:
    param_tree = eqx.filter(model, eqx.is_array)
    return jax.tree_util.tree_reduce(
        lambda x, y: x + y, jax.tree_util.tree_map(lambda x: x.size, param_tree), 0
    )


@jax.jit
def sample_params(prior, rng) -> Array:
    def sample_gaussian(mu, logvar) -> Array:
        """Sample from a Gaussian distribution.
        NOTE: It uses reparameterization trick.
        """
        eps = jr.normal(rng, shape=mu.shape)
        return eps * jnp.exp(logvar / 2) + mu

    return jax.tree_map(sample_gaussian, prior["mu"], prior["logvar"])


def is_linear(x) -> bool:
    """Identify the linear layer component of the model,
    to update their weights."""
    return isinstance(x, eqx.nn.Linear)


def get_weights(model) -> list[Array]:
    """Get the weights of all linear layers in the MLP."""
    leaves = jax.tree_util.tree_leaves(model, is_leaf=is_linear)
    return [x.weight for x in leaves if is_linear(x)]


def get_biases(model) -> list[Array]:
    """Get the biases of all linear layers in the MLP."""
    leaves = jax.tree_util.tree_leaves(model, is_leaf=is_linear)
    return [x.bias for x in leaves if is_linear(x)]


def reshape_params(old_params, flat_params) -> tuple[()] | tuple[Array, ...]:
    """Reshape a flat parameter vector into a list of weight and bias matrices."""
    new_params = ()
    idx = 0
    for w in old_params:
        new_params += (jnp.reshape(flat_params[idx : idx + w.size], w.shape),)
        idx += w.size
    return new_params


def load_model(params, cfg) -> Callable:
    model, _, make_msp = make_mlp(cfg)
    nweights = sum(w.size for w in get_weights(model))
    weights, bias = params[:nweights], params[nweights:]
    model = eqx.tree_at(get_weights, model, reshape_params(get_weights(model), weights))
    model = eqx.tree_at(get_biases, model, reshape_params(get_biases(model), bias))

    def predict(x) -> tuple[Array]:
        return jax.vmap(make_msp(model))(x)

    return predict


class FourierEmbeddings(eqx.Module, strict=True):
    embed_scale: float
    embed_dim: int

    def __call__(self, x, key) -> Array:
        kernel = jr.normal(key, (x.shape[-1], self.embed_dim // 2)) * self.embed_scale
        y = jnp.concatenate(
            [jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))], axis=-1
        )
        return y


class FourierMLP(eqx.Module, strict=True):
    """Fourier features for a Multi-Layer Perceptron (MLP) model."""

    layers: tuple[eqx.nn.Linear, ...]
    activation: Callable
    basis_fn: Callable
    use_bias: bool = eqx.field(static=True)
    use_final_bias: bool = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int | Literal["scalar"],
        width_size: int,
        depth: int,
        activation: Callable,
        k_order: int,
        k_lim: Array,
        key: PRNGKeyArray,
    ) -> None:
        self.basis_fn = make_basis_fn(k_order, k_lim)
        use_bias = True
        use_final_bias = True
        keys = jr.split(key, depth + 1)

        layers = [
            eqx.nn.Linear(width_size, width_size, use_bias, key=keys[i + 1])
            for i in range(depth - 1)
        ]
        layers.insert(
            0, eqx.nn.Linear(4 * k_order**2, width_size, use_bias, key=keys[0])
        )
        layers.append(eqx.nn.Linear(width_size, out_size, use_final_bias, key=keys[-1]))
        self.layers = tuple(layers)
        self.out_size = out_size
        self.width_size = width_size
        self.depth = depth
        self.activation = eqx.filter_vmap(
            eqx.filter_vmap(lambda: activation, axis_size=width_size), axis_size=depth
        )()

        self.use_bias = use_bias
        self.use_final_bias = use_final_bias

    def __call__(self, x) -> Array:
        """**Arguments:**

        - `x`: A JAX array with shape `(in_size,)`.
        """
        x = self.basis_fn(x).reshape(-1)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            layer_activation = jax.tree_util.tree_map(
                lambda x, i=i: x[i] if eqx.is_array(x) else x, self.activation
            )
            x = eqx.filter_vmap(lambda a, b: a(b))(layer_activation, x)
        x = self.layers[-1](x)

        return x


class ComplexMLP(eqx.Module, strict=True):
    """Complex-valued Multi-Layer Perceptron (MLP) model."""

    layers: tuple[eqx.nn.Linear, ...]
    activation: Callable
    basis_fn: Callable
    use_bias: bool = eqx.field(static=True)
    use_final_bias: bool = eqx.field(static=True)
    out_size: int | Literal["scalar"] = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int | Literal["scalar"],
        width_size: int,
        depth: int,
        activation: Callable,
        key: PRNGKeyArray,
    ) -> None:
        use_bias = True
        use_final_bias = True
        keys = jr.split(key, depth + 1)

        layers = [
            eqx.nn.Linear(
                width_size, width_size, use_bias, key=keys[i + 1], dtype=jnp.complex64
            )
            for i in range(depth - 1)
        ]
        layers.insert(
            0, eqx.nn.Linear(1, width_size, use_bias, key=keys[0], dtype=jnp.complex64)
        )
        layers.append(
            eqx.nn.Linear(
                width_size, out_size, use_final_bias, key=keys[-1], dtype=jnp.complex64
            )
        )
        self.layers = tuple(layers)
        self.out_size = out_size
        self.width_size = width_size
        self.depth = depth
        self.activation = eqx.filter_vmap(
            eqx.filter_vmap(lambda: activation, axis_size=width_size), axis_size=depth
        )()

        self.use_bias = use_bias
        self.use_final_bias = use_final_bias

    def __call__(self, x) -> Array:
        """**Arguments:**

        - `x`: A JAX array with shape `(in_size,)`.
        """
        x = x.view(jnp.complex64)
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            layer_activation = jax.tree_util.tree_map(
                lambda x, i=i: x[i] if eqx.is_array(x) else x, self.activation
            )
            x = eqx.filter_vmap(lambda a, b: a(b))(layer_activation, x)
        x = self.layers[-1](x)

        return jnp.real(x)


class BayesianMLP(eqx.Module):
    """Bayesian Neural Network (BNN) with Variational Inference (VI) inspired by
    https://gitlab.com/awarelab/spin-up-with-variational-bayes/-/blob/master/bayes.py

    A Bayesian that generates weights and biases for a given MLP,
    applies them to a template MLP model, and evaluates it on a given input."""

    model: eqx.nn.MLP = eqx.field(init=False)
    make_field: Callable = eqx.field(init=False, static=True)
    make_msp: Callable = eqx.field(init=False, static=True)
    nbiases: int = eqx.field(init=False, static=True)
    nweights: int = eqx.field(init=False, static=True)
    num_samples: int = eqx.field(init=False, static=True)

    def __init__(self, cfg: config_dict.ConfigDict) -> None:
        self.model, self.make_field, self.make_msp = make_mlp(cfg)
        self.num_samples = cfg.num_samples
        self.nweights = sum(w.size for w in get_weights(self.model))
        self.nbiases = sum(b.size for b in get_biases(self.model))

    @property
    def nparams(self) -> int:
        """Number of parameters in the model."""
        return count_params(self)

    def prepare_model(self, sample) -> eqx.nn.MLP:
        weights, bias = sample[: self.nweights], sample[self.nweights :]
        model = eqx.tree_at(
            get_weights, self.model, reshape_params(get_weights(self.model), weights)
        )
        model = eqx.tree_at(get_biases, model, reshape_params(get_biases(model), bias))
        return model

    def field_fn(self, params, coords) -> Array:
        model = self.prepare_model(params)
        return jax.vmap(self.make_field(model))(coords)

    def potential_fn(self, params, coords) -> Array:
        model = self.prepare_model(params)
        return jax.vmap(self.make_msp(model))(coords)

    def vi_predict(self, posterior, coords, rng=None) -> tuple[Array, Array]:
        if rng is None:
            rng = jr.PRNGKey(0)

        def step_fn(carry, x) -> tuple[tuple[Array,], Array]:
            (rng,) = carry
            params_rng, rng = jr.split(rng)
            params = sample_params(posterior, params_rng)
            return (rng,), self.field_fn(params, coords)

        _, preds = jax.lax.scan(step_fn, (rng,), None, length=self.num_samples)
        return jnp.mean(preds, axis=0), jnp.std(preds, axis=0)

    def vi_msp_predict(self, posterior, coords, rng=None) -> Array:
        if rng is None:
            rng = jr.PRNGKey(0)

        def step_fn(carry, x) -> tuple[tuple[Array,], Array]:
            (rng,) = carry
            params_rng, rng = jr.split(rng)
            params = sample_params(posterior, params_rng)
            return (rng,), self.potential_fn(params, coords)

        _, preds = jax.lax.scan(step_fn, (rng,), None, length=self.num_samples)
        return preds

    def chain_predict(self, chain, coords) -> tuple[Array, Array]:
        preds = jax.vmap(self.field_fn, (0, None))(chain, coords)
        return jnp.mean(preds, axis=0), jnp.std(preds, axis=0)

    def chain_msp_predict(self, chain, c_bnd) -> Array:
        return jax.vmap(self.potential_fn, (0, None))(chain, c_bnd)


def make_bayesian_mlp(
    cfg: config_dict.ConfigDict,
) -> tuple[Callable, Callable, Callable, dict | Array]:
    model = BayesianMLP(cfg.arch)

    # Equinox inits weights to trun. uniform, with limits +/- ``1 / sqrt(fan_in)``.
    # Where ``fan_in`` is the number of incoming connection to the layer.
    if cfg.arch.pretrained:
        params_path = Path(str(get_path(cfg, hmc=True)))
        params_init = jnp.load(params_path / (str)(cfg.arch.params))
    else:
        params_init = jnp.concatenate(
            [w.flatten() for w in get_weights(model)]
            + [b.flatten() for b in get_biases(model)]
        )

    if "vi" in (str)(cfg.arch.setup):
        bayes_predict = model.vi_predict
        bayes_msp_predict = model.vi_msp_predict
        prior = {
            "mu": params_init,
            "logvar": jax.tree.map(
                lambda x: float(cfg.arch.logvar) * jnp.ones_like(x), params_init
            ),
        }

    elif "hmc" in (str)(cfg.arch.setup):
        bayes_predict = model.chain_predict
        bayes_msp_predict = model.chain_msp_predict
        prior = params_init

    else:
        raise NotImplementedError

    predict_fn = (
        model.potential_fn if "circ" in (str)(cfg.arch.setup) else model.field_fn
    )

    return predict_fn, bayes_msp_predict, bayes_predict, prior


def make_mlp(
    cfg: config_dict.ConfigDict,
) -> tuple[eqx.Module, Callable, Callable]:
    mlp = eqx.nn.MLP(
        2,
        "scalar" if "msp" in (str)(cfg.setup) else 2,
        cfg.width,
        cfg.depth,
        activation=_get_activation(cfg.activation),
        key=jr.PRNGKey(cfg.seed),
    )

    if "msp" in (str)(cfg.setup):

        def make_msp(model) -> Callable:
            def msp(x) -> Float:
                return model(x)

            return msp

        def make_field(model) -> Callable:
            def field(x) -> Array:
                return -jax.grad(model)(x)

            return field

    else:
        raise NotImplementedError

    return mlp, make_field, make_msp
