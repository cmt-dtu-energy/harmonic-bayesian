from collections.abc import Callable
from typing import NamedTuple, TypedDict

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import tqdm
from dgp import kernels, regression
from dgp.settings import _default_jitter
from jax.typing import ArrayLike
from jaxtyping import Array, Float, PyTree, Scalar
from numpy import ndarray
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import ExpSineSquared as PK

from hb.kernels import curl_free

from .data_utils import Dataset, _potential, cart


class GP(NamedTuple):
    k: Callable
    data: Dataset
    K: Array
    L: Array
    alpha: Array


class EPGP(NamedTuple):
    c: Array
    log_Sigma: Array
    log_sigma_n: Array
    A: Array
    L: Array
    alpha: Array
    data: Dataset


class GPPredictions(NamedTuple):
    X: Array
    mean: Array
    variance: Array


class Logger(TypedDict):
    epochs: list[int]
    logp: list[float]
    lengthscales: list[Array]
    variance: list[float]
    likelihood_variance: list[float]


class Logger_EPGP(TypedDict):
    epochs: list[int]
    nlml: list[float]
    Sigmas: list[Array]
    sigma_n: list[float]
    c: list[float]


@jax.jit
def field(coeffs, p) -> Callable:
    return jax.grad(_potential, argnums=1)(-coeffs, p)


total_potential = jax.vmap(_potential, (None, 0))
total_field = jax.vmap(field, (None, 0))


def generate_observations(
    n_obs: int, coeffs: Array, obs_err: float = 0.1, seed: int = 0
) -> tuple[Array, Array, Array]:
    theta_obs = (
        jr.uniform(key=jr.PRNGKey(seed), shape=(n_obs,)).sort() * 2 * jnp.pi - jnp.pi
    )
    dphi_obs = (
        total_potential(coeffs, cart(1.0, theta_obs))
        + jr.normal(key=jr.PRNGKey(seed + 1), shape=(n_obs,)) * obs_err
    )
    dBx_obs, dBy_obs = total_field(coeffs, cart(1.0, theta_obs))
    dB_obs = (
        jnp.stack([dBx_obs, dBy_obs])
        + jr.normal(key=jr.PRNGKey(seed + 2), shape=(2, n_obs)) * 0.1
    )
    return theta_obs, dphi_obs, dB_obs


def generate_sampler_from_potential(
    theta_o, dphi_o, theta, alpha=0.1, length_scale=1.0
) -> tuple[ndarray, ndarray, Callable]:
    X, Y = theta_o.reshape(-1, 1), dphi_o.reshape(-1, 1)
    kernel = PK(length_scale, periodicity=2 * np.pi, periodicity_bounds="fixed")
    gpr = GPR(kernel=kernel, alpha=alpha, n_restarts_optimizer=9).fit(X, Y)
    mean_pred, std_pred = gpr.predict(theta.reshape(-1, 1), return_std=True)  # type: ignore
    return mean_pred, std_pred, gpr.sample_y


def generate_sampler_from_field(
    theta_o,
    dB_o,
    theta,
    params,
) -> tuple[Array, Array, Callable]:
    kernel = kernels.ess(**params)
    # Tuning not working yet
    # params = regression.tune(kernels.ess, X, dB_obs.T, num_epochs=5, params=params)

    X, Y = cart(1.0, theta_o).T, dB_o.T
    gp = regression.fit(X, Y, kernel)

    Xs = cart(1.0, theta).T
    gp_mean, gp_cov = regression.predict(Xs, gp)
    gp_mean = (gp_mean - gp_mean.mean()).squeeze()  # Zero mean
    gp_std = jnp.sqrt(jnp.diag(gp_cov))

    def gps(seed: int) -> Array:
        return jr.multivariate_normal(jr.PRNGKey(seed), gp_mean, gp_cov, method="svd")

    def sample_y(n_samples: int = 100) -> Array:
        return jax.vmap(gps)(jnp.array(range(n_samples))).T

    return gp_mean, gp_std, sample_y


def generate_field_sampler_from_field(
    theta_o,
    dB_o,
    theta,
    params,
) -> tuple[Array, Array, Callable]:
    kernel = kernels.ess(**params)
    # Tuning not working yet
    # params = regression.tune(kernels.ess, X, dB_obs.T, num_epochs=5, params=params)

    X, Y = cart(1.0, theta_o).T, dB_o.T
    gp = regression.fit(X, Y, kernel)

    Xs = cart(1.0, theta).T
    gp_mean, gp_cov = regression.predict(Xs, gp)

    # Output shoud be a 2D array now
    gp_mean = (gp_mean - gp_mean.mean()).squeeze()  # Zero mean
    gp_std = jnp.sqrt(jnp.diag(gp_cov))

    def gps(seed: int) -> Array:
        return jr.multivariate_normal(jr.PRNGKey(seed), gp_mean, gp_cov, method="svd")

    def sample_y(n_samples: int = 100) -> Array:
        return jax.vmap(gps)(jnp.array(range(n_samples))).T

    return gp_mean, gp_std, sample_y


def construct_gp(params: PyTree, training_set: Dataset, mode: str) -> GP:
    # Define a GP with specified kernel
    base_kernel = kernels.eq(
        lengthscale=jnp.exp(params["log_lengthscale"]),
        variance=jnp.exp(params["log_variance"]),
    )
    if mode == "standard":
        k = base_kernel
    elif mode == "div-free":
        k = kernels.div_free(base_kernel)
    elif mode == "curl-free":
        k = curl_free(base_kernel)
    else:
        raise NotImplementedError

    # Covariance tensor, shape [N, N, D, D]:
    C = kernels.cov_matrix(k, training_set.X, training_set.X)

    # Covariance matrix, shape [D*N, D*N]:
    K = C if mode == "standard" else kernels.tensor_to_matrix(C)

    # Compute and return the marginal log-likelihood:
    L = jnp.linalg.cholesky(
        K
        + (jnp.exp(params["log_likelihood_variance"]) + _default_jitter)
        * jnp.eye(K.shape[0])
    )
    alpha = jax.scipy.linalg.cho_solve((L, True), training_set.Y.reshape(-1, 1))

    return GP(k=k, data=training_set, K=K, L=L, alpha=alpha)


def construct_msp_gp(params: PyTree, training_set: Dataset) -> GP:
    "Fit a GP to data X, y."
    base_kernel = kernels.eq(
        lengthscale=jnp.exp(params["log_lengthscale"]),
        variance=jnp.exp(params["log_variance"]),
    )
    k_cf = kernels.derivative_cov_func(base_kernel)

    K = k_cf.A(training_set.X, training_set.X)

    L = jnp.linalg.cholesky(
        K
        + (jnp.exp(params["log_likelihood_variance"]) + _default_jitter)
        * jnp.eye(K.shape[0])
    )
    alpha = jax.scipy.linalg.cho_solve((L, True), training_set.Y.reshape(-1, 1))

    return GP(k=k_cf, data=training_set, K=K, L=L, alpha=alpha)


def fit_gp(
    params: PyTree,
    training_set: Dataset,
    optimiser: optax.GradientTransformation,
    num_epochs: int,
    mode: str,
    printing: bool = True,
) -> tuple[PyTree, Logger]:
    "Fit a GP to data."

    def objective(params: PyTree, data: Dataset) -> Array:
        "Compute the log marginal likelihood."
        if mode in {"standard", "div-free", "curl-free"}:
            gp = construct_gp(params, data, mode)
        elif mode == "curl-free-msp":
            gp = construct_msp_gp(params, data)
        else:
            raise NotImplementedError

        logp = (
            -0.5 * jnp.dot(gp.data.Y.reshape(-1, 1).ravel(), gp.alpha.ravel())
            - jnp.sum(jnp.log(jnp.diag(gp.L)))
            - 0.5 * gp.K.shape[0] * jnp.log(2 * jnp.pi)
        )

        return -logp

    loss_grad_fn = jax.value_and_grad(objective)

    @jax.jit
    def step_fn(
        params: PyTree, opt_state: optax.OptState, data: Dataset
    ) -> tuple[PyTree, optax.OptState, float]:
        "Step function for the optimiser."
        neg_logp, grad = loss_grad_fn(params, data)
        update, opt_state = optimiser.update(grad, opt_state)
        params = optax.apply_updates(params, update)
        return params, opt_state, -neg_logp

    logger = Logger(
        epochs=[], logp=[], lengthscales=[], variance=[], likelihood_variance=[]
    )
    pbar = tqdm.tqdm(range(num_epochs), desc="Epoch", disable=not printing)

    opt_state = optimiser.init(params)
    try:
        for epoch in pbar:
            params, opt_state, logp = step_fn(params, opt_state, training_set)

            logger["epochs"].append(epoch)
            logger["logp"].append(logp)
            logger["lengthscales"].append(jnp.exp(params["log_lengthscale"]))
            logger["variance"].append(float(jnp.exp(params["log_variance"])))
            logger["likelihood_variance"].append(
                float(jnp.exp(params["log_likelihood_variance"]))
            )

            pbar.set_description(f"Epoch {epoch:d}: log(p) = {logp:.4g}")

    except KeyboardInterrupt:
        print("Training aborted.")

    return params, logger


def predict(gp: GP, X: Float[Array, "N D"]) -> GPPredictions:
    "Compute GP posterior predictions at locations X."

    # Covariance tensors:
    Kxs = kernels.cov_matrix(gp.k, gp.data.X, X)  # [N, M, D, D]
    Kxx = kernels.cov_matrix(gp.k, X, X)  # [M, M, D, D]

    f_pred = Kxs.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, Kxs, lower=True)
    covar = Kxx - v.T @ v
    var = jnp.diag(covar)

    M = X.shape[0]
    D = gp.data.Y.shape[1]

    return GPPredictions(X=X, mean=f_pred.reshape(M, D), variance=var.reshape(M, D))


def predict_pi(gp: GP, X: Float[Array, "N D"]) -> GPPredictions:
    "Compute GP posterior predictions at locations X."

    # Covariance tensors:
    Cxs = kernels.cov_matrix(gp.k, gp.data.X, X)  # [N, M, D, D]
    Cxx = kernels.cov_matrix(gp.k, X, X)  # [M, M, D, D]

    # Covariance matrices:
    Kxs = kernels.tensor_to_matrix(Cxs)  # [D*N, D*M]
    Kxx = kernels.tensor_to_matrix(Cxx)  # [D*M, D*M]

    f_pred = Kxs.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, Kxs, lower=True)
    covar = Kxx - v.T @ v
    var = jnp.diag(covar)

    M = X.shape[0]
    D = gp.data.Y.shape[1]

    return GPPredictions(X=X, mean=f_pred.reshape(M, D), variance=var.reshape(M, D))


def predict_msp_curl_free(gp: GP, X: Float[Array, "N D"]) -> GPPredictions:
    "Compute predictive mean and covariance at locations X."
    k = gp.k.B(gp.data.X, X)

    f_pred = k.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, k, lower=True)
    covar = gp.k.D(X, X) - v.T @ v
    var = jnp.diag(covar)

    M = X.shape[0]

    return GPPredictions(X=X, mean=f_pred.reshape(M, 1), variance=var.reshape(M, 1))


def fit_and_predict(
    params: PyTree,
    training_set: Dataset,
    X_test: Array,
    optimiser: optax.GradientTransformation,
    num_epochs: int,
    num_samples: int,
    mode: str,
    key: ArrayLike,
    printing: bool = True,
) -> tuple[PyTree, GP, list[Dataset], Logger]:
    "Fit a GP to training_set and compute predictions at X_test."

    params, logger = fit_gp(
        params=params,
        training_set=training_set,
        optimiser=optimiser,
        num_epochs=num_epochs,
        mode=mode,
        printing=printing,
    )

    if mode in {"standard", "div-free", "curl-free"}:
        gp = construct_gp(params, training_set, mode)
        if mode == "standard":
            predictions = sample_from_std_gp(key, gp, X_test, num_samples)
            # predictions = predict(gp, X_test)
        else:
            predictions = sample_from_gp(key, gp, X_test, num_samples)
            # predictions = predict_pi(gp, X_test)
    elif mode == "curl-free-msp":
        gp = construct_msp_gp(params, training_set)
        predictions = sample_from_msp_gp(key, gp, X_test, num_samples)
        # predictions = predict_msp_curl_free(gp, X_test)
    else:
        raise NotImplementedError

    return params, gp, predictions, logger


def fit_and_predict_no_opt(
    params: PyTree,
    training_set: Dataset,
    X_test: Array,
    num_samples: int,
    mode: str,
    key: ArrayLike,
) -> tuple[PyTree, GP, list[Dataset], Logger]:
    """Fit a GP to training_set WITHOUT optimizing hyperparameters and compute predictions at X_test.

    Uses the provided params as-is, useful for testing fixed hyperparameters.
    """

    if mode in {"standard", "div-free", "curl-free"}:
        gp = construct_gp(params, training_set, mode)
        predictions = sample_from_std_gp(key, gp, X_test, num_samples)
    elif mode == "curl-free-msp":
        gp = construct_msp_gp(params, training_set)
        predictions = sample_from_msp_gp(key, gp, X_test, num_samples)
    else:
        raise NotImplementedError

    # Return empty logger since no optimization happened
    logger = Logger(
        epochs=[],
        logp=[],
        lengthscales=[jnp.exp(params["log_lengthscale"])],
        variance=[float(jnp.exp(params["log_variance"]))],
        likelihood_variance=[float(jnp.exp(params["log_likelihood_variance"]))],
    )

    return params, gp, predictions, logger


def get_optimiser(name: str, lr: float) -> optax.GradientTransformation:
    try:
        optimiser = getattr(optax, name)

    except AttributeError as atr:
        msg = f"Optimiser {name} unknown."
        raise ValueError(msg) from atr

    else:
        return optimiser(learning_rate=lr)


def sample_from_gp(key: ArrayLike, gp: GP, X: Array, num_samples: int) -> list[Dataset]:
    "Sample from a GP posterior at locations X."

    # Covariance tensors:
    Cxs = kernels.cov_matrix(gp.k, gp.data.X, X)  # [N, M, D, D]
    Cxx = kernels.cov_matrix(gp.k, X, X)  # [M, M, D, D]

    # Covariance matrices:
    Kxs = kernels.tensor_to_matrix(Cxs)  # [D*N, D*M]
    Kxx = kernels.tensor_to_matrix(Cxx)  # [D*M, D*M]

    f_pred = Kxs.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, Kxs, lower=True)
    covar = Kxx - v.T @ v
    L = jnp.linalg.cholesky(covar + _default_jitter * jnp.eye(covar.shape[0]))

    U = jr.normal(key, shape=(num_samples, L.shape[0], 1))
    samples = jax.vmap(lambda u: f_pred + L @ u)(U)

    M = X.shape[0]
    D = gp.data.Y.shape[1]

    return [Dataset(X=X, Y=sample.reshape(M, D)) for sample in samples]


def sample_from_std_gp(
    key: ArrayLike, gp: GP, X: Array, num_samples: int
) -> list[Dataset]:
    "Sample from a GP posterior at locations X."

    # Covariance tensors:
    Kxs = kernels.cov_matrix(gp.k, gp.data.X, X)  # [N, M]
    Kxx = kernels.cov_matrix(gp.k, X, X)  # [M, M,]

    f_pred = Kxs.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, Kxs, lower=True)
    covar = Kxx - v.T @ v
    L = jnp.linalg.cholesky(covar + _default_jitter * jnp.eye(covar.shape[0]))

    U = jr.normal(key, shape=(num_samples, L.shape[0], 1))
    samples = jax.vmap(lambda u: f_pred + L @ u)(U)

    M = X.shape[0]
    D = gp.data.Y.shape[1]

    return [Dataset(X=X, Y=sample.reshape(M, D)) for sample in samples]


def sample_from_msp_gp(
    key: ArrayLike, gp: GP, X: Array, num_samples: int
) -> list[Dataset]:
    "Sample from a GP posterior at locations X."
    # Covariance tensors - For now N=2 and M=1
    B = gp.k.B(gp.data.X, X)  # [D*N, D*M]

    f_pred = B.T @ gp.alpha
    v = jax.scipy.linalg.solve_triangular(gp.L, B, lower=True)
    covar = gp.k.D(X, X) - v.T @ v
    L = jnp.linalg.cholesky(covar + 1e-10 * jnp.eye(covar.shape[0]))

    U = jr.normal(key, shape=(num_samples, L.shape[0], 1))
    samples = jax.vmap(lambda u: f_pred + L @ u)(U)

    M = X.shape[0]

    return [Dataset(X=X, U=sample.reshape(M, 1)) for sample in samples]


def s_epgp(epgp: EPGP) -> Callable:
    "The kernel from Ehrenpreis-Palamodov GPs."

    c1, c2 = jnp.split(epgp.c, 2)
    c1 = jnp.expand_dims(c1, 1) * jnp.array([1 + 1.0j, 1 - 1.0j])
    c2 = jnp.expand_dims(c2, 1) * jnp.array([1 - 1.0j, 1 + 1.0j])
    cc = jnp.concatenate([c1, c2])

    def k(x, y) -> Scalar:
        return (
            jnp.exp(jnp.inner(cc, x)).conj().T
            @ jnp.diag(jnp.exp(epgp.log_Sigma))
            @ jnp.exp(jnp.inner(cc, y))
        )

    return k


# def epgp_phi_torch(c, X) -> torch.Tensor:
#     c1, c2 = c.chunk(2)
#     c1 = c1.unsqueeze(1) * torch.tensor([1 + 1.0j, 1 - 1.0j])
#     c2 = c2.unsqueeze(1) * torch.tensor([1 - 1.0j, 1 + 1.0j])
#     cc = torch.cat([c1, c2])
#     return cc.inner(X).exp()


def epgp_nlml(params: PyTree, data: Dataset) -> Array:
    phi = epgp_phi(params["c"], data.X)
    A = phi @ phi.conj().T + jnp.diag(
        jnp.exp(params["log_sigma_n"] - params["log_Sigma"])
    )
    L = jnp.linalg.cholesky(A)
    alpha = jax.scipy.linalg.solve_triangular(L, phi @ data.U, lower=True)

    nlml = (
        1
        / (2 * jnp.exp(params["log_sigma_n"]))
        * (jnp.linalg.norm(data.U) ** 2 - jnp.linalg.norm(alpha) ** 2)
    )
    nlml += (phi.shape[1] - phi.shape[0]) / 2 * params["log_sigma_n"]
    nlml += jnp.log(jnp.diag(L).real).sum()
    nlml += 0.5 * params["log_Sigma"].sum()

    return nlml


# def epgp_nlml_torch(params, data) -> torch.Tensor:
#     phi = epgp_phi_torch(params["c"], data.X)
#     A = phi @ phi.H + torch.diag_embed(
#         (params["log_sigma_n"] - params["log_Sigma"]).exp()
#     )
#     L = torch.linalg.cholesky(A)
#     alpha = torch.linalg.solve_triangular(L, phi @ data.U, upper=False)

#     nlml = (
#         1
#         / (2 * params["log_sigma_n"].exp())
#         * (data.U.norm().square() - alpha.norm().square())
#     )
#     nlml += (phi.shape[1] - phi.shape[0]) / 2 * params["log_sigma_n"]
#     nlml += L.diag().real.log().sum()
#     nlml += 0.5 * params["log_Sigma"].sum()

#     return nlml


def epgp_phi(c, X) -> Array:
    c1, c2 = jnp.split(c, 2)
    c1 = jnp.expand_dims(c1, 1) * jnp.array([1 + 1.0j, 1 - 1.0j])
    c2 = jnp.expand_dims(c2, 1) * jnp.array([1 - 1.0j, 1 + 1.0j])
    cc = jnp.concatenate([c1, c2])
    return jnp.exp(jnp.inner(cc, X))


def fit_epgp(
    params: PyTree,
    training_set: Dataset,
    optimiser: optax.GradientTransformation,
    num_epochs: int,
    printing: bool = True,
) -> tuple[PyTree, Logger_EPGP]:
    "Fit a GP to data."

    loss_grad_fn = jax.value_and_grad(epgp_nlml)

    @jax.jit
    def step_fn(
        params: PyTree,
        opt_state: optax.OptState,
        data: Dataset,
    ) -> tuple[PyTree, optax.OptState, float]:
        "Step function for the optimiser."
        nlml, grad = loss_grad_fn(params, data)
        # https://github.com/jax-ml/jax/issues/15872
        # Other convention for grad of complex numbers
        update, opt_state = optimiser.update(
            {
                "log_Sigma": grad["log_Sigma"],
                "log_sigma_n": grad["log_sigma_n"],
                "c": jnp.conjugate(grad["c"]),
            },
            opt_state,
        )
        params = optax.apply_updates(params, update)
        return params, opt_state, nlml

    logger = Logger_EPGP(epochs=[], nlml=[], Sigmas=[], sigma_n=[], c=[])
    pbar = tqdm.tqdm(range(num_epochs), desc="Epoch", disable=not printing)

    opt_state = optimiser.init(params)
    try:
        for epoch in pbar:
            params, opt_state, nlml = step_fn(params, opt_state, training_set)

            logger["epochs"].append(epoch)
            logger["nlml"].append(nlml)
            logger["Sigmas"].append(jnp.exp(params["log_Sigma"]))
            logger["sigma_n"].append(float(jnp.exp(params["log_sigma_n"])))
            logger["c"].append(float(params["c"][0].real))

            pbar.set_description(
                f"Epoch {epoch:d}: nlml = {nlml:.4g} | "
                f"sigma0 {jnp.exp(params['log_sigma_n']):.5f} | "
                f"c std {jnp.std(params['c']):.3f}"
            )

    except KeyboardInterrupt:
        print("Training aborted.")

    return params, logger


def sample_from_epgp(
    key: ArrayLike,
    data: Dataset,
    X_test: Array,
    epgp: EPGP,
    num_samples: int,
) -> Array:
    "Sample from a GP posterior at locations X."
    alpha1 = jax.scipy.linalg.solve_triangular(epgp.L.conj().T, epgp.alpha, lower=False)
    phi_ = epgp_phi(epgp.c, X_test)
    v = jax.scipy.linalg.solve_triangular(epgp.L, phi_, lower=True)
    covar = v.conj().T @ v
    L_covar = jnp.linalg.cholesky(covar + 1e-4 * jnp.eye(covar.shape[0]))

    f_pred = jnp.real(phi_.conj().T @ alpha1)
    covar_pred = jnp.real(jnp.exp(epgp.log_sigma_n) * L_covar)

    U = jr.normal(key, shape=(num_samples, covar_pred.shape[0], 1), dtype=jnp.float64)

    samples = jax.vmap(lambda u: f_pred + covar_pred @ u)(U)
    return jnp.array(
        [sample.reshape(X_test.shape[0], data.U.shape[1])[:, 0] for sample in samples]
    )


# def sample_from_epgp_torch(
#     data: Dataset, X_test: torch.Tensor, epgp: EPGP, num_samples: int
# ) -> Array:
#     "Sample from a GP posterior at locations X."
#     alpha1 = torch.linalg.solve_triangular(epgp.L.H, epgp.alpha, upper=True)
#     phi_ = epgp_phi_torch(epgp.c, X_test)
#     v = torch.linalg.solve_triangular(epgp.L, phi_, upper=False)
#     covar = v.H @ v
#     L_covar = torch.linalg.cholesky(covar + 1e-4 * torch.eye(covar.shape[0]))

#     f_pred = (phi_.H @ alpha1).real
#     covar_pred = (torch.exp((torch.tensor)(epgp.log_sigma_n)) * L_covar).real

#     U = torch.normal(
#         0.0, torch.ones(size=(num_samples, covar_pred.shape[0], 1), dtype=torch.float64)
#     )
#     samples = torch.vmap(lambda u: f_pred + covar_pred @ u)(U)
#     return jnp.array(
#         [
#             sample.detach().numpy().reshape(X_test.shape[0], data.U.shape[1])[:, 0]
#             for sample in samples
#         ]
#     )
