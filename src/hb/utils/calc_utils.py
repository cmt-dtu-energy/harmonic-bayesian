from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp

# from interpax import interp1d, interp2d
from jaxtyping import Array, Float, PyTree


@jax.jit
def interpolant_adf(x, points, bnd_val, mu=2) -> Float:
    adf_values = jnp.array(
        [
            [
                adf_point(x, points[i, 0], points[i, 1]) ** (-mu)
                for i in range(points.shape[0])
            ]
        ]
    )
    w = adf_values / jnp.sum(adf_values, axis=1, keepdims=1)
    interp = jnp.sum(w.reshape(-1, 1) * bnd_val)

    return interp


@jax.jit
def interpolant_line(x, points, l_line, g, mu=2) -> Float:
    adf_values = jnp.array(
        [
            [
                adf_line(
                    x,
                    points[i, 0] - l_line[i, 0] / 2,
                    points[i, 0] + l_line[i, 0] / 2,
                    points[i, 1] - l_line[i, 1] / 2,
                    points[i, 1] + l_line[i, 1] / 2,
                )
                ** (-mu)
                for i in range(points.shape[0])
            ]
        ]
    )
    w = adf_values / jnp.sum(adf_values, axis=1, keepdims=1)
    g_values = jnp.array([g[i](x) for i in range(points.shape[0])])
    interp = jnp.sum(w.reshape(-1, 1) * g_values)

    return interp


@partial(jax.jit, static_argnums=(1, 2))
def adf_point(x, x0, y0) -> Float:
    return jnp.sqrt((x[0] - x0) ** 2 + (x[1] - y0) ** 2)


# ADF built from R-equivalence with m=1
def phi(x, points) -> Float:
    """
    ADF built from R-equivalence with m=1
    Eq. 10 from Sukumar, N., and Ankit Srivastava.
    "Exact imposition of boundary conditions with distance functions
    in physics-informed deep neural networks."
    Computer Methods in Applied Mechanics and Engineering 389 (2022): 114333.
    """
    adf = 0.0
    for i in range(points.shape[0]):
        phi = adf_point(x, points[i, 0], points[i, 1])
        adf = adf + 1.0 / phi
    return 1 / adf


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def adf_line(x, x0, x1, y0, y1) -> Float:
    c_x = (x1 + x0) / 2
    c_y = (y1 + y0) / 2

    L = jnp.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)

    def f_line(x) -> Float:
        return ((x[0] - x0) * (y1 - y0) - (x[1] - y0) * (x1 - x0)) / L

    def t_line(x) -> Float:
        return (1 / L) * ((L / 2) ** 2 - ((x[0] - c_x) ** 2 + (x[1] - c_y) ** 2))

    def phi(x) -> Float:
        return jnp.sqrt(t_line(x) ** 2 + f_line(x) ** 4)

    return jnp.sqrt(f_line(x) ** 2 + (phi(x) - t_line(x)) ** 2 / 4)


# ADF built from R-equivalence with m=1
def phi_line(x: Array, points: Array, l_line: Array) -> Float:
    """
    ADF built from R-equivalence with m=1
    Eq. 10 from Sukumar, N., and Ankit Srivastava.
    "Exact imposition of boundary conditions with distance functions
    in physics-informed deep neural networks."
    Computer Methods in Applied Mechanics and Engineering 389 (2022): 114333.
    """
    adf = 0.0
    for i in range(points.shape[0]):
        phi = adf_line(
            x,
            points[i, 0] - l_line[i, 0] / 2,
            points[i, 0] + l_line[i, 0] / 2,
            points[i, 1] - l_line[i, 1] / 2,
            points[i, 1] + l_line[i, 1] / 2,
        )
        adf = adf + 1.0 / phi
    return 1 / adf


@partial(jax.jit, static_argnums=(1, 2, 3, 4, 5))
def adf_rectangle(x, x0, x1, y0, y1, alpha=0) -> Float:
    def op(a, b) -> Float:
        return 1 / (1 + alpha) * (a + b - jnp.sqrt(a**2 + b**2 - 2 * alpha * a * b))

    return op(op(x[0] + x0, x1 - x[0]), op(x[1] + y0, y1 - x[1]))


def div_numerical(f: Array) -> Float:
    # Assuming 'xy' indexing
    fx_x = jnp.gradient(f[0], axis=0)
    fy_y = jnp.gradient(f[1], axis=1)
    return jnp.sum(jnp.stack([fx_x, fy_y], axis=0), axis=0)


def div3D_numerical(f: Array) -> Float:
    # Assuming 'xy' indexing
    Fx_x = jnp.gradient(f[0], axis=0)
    Fy_y = jnp.gradient(f[1], axis=1)
    Fz_z = jnp.gradient(f[2], axis=2)
    # Taking gradients of center layer only
    div = jnp.stack([Fx_x, Fy_y, Fz_z], axis=0)[:, :, :, 1]

    return div.sum(axis=0)


def curl_numerical(f: Array) -> Float:
    # Assuming 'xy' indexing
    fx_y = jnp.gradient(f[0], axis=1)
    fy_x = jnp.gradient(f[1], axis=0)
    return jnp.sum(jnp.stack([fy_x, (-1) * fx_y], axis=0), axis=0)


def curl3D_numerical(f: Array) -> Array:
    fx_y = jnp.gradient(f[0], axis=1)
    fy_x = jnp.gradient(f[1], axis=0)
    fx_z = jnp.gradient(f[0], axis=2)
    fy_z = jnp.gradient(f[1], axis=2)
    fz_x = jnp.gradient(f[2], axis=1)
    fz_y = jnp.gradient(f[2], axis=0)
    return jnp.stack([fz_y - fy_z, fx_z - fz_x, fy_x - fx_y], axis=0)[..., 1]  # type: ignore


def evaluate_div(hessian: Float[Array, "batch_size 2 2"]) -> Float:
    res = hessian.shape[0] // 4
    div = hessian[:, 0, 0] + hessian[:, 1, 1]
    int_div = jnp.concatenate(
        [
            (-1) * div[:res],  # Left
            div[res : 2 * res],  # Right
            (-1) * div[2 * res : 3 * res],  # Bottom
            div[3 * res :],  # Top
        ]
    )

    return jnp.abs(int_div.sum())


def evaluate_curl(hessian: Float[Array, "batch 2 2"]) -> Float:
    res = hessian.shape[0] // 4
    curl = hessian[:, 1, 0] - hessian[:, 0, 1]
    int_curl = jnp.concatenate(
        [
            (-1) * curl[:res],
            curl[res : 2 * res],
            curl[2 * res : 3 * res],
            (-1) * curl[3 * res :],
        ]
    )

    return jnp.abs(int_curl.sum())


def impose_dirichlet_bc(
    f: Callable[..., PyTree], primals: Array, adf: Callable, h: Callable
) -> Array:
    """
    Solution structure from Eq. 22 in Sukumar, N., and Ankit Srivastava.
    "Exact imposition of boundary conditions with distance functions
    in physics-informed deep neural networks."
    Computer Methods in Applied Mechanics and Engineering 389 (2022): 114333.
    """
    return h(primals) + adf(primals) * f(primals)


def impose_neumann_bc(
    f: Callable[..., PyTree], primals: Array, adf: Callable, h: Callable
) -> Array:
    """
    Solution structure from Eq. 24 in Sukumar, N., and Ankit Srivastava.
    "Exact imposition of boundary conditions with distance functions
    in physics-informed deep neural networks."
    Computer Methods in Applied Mechanics and Engineering 389 (2022): 114333.
    """
    n = jax.jacfwd(adf)(primals)
    p_out, t_out = jax.jvp(f, (primals,), (n,))
    res = p_out - adf(primals) * t_out - adf(primals) * h(primals)
    return jnp.reshape(res, ())


def jacobian_diag(f: Callable, primals: Array) -> PyTree:
    def comp(v) -> PyTree:
        return jax.tree_util.tree_map(lambda a: a @ v, jax.jvp(f, [primals], [v])[1])

    return jax.vmap(comp)(jnp.eye(2))


def jacobian_curl(f: Callable, primals: Array) -> PyTree:
    def comp(v) -> PyTree:
        v_mult = jnp.abs(jnp.array([v[1], v[0]]))
        return jax.tree_util.tree_map(
            lambda a: a @ v_mult, jax.jvp(f, [primals], [v])[1]
        )

    return jax.vmap(comp)(jnp.array([[0.0, -1.0], [1.0, 0.0]]))


def hessian_diag(f: Callable[..., PyTree], primals: Array) -> PyTree:
    primals = jnp.asarray(primals).ravel()
    vs = jnp.eye(primals.shape[0])

    def comp(v) -> PyTree:
        return jax.tree_util.tree_map(
            lambda a: a @ v, jax.jvp(jax.jacfwd(f), [primals], [v])[1]
        )

    return jax.vmap(comp)(vs)


def jax_diag(f: Callable[..., PyTree], primals: Array) -> PyTree:
    return jax.tree_util.tree_map(lambda a: a @ jnp.eye(2), jax.jacfwd(f)(primals))
