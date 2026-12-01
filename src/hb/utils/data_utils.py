from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.numpy import arctan2, array, cos, imag, real, sin, sqrt, tensordot
from jaxtyping import Array, Float
from ml_collections import config_dict
from scipy.interpolate import RegularGridInterpolator


class Dataset(NamedTuple):
    X: Array
    Y: Array | None = None
    Y_polar: Array | None = None
    U: Array | None = None


class Batch(NamedTuple):
    c_obs: Array
    f_obs: Array
    c_gt: Array
    f_gt: Array
    msp_obs: Array | None = None
    msp_gt: Array | None = None
    c_segs: list | Array | None = None
    f_segs: list | Array | None = None
    segs: list | Array | None = None
    direction: list | Array | None = None


def sph(x: float, y: float) -> tuple[Array, Array]:
    return sqrt(x**2 + y**2), arctan2(y, x)


def cart(R: float, theta: Array) -> Array:
    return jnp.array([R * cos(theta), R * sin(theta)])


def mode(n, r, theta) -> Array:
    # Factor r*n comes from solution to Laplace's equation in polar coordinates
    return jnp.stack([cos(n * theta) * r**n, sin(n * theta) * r**n])


def polar_field(
    f_cart: Float[Array, "2 1"], pt_cart: Float[Array, "2 1"]
) -> Float[Array, "1 2"]:
    """Convert Cartesian field to radial and tangential component at point p."""
    theta = sph(*pt_cart)[1]
    return jnp.array(
        [
            cos(theta) * f_cart[0] + sin(theta) * f_cart[1],
            -sin(theta) * f_cart[0] + cos(theta) * f_cart[1],
        ]
    )


def get_polar_field_2D(
    f_cart: Float[Array, "N 2"], pts_cart: Float[Array, "N 2"]
) -> Float[Array, "2 N"]:
    return (jax.vmap(polar_field, (0, 0))(f_cart, pts_cart)).T


def get_polar_angle_2D(pts_cart: Float[Array, "N 2"]) -> Float[np.ndarray, "N 1"]:
    return np.array(jax.vmap(sph)(pts_cart[:, 0], pts_cart[:, 1]))[1]


def cart_field(field_polar, p) -> Array:
    _, theta = sph(*p)
    return jnp.array(
        [
            cos(theta) * field_polar[0] - sin(theta) * field_polar[1],
            sin(theta) * field_polar[0] + cos(theta) * field_polar[1],
        ]
    )


@jax.jit
def _potential(coeffs, p) -> Array:
    r, theta = sph(*p)
    ks = jnp.arange(0, coeffs.size // 2)
    modes = jax.vmap(mode, (0, None, None))(ks, r, theta)
    return tensordot(modes, coeffs.T, axes=2)


potential = jax.vmap(_potential, (None, 0))
lp_field = jax.vmap(jax.grad(_potential, argnums=1), (None, 0))


@jax.jit
def decompose(sample) -> Array:
    # Nyquist frequency is the maximum natural frequency that can be fitted
    # with signal measured in 1/N intervalss
    n_max = sample.shape[0] // 2 + 1

    # Factor of 2 as negative and positive mode terms of the complex Fourier series
    # Division by number of points as numpy outputs unscaled complex coefficients
    F = 2 * (jnp.fft.rfft(sample) / sample.shape[0])

    # Swap signs of all odd FFT bins to perform circular shift of input signal
    # Shift power, i.e., abs(F)^2/N, from N/2 + 1 to 0
    alternating_signs = array([(-1) ** n for n in range(n_max)])
    a_n = real(F[:n_max]) * alternating_signs
    b_n = -imag(F[:n_max]) * alternating_signs

    # Adjust the Nyquist frequency as it contains already the positive and negative part
    if sample.shape[0] % 2 == 0:
        a_n = a_n.at[-1].set(real(F[-1]) / 2)

    # Adjust DC component for soluton of Fourier series
    a_n = a_n.at[0].set(a_n[0] / 2)

    return jnp.stack([a_n, b_n], axis=0)


def coeffs_field(coeffs, R=1) -> Array:
    factor = R / jnp.array(list(range(coeffs.shape[1])))
    # a_0 component is not dependent on r
    factor = factor.at[0].set(0)
    return coeffs * factor


def extend(coeffs, R) -> Array:
    scaling = jnp.array([R**n for n in range(coeffs.shape[1])])
    return coeffs / scaling


def msp_laplace_fn(msp, coords, n_modes) -> Array:
    return potential(decompose(msp)[:, :n_modes], coords)


def msp_laplace_field_fn(field_r, coords, n_modes) -> Array:
    coeffs = coeffs_field(decompose(field_r)[:, :n_modes])
    return potential(coeffs, coords)


def f_laplace_fn(msp, coords, n_modes, R=1) -> Array:
    coeffs = extend(decompose(msp)[:, :n_modes], R)
    return -lp_field(coeffs, coords)


def f_laplace_field_fn(field_r, coords, n_modes, R=1) -> Array:
    coeffs = coeffs_field(decompose(field_r)[:, :n_modes], R)
    return -lp_field(coeffs, coords)


def get_path(cfg: config_dict.ConfigDict, hmc: bool = False) -> Path:
    data_origin = str(cfg.data.field_idx) if cfg.data.from_db else Path("fn")
    out_path = (
        Path(__file__).parent.resolve()
        / ".."
        / ".."
        / ".."
        / "output"
        / ("msp-circ" if hmc else cfg.arch.setup)
        / f"{int(cfg.data.percentage * 100)!s}_{cfg.data.noise}"
        / data_origin
        / f"{(cfg.data.mask_seed)!s}_{(cfg.data.size_seg)!s}"
        / str(cfg.arch.seed)
    )
    out_path.mkdir(parents=True, exist_ok=True)

    return out_path


def collocation_pts(n_eval, lim=(0, 1), indexing="ij", circular=False) -> Array:
    X, Y = jnp.meshgrid(
        jnp.linspace(lim[0], lim[1], n_eval),
        jnp.linspace(lim[0], lim[1], n_eval),
        indexing=indexing,
    )
    pts = jnp.stack([X.flatten(), Y.flatten()], axis=-1)
    if circular:
        # Filter points to only include those within the circular domain
        distances = jnp.sqrt((pts[:, 0]) ** 2 + (pts[:, 1]) ** 2)
        mask = distances <= 1.0
        pts = pts[mask]
    return pts


def _part1by1(x: Array) -> Array:
    """Dilate bits: 00000000abcdefgh → a0b0c0d0e0f0g0h0"""
    x &= 0x0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    return x


def morton_encode_2d(x: Array, y: Array) -> Array:
    """
    x, y: uint32 arrays of same shape
    returns: uint32 Morton codes
    """
    return _part1by1(x) | (_part1by1(y) << 1)


def morton_order(points, bits=16) -> tuple[Array, Array]:
    """
    points: (N, 2) float32/float64 array in [0, 1]^2
    bits:   number of quantization bits (≤16 recommended)

    returns:
        order: (N,) int32 permutation indices
        morton_idx: (N,) uint32 Morton codes
    """
    points = jnp.asarray(points)

    max_val = (1 << bits) - 1

    q = jnp.clip(
        (points * max_val).astype(jnp.uint32),
        0,
        max_val,
    )

    morton_idx = morton_encode_2d(q[:, 0], q[:, 1])
    order = jnp.argsort(morton_idx)

    return order, morton_idx


def sample_pts_in_disk(key, n_eval, R=1.0, center=(0.0, 0.0)) -> Array:
    key_u, key_v = jr.split(key, 2)
    U = jr.uniform(key_u, shape=(n_eval,))
    V = jr.uniform(key_v, shape=(n_eval,))

    r = R * jnp.sqrt(U)
    theta = 2 * jnp.pi * V

    x = center[0] + r * jnp.cos(theta)
    y = center[1] + r * jnp.sin(theta)

    pts = jnp.column_stack((x, y))
    # Map to unit square
    pts_unit = (pts + R) / (2 * R)

    return pts[morton_order(pts_unit)[0]]


def bnd_pts(res, lim=(0, 1)) -> list[Array]:
    """Return boundary coordinates (l, r, b, t) of a square domain."""
    x = jnp.linspace(lim[0], lim[1], res)
    return [
        jnp.array([[lim[0], x[i]] for i in range(res)]),
        jnp.array([[lim[1], x[i]] for i in range(res)]),
        jnp.array([[x[i], lim[0]] for i in range(res)]),
        jnp.array([[x[i], lim[1]] for i in range(res)]),
    ]


def bnd_collocation_pts(
    n_eval: int, R: float = 1.0, offset: tuple[float, float] = (0.0, 0.0)
) -> Array:
    theta = jnp.linspace(-jnp.pi, jnp.pi, n_eval, endpoint=False)
    return (cart(R, theta) + jnp.array(offset).reshape(2, 1)).T


def bnd_val(field, lim=(0, 1), indexing="xy") -> list[Array]:
    """Return the boundary of a field in direction of the specified direction.

    Args:
        f (Array): 2-D dimensional magnetic field of shape (2, res, res)
        lim (List): Boundary limits. Defaults to [0, 1].
        indexing (str, optional): Indexing of the meshgrid. Defaults to "xy".

    Returns:
        f_l (Array): Left boundary of shape (res, 2)
        f_r (Array): Right boundary of shape (res, 2)
        f_b (Array): Bottom boundary of shape (res, 2)
        f_t (Array): Top boundary of shape (res, 2)
        coords (Array): List of boundary coordinates of shape 4 * (res, 2)

    """
    f = jnp.stack([jnp.ravel(field[0]), jnp.ravel(field[1])], axis=-1)

    x = jnp.linspace(lim[0], lim[1], field.shape[1])
    y = jnp.linspace(lim[0], lim[1], field.shape[1])
    X, Y = jnp.meshgrid(x, y, indexing=indexing)

    idx_l = jnp.where(jnp.ravel(X) == x[0])[0]
    idx_r = jnp.where(jnp.ravel(X) == x[-1])[0]
    idx_b = jnp.where(jnp.ravel(Y) == y[0])[0]
    idx_t = jnp.where(jnp.ravel(Y) == y[-1])[0]

    return [f[idx_l], f[idx_r], f[idx_b], f[idx_t]]


def mask_data(
    mask, f_bnd, msp_bnd, c_bnd, res, size_seg
) -> tuple[
    list[Array], list[Array], list[Array], list[list[float]], list[tuple[int, int, int]]
]:
    """Get coordinates and field values of masked data.

    Args:
        mask (Array): Mask of shape (4, n_segs)
        f_bnd (Array): Boundary field values of shape 4 * (res, 2)
        c_bnd (Array): Boundary coordinates of shape 4 * (res, 2)
        res (int): Resolution of field data
        size_seg (int): Evaluation points in segment

    Returns:
        f_masked (Array): Masked field values of shape (n_vals, 2)
        c_masked (Array): Masked coordinates of shape (n_vals, 2)
        segs (Array): Description of shape (n_segs_obs, [px, py, lx, ly])
        direction (Array): Segment direction of shape (n_segs_obs, [dx, dy, sign])
    """
    n_segs = res // size_seg
    c_masked, f_masked, msp_masked, direction, segs = [], [], [], [], []
    offsets = [(0, 0, 1), (1, 0, 1), (0, 1, 0), (1, 1, 0)]
    directions = [(1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]

    for i in range(4):
        count = 0

        for j in range(n_segs):
            if mask[i, j] == 0:
                continue

            if j + 1 == n_segs or mask[i, j + 1] == 0:
                px = offsets[i][0] if i < 2 else (j - count) * (1 / n_segs)
                py = (j - count) * (1 / n_segs) if i < 2 else offsets[i][0]

                lx = offsets[i][1] * (count + 1) * (1 / n_segs)
                ly = offsets[i][2] * (count + 1) * (1 / n_segs)

                idx_l = (j - count) * size_seg
                idx_r = (j + 1) * size_seg

                f_masked.append(f_bnd[i][idx_l:idx_r])
                if msp_bnd is not None:
                    msp_masked.append(msp_bnd[i][idx_l:idx_r])
                c_masked.append(c_bnd[i][idx_l:idx_r])
                segs.append([px, py, lx, ly])
                direction.append(directions[i])

                count = 0

            else:
                count += 1

    return (
        c_masked,
        f_masked,
        msp_masked,
        segs,
        direction,
    )


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def msp_dipole(r, r0x, r0y, mx, my) -> Array:
    d = r - jnp.array([r0x, r0y])
    d_norm = jnp.linalg.norm(d)
    m_dot_r = jnp.dot(jnp.array([mx, my]), d)
    return m_dot_r / d_norm / (2 * jnp.pi * d_norm)


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def h_dipole(r, r0x, r0y, mx, my) -> Array:
    return (-1) * jax.grad(lambda x: msp_dipole(x, r0x, r0y, mx, my))(r)


def field_generator(n_sources, obs_lim=(0, 1), key=None) -> tuple[Callable, Callable]:
    if key is None:
        key = jr.PRNGKey(0)
    key, subkey = jr.split(key, 2)
    m, r0 = jnp.split(jr.normal(subkey, shape=(n_sources, 4)), 2, axis=-1)

    # Move r0 away from measurement area [obs_lim, obs_lim]
    r_obs = (obs_lim[1] - obs_lim[0]) / 2
    r0 = jnp.where(
        jnp.expand_dims((r0[:, 0] < r_obs) & (r0[:, 1] < r_obs), axis=-1),
        r0 - jnp.sqrt(r_obs),
        r0,
    )
    r0 = jnp.where(
        jnp.expand_dims((r0[:, 0] > r_obs) & (r0[:, 1] < r_obs), axis=-1),
        r0 - jnp.array([-jnp.sqrt(r_obs), jnp.sqrt(r_obs)]),
        r0,
    )
    r0 = jnp.where(
        jnp.expand_dims((r0[:, 0] < r_obs) & (r0[:, 1] > r_obs), axis=-1),
        r0 - jnp.array([jnp.sqrt(r_obs), -jnp.sqrt(r_obs)]),
        r0,
    )
    r0 = jnp.where(
        jnp.expand_dims((r0[:, 0] > r_obs) & (r0[:, 1] > r_obs), axis=-1),
        r0 + jnp.sqrt(r_obs),
        r0,
    )

    r0x = [float(r0[i, 0]) for i in range(n_sources)]
    r0y = [float(r0[i, 1]) for i in range(n_sources)]
    mx = [float(m[i, 0]) for i in range(n_sources)]
    my = [float(m[i, 1]) for i in range(n_sources)]

    def total_field(x) -> Array:
        field = jnp.array(0.0)
        for i in range(n_sources):
            field = field + jax.grad(msp_dipole)(x, r0x[i], r0y[i], mx[i], my[i])
        return field

    def total_msp(x) -> Array:
        msp = jnp.array(0.0)
        for i in range(n_sources):
            msp = msp + msp_dipole(x, r0x[i], r0y[i], mx[i], my[i])
        return msp

    return total_field, total_msp


def get_circular_data(
    coords: Array, field: Array, res: int, lim: tuple[float, float] = (-1, 1)
) -> Float[Array, "N 2"]:
    """Get field values at boundary points. "ij" indexing is assumed."""
    X = np.linspace(lim[0], lim[1], res)
    Y = np.linspace(lim[0], lim[1], res)

    # Assumes "ij" indexing of data
    fx = RegularGridInterpolator((X, Y), np.array(field[0]))
    fy = RegularGridInterpolator((X, Y), np.array(field[1]))
    f_bnd = jnp.stack(
        [
            fx((coords[:, 0], coords[:, 1])),
            fy((coords[:, 0], coords[:, 1])),
        ],
        axis=-1,
    )
    return f_bnd


def get_circular_data_1D(
    coords: Array, field: Array, res: int, lim: tuple[float, float] = (-1, 1)
) -> Float[Array, "N 1"]:
    """Get field values at boundary points. "ij" indexing is assumed."""
    X = np.linspace(lim[0], lim[1], res)
    Y = np.linspace(lim[0], lim[1], res)

    # Assumes "ij" indexing of data
    return jnp.array(
        RegularGridInterpolator((X, Y), np.array(field[0]))(
            (coords[:, 0], coords[:, 1])
        )
    )


def get_data_from_db(
    cfg: config_dict.ConfigDict,
) -> tuple[Array | list[Array], Array | list[Array], Array]:
    db_path = (
        Path(__file__).parent.resolve()
        / ".."
        / ".."
        / ".."
        / "data"
        / f"magfield_{cfg.data.res!r}.h5"
    )
    key = jr.PRNGKey(cfg.data.gen_seed)
    key, disk_key = jr.split(key, 2)
    f_xy = h5py.File(db_path, mode="r")["field"][cfg.data.field_idx]
    f_ij = jnp.stack([f_xy[0].T, f_xy[1].T], axis=0)

    if cfg.data.arbitrary:
        c_bnd = jnp.concatenate(
            [
                bnd_collocation_pts(cfg.data.circ_res, R=1.0),
                sample_pts_in_disk(disk_key, cfg.data.circ_res_2d, R=1.0),
            ]
        )
        f_bnd = get_circular_data(c_bnd, f_ij, cfg.data.res, cfg.data.lim)
    else:
        c_bnd = bnd_collocation_pts(cfg.data.circ_res, R=cfg.data.r)
        f_bnd = get_circular_data(c_bnd, f_ij, cfg.data.res, cfg.data.lim)

    return c_bnd, f_bnd, f_ij


def get_data_from_fn(
    cfg: config_dict.ConfigDict,
) -> tuple[Array | list[Array], Array | list[Array], Array | list[Array]]:
    key = jr.PRNGKey(cfg.data.gen_seed)
    key, field_key, disk_key = jr.split(key, 3)

    if cfg.data.function == "polynomial":

        def potential_fn(r) -> Array:
            return (r[0] ** 3 - 3 * r[0] * r[1] ** 2) / 8

        field_fn = jax.grad(potential_fn)

    elif cfg.data.function == "logarithmic":

        def potential_fn(r) -> Array:
            return -jnp.log(r[0] ** 2 + r[1] ** 2)

        field_fn = jax.grad(potential_fn)

    else:
        field_fn, potential_fn = field_generator(
            n_sources=cfg.data.field_idx, obs_lim=cfg.data.lim, key=field_key
        )

    if cfg.data.arbitrary:
        c_bnd = jnp.concatenate(
            [
                bnd_collocation_pts(cfg.data.data.circ_res, R=1.0),
                sample_pts_in_disk(disk_key, cfg.data.circ_res_2d, R=1.0),
            ]
        )
    else:
        c_bnd = bnd_collocation_pts(cfg.data.circ_res, R=cfg.data.r)

    f_bnd = jnp.negative(jax.vmap(field_fn)(c_bnd))
    msp_bnd = jax.vmap(potential_fn)(c_bnd) - jax.vmap(potential_fn)(c_bnd[0:1])[0]

    return c_bnd, f_bnd, msp_bnd


def get_data(cfg: config_dict.ConfigDict, msp_pinn: Callable | None = None) -> Batch:
    _, mask_key, noise_field, noise_msp = jr.split(
        jr.PRNGKey(cfg.data.mask_seed), num=4
    )

    if cfg.data.from_db:
        c_bnd, f_bnd, _ = get_data_from_db(cfg)
        msp_bnd = (
            None if msp_pinn is None else msp_pinn(c_bnd) - msp_pinn(c_bnd[0:1])[0]
        )

    else:
        c_bnd, f_bnd, msp_bnd = get_data_from_fn(cfg)

    res = (
        (int)(cfg.data.circ_res_2d) if cfg.data.arbitrary else (int)(cfg.data.circ_res)
    )
    mask = jr.choice(
        mask_key,
        jnp.array([0, 1]),
        shape=(res // (int)(cfg.data.size_seg),),
        p=jnp.array([1 - float(cfg.data.percentage), float(cfg.data.percentage)]),
    )
    mask = jnp.repeat(mask, cfg.data.size_seg)
    idx = jnp.nonzero(mask[:res])[0]

    if cfg.data.arbitrary:
        c_obs = c_bnd[cfg.data.circ_res :][idx]
        gt = f_bnd[cfg.data.circ_res :][idx]
        f_shape = f_bnd[cfg.data.circ_res :][idx].shape
        msp_shape = (
            msp_bnd[cfg.data.circ_res :][idx].shape if msp_bnd is not None else None
        )
    else:
        c_obs = c_bnd[idx]
        gt = f_bnd[idx]
        f_shape = f_bnd[idx].shape
        msp_shape = msp_bnd[idx].shape if msp_bnd is not None else None

    noise = jr.normal(noise_field, shape=f_shape) * float(cfg.data.noise)
    gt += noise

    if msp_bnd is not None:
        noise_msp = jr.normal(noise_msp, shape=msp_shape) * float(cfg.data.noise)
        msp_obs = (
            msp_bnd[cfg.data.circ_res :][idx] if cfg.data.arbitrary else msp_bnd[idx]
        )
        msp_obs += noise_msp
    else:
        msp_obs = None

    data = Batch(
        c_obs=c_obs,
        f_obs=gt,
        c_gt=c_bnd,
        f_gt=f_bnd,
        msp_obs=msp_obs,
        msp_gt=msp_bnd,
    )

    return data
