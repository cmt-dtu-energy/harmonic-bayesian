"""Illustrate non-uniqueness from sparse field observations.

The figure is intentionally illustrative: noiseless observations of the field
F = -grad(u) are shown on segments of the boundary, next to several harmonic
potentials whose field matches all of them. The potentials are Fourier series with
random coefficients, conditioned on the observations.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.patches import Circle, FancyArrowPatch

from hb.utils.data_utils import collocation_pts, f_laplace_fn, msp_laplace_fn

jax.config.update("jax_enable_x64", True)

SEED = 1445
# Observed segments of the boundary: centre angle (degrees) and number of points
SEGMENTS = ((15, 4), (88, 5), (152, 3), (222, 5), (305, 4))
SPACING = 10  # degrees between the points of a segment
N_SOLUTIONS = 5
N_BOUNDARY = 400
MODES = np.arange(1, 41)
GRID_RESOLUTION = 120
OUTPUT = Path(__file__).parents[1] / "figs" / "harmonic_nonuniqueness"


def field_matrix(points: np.ndarray) -> np.ndarray:
    """Matrix from Fourier coefficients (a_n, b_n) to (F_x, F_y) at the points.

    With z = x + iy, the potential is u = Re sum_n (a_n - i b_n) z^n.
    """
    z = points[:, 0] + 1j * points[:, 1]
    dz = MODES * z[:, None] ** (MODES - 1)
    f_x = np.hstack([-dz.real, -dz.imag])
    f_y = np.hstack([dz.imag, -dz.real])
    return np.vstack([f_x, f_y])


def observed_points() -> np.ndarray:
    """Observed points on the boundary (unit circle)."""
    theta = np.deg2rad(np.concatenate(
        [centre + SPACING * (np.arange(n) - (n - 1) / 2) for centre, n in SEGMENTS]
    ))
    return np.stack([np.cos(theta), np.sin(theta)], axis=1)


def main() -> None:
    plt.rcParams.update(
        {"font.family": "serif", "font.size": 16, "text.usetex": True}
    )

    rng = np.random.default_rng(SEED)
    points = observed_points()
    A = field_matrix(points)
    # Observed field: a smooth one, so that the arrows vary gradually along a segment
    f_obs = A @ (np.tile(np.exp(-MODES / 2.0), 2) * rng.normal(size=2 * MODES.size))

    # Prior standard deviation of the coefficients, decaying with the mode
    std = np.tile(1.0 / MODES**0.8, 2)
    # Condition random coefficients on the observed field (there are more coefficients
    # than observations, so every sample matches them exactly)
    gain = (std**2 * A).T @ np.linalg.inv((std**2 * A) @ A.T)
    theta = np.linspace(-np.pi, np.pi, N_BOUNDARY, endpoint=False)
    basis = np.hstack([np.cos(np.outer(theta, MODES)), np.sin(np.outer(theta, MODES))])

    grid = collocation_pts(GRID_RESOLUTION, lim=(-1, 1), circular=False)
    grid_np = np.asarray(grid)
    inside = np.sum(grid_np**2, axis=1) <= 1.0
    n_modes = len(MODES) + 1
    potentials = []
    for _ in range(N_SOLUTIONS):
        coeffs = std * rng.normal(size=std.size)
        coeffs += gain @ (f_obs - A @ coeffs)
        boundary = jnp.asarray(basis @ coeffs)
        field = np.asarray(f_laplace_fn(boundary, jnp.asarray(points), n_modes))
        np.testing.assert_allclose(field.T.ravel(), f_obs, atol=1e-6)
        phi = np.array(msp_laplace_fn(boundary, grid, n_modes)).reshape(
            GRID_RESOLUTION, GRID_RESOLUTION
        )
        phi[~inside.reshape(GRID_RESOLUTION, GRID_RESOLUTION)] = np.nan
        potentials.append(phi)

    finite_values = np.concatenate([phi[np.isfinite(phi)] for phi in potentials])
    limit = np.quantile(np.abs(finite_values), 0.985)
    norm = colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = "RdBu_r"

    fig = plt.figure(figsize=(9.0, 3.7))
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.patch.set_alpha(0.0)
    ax.set_xlim(-1.42, 5.08)
    ax.set_ylim(-1.58, 1.06)
    ax.set_aspect("equal")
    ax.axis("off")

    # Sparse, noiseless field observations on the boundary.
    left_shift = -0.34
    left_radius = 0.84
    left_center = np.array([left_shift, -0.1])
    ax.add_patch(
        Circle(left_center, left_radius, fill=False, color="0.25", lw=1.1)
    )
    points_draw = left_radius * points + left_center
    f_x, f_y = f_obs.reshape(2, -1)
    ax.quiver(
        *points_draw.T,
        f_x,
        f_y,
        angles="xy",
        scale_units="xy",
        scale=np.hypot(f_x, f_y).max() / 0.36,
        width=0.0042,
        headlength=4,
        headaxislength=3.6,
        color="tab:red",
        zorder=10,
    )
    ax.scatter(*points_draw.T, s=20, color="k", zorder=11)
    caption_y = -1.48
    ax.text(
        left_shift,
        caption_y,
        r"Sparse observations $\mathbf{F}_{\mathrm{obs}}$ on $\Omega_{\mathrm{bd}}$",
        ha="center",
    )

    ax.add_patch(
        FancyArrowPatch(
            (1.25, 0.0),
            (2.25, 0.0),
            arrowstyle="-|>",
            mutation_scale=24,
            lw=3.8,
            color="0.25",
        )
    )
    ax.text(1.75, 0.34, "?", ha="center", va="center", fontsize=34)
    ax.text(1.75, -0.24, r"$\nabla^2u=0$", ha="center", va="center", fontsize=20)

    # Draw bottom layers first. Each layer retains the circular domain geometry.
    x = np.linspace(-1, 1, GRID_RESOLUTION)
    X, Y = np.meshgrid(x, x, indexing="ij")
    levels = np.linspace(-limit, limit, 19)
    stack_origin = np.array([3.38, -0.45])
    stack_radius = 0.68
    for layer_idx in reversed(range(N_SOLUTIONS)):
        dx = 0.25 * layer_idx
        dy = 0.16 * layer_idx
        X_draw = stack_origin[0] + stack_radius * X + dx
        Y_draw = stack_origin[1] + stack_radius * Y + dy
        ax.contourf(
            X_draw,
            Y_draw,
            potentials[layer_idx],
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
            alpha=0.96,
            zorder=2 * (N_SOLUTIONS - layer_idx),
        )
        ax.contour(
            X_draw,
            Y_draw,
            potentials[layer_idx],
            levels=9,
            colors="white",
            linewidths=0.28,
            alpha=0.65,
            zorder=2 * (N_SOLUTIONS - layer_idx) + 0.5,
        )
        rim_theta = np.linspace(0, 2 * np.pi, 400)
        ax.plot(
            stack_origin[0] + stack_radius * np.cos(rim_theta) + dx,
            stack_origin[1] + stack_radius * np.sin(rim_theta) + dy,
            color="0.25",
            lw=0.7,
            zorder=2 * (N_SOLUTIONS - layer_idx) + 1,
        )

    ax.text(
        stack_origin[0] + 0.5,
        caption_y,
        r"Plausible harmonic potentials $u$",
        ha="center",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    fig.savefig(
        OUTPUT.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
