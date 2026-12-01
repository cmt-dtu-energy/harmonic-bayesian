"""Figure 2 (right): potential and field reconstructed from a complete boundary.

The boundary potential is the curve of ``plot_unwrapped_boundary.py``. It has no
content above mode 14, so it is stored here as the Fourier coefficients fitted to
that curve. Writes ``figs/example-reconstruction.pdf``.
"""

from argparse import ArgumentParser
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  # Register the "science" and "ieee" styles.

from hb.utils.data_utils import collocation_pts, f_laplace_fn, msp_laplace_fn
from hb.utils.plot_utils import add_arrow_to_line3D

jax.config.update("jax_enable_x64", True)

FIGS = Path(__file__).parents[1] / "figs"
RES, N_BND, N_MODES, AZIM = 128, 2000, 20, -60
# Coefficients of cos(n theta) and sin(n theta), n = 0, ..., 14
A_N = (
    -0.126, -1.777, 0.055, -0.702, -1.183, -1.716, 1.413, 2.467,
    1.292, 0.130, 0.101, -0.099, 0.088, -1.389, 1.227,
)
B_N = (
    0.000, 2.861, 0.509, 0.789, 1.445, -2.617, -0.025, 0.127,
    0.154, 0.117, 0.285, -0.057, 0.909, -0.596, -0.185,
)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIGS / "example-reconstruction.pdf")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()

    theta = np.linspace(-np.pi, np.pi, N_BND, endpoint=False)
    n = np.arange(len(A_N))
    u_bnd = np.cos(np.outer(theta, n)) @ A_N + np.sin(np.outer(theta, n)) @ B_N

    # Harmonic extension: potential on a polar grid (the gradient of r is undefined at
    # the origin, so it is avoided), field on a Cartesian grid for the streamlines
    r_g, t_g = np.meshgrid(np.linspace(1e-3, 1, 40), np.linspace(-np.pi, np.pi, 161))
    xp, yp = r_g * np.cos(t_g), r_g * np.sin(t_g)
    u = np.asarray(msp_laplace_fn(u_bnd, np.stack([xp.ravel(), yp.ravel()], -1), N_MODES))
    u = u.reshape(r_g.shape)
    pts = collocation_pts(RES, (-1, 1), indexing="xy")
    x, y = np.asarray(pts).T.reshape(2, RES, RES)
    fx, fy = np.array(f_laplace_fn(u_bnd, pts, N_MODES)).T.reshape(2, RES, RES)
    outside = x**2 + y**2 >= 1
    fx[outside], fy[outside] = np.nan, np.nan

    z_field = -2.0 * np.ptp(u_bnd)
    xb, yb = np.cos(theta), np.sin(theta)
    # The part of the boundary behind the surface is drawn before it
    front = np.cos(theta - np.deg2rad(AZIM)) >= 0

    def boundary(ax, z, mask, *style, **kwargs):
        ax.plot(*(np.where(mask, c, np.nan) for c in (xb, yb, z)), *style, **kwargs)

    with plt.style.context(["science", "ieee"]):
        plt.rcParams.update(
            {"font.family": "serif", "font.size": 16, "text.usetex": not args.no_tex}
        )
        fig = plt.figure(figsize=(4.6, 4.4))
        ax = fig.add_axes((0.0, 0.03, 0.84, 1.0), projection="3d", computed_zorder=False)

        # Bottom: field
        tmp_fig, tmp_ax = plt.subplots()
        stream = tmp_ax.streamplot(x, y, fx, fy, density=1.4)
        plt.close(tmp_fig)
        for path in stream.lines.get_paths():
            v = path.vertices
            line = ax.plot(v[:, 0], v[:, 1], np.full(len(v), z_field), "k-", lw=0.6)
            add_arrow_to_line3D(ax, line[0], z_field, arrow_locs=(0.5,), arrowsize=0.8)
        ax.plot(xb, yb, np.full_like(xb, z_field), "k-", lw=0.6)

        # Guidelines at theta = 0 and pi
        for t in (0.0, np.pi):
            u_t = u_bnd[np.argmax(np.cos(theta - t))]
            ax.plot([np.cos(t)] * 2, [np.sin(t)] * 2, [z_field, u_t], "k:", lw=0.8,
                    zorder=1)

        # Top: potential
        boundary(ax, u_bnd, ~front, "r-", lw=2.6, zorder=1)
        surf = ax.plot_surface(xp, yp, u, cmap="viridis", rcount=161, ccount=40, lw=0,
                               vmin=u_bnd.min(), vmax=u_bnd.max(), antialiased=False,
                               rasterized=True, zorder=2)
        boundary(ax, u_bnd, front, "r-", lw=1.6, zorder=3)

        ax.set_axis_off()
        ax.view_init(elev=20.0, azim=AZIM)
        ax.set_box_aspect((1, 1, 0.85), zoom=1.42)
        cax = fig.add_axes((0.86, 0.52, 0.035, 0.42))
        cbar = fig.colorbar(surf, cax=cax)
        cbar.set_label("$u$", labelpad=0, rotation=0)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=400, transparent=True)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
