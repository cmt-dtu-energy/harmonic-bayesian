"""Posterior counterpart of Figure 2: boundary potential and harmonic reconstruction.

Reads the samples written by ``montage_samples.py`` and writes two files, placed
side by side in LaTeX like Figure 2:

  <prefix>-boundary.pdf  unwrapped boundary potential: posterior mean (red) with a
                         +-3 std band, ground truth (black) and the observed
                         segments (grey)
  <prefix>-montage.pdf   posterior-mean potential over the disk with the boundary
                         band, above the posterior-mean field (streamlines) and the
                         posterior std of the field (grey); observations in red

Every sample is reconstructed from its radial field on the boundary, so all
potentials (samples and truth) have zero mean on the boundary.

Run from experiments/:
    python montage_plot.py ../output/montage_samples.npz
"""

from argparse import ArgumentParser
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  # Register the "science" and "ieee" styles.
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from hb.utils.data_utils import f_laplace_field_fn, get_polar_field_2D, msp_laplace_field_fn
from hb.utils.plot_utils import add_arrow_to_line3D

jax.config.update("jax_enable_x64", True)

FIGS = Path(__file__).parents[1] / "figs"
N_MODES, N_SAMPLES, K_STD = 20, 250, 3
RED = "red"


def reconstruct(fr, P, C, X_bnd):
    """Potential and field of each sample from its radial field on the boundary."""
    def vm(fn, *args):
        return np.asarray(jax.vmap(fn, (0, None, None))(*args, N_MODES))

    return (
        vm(msp_laplace_field_fn, -fr, P),      # potential on the polar grid
        vm(f_laplace_field_fn, -fr, P),        # field on the polar grid
        vm(f_laplace_field_fn, -fr, C),        # field on the Cartesian grid
        vm(msp_laplace_field_fn, -fr, X_bnd),  # potential on the boundary
    )


def segments(theta_obs, gap):
    """(start, end) angles of contiguous observed segments."""
    t = np.sort(theta_obs)
    breaks = np.flatnonzero(np.diff(t) > gap)
    return list(zip(t[np.r_[0, breaks + 1]], t[np.r_[breaks, len(t) - 1]], strict=True))


def plot_boundary(theta, u_mean, u_std, u_gt, theta_obs, out, usetex):
    order = np.argsort(theta)
    t, m, s, g = theta[order], u_mean[order], u_std[order], u_gt[order]
    with plt.style.context(["science", "ieee"]):
        plt.rcParams.update({"font.family": "serif", "font.size": 16, "text.usetex": usetex})
        fig, ax = plt.subplots(figsize=(6, 2.1))
        for a, b in segments(theta_obs, gap=3 * 2 * np.pi / len(theta)):
            ax.axvspan(a, b, color="0.8", lw=0, zorder=0)
        ax.fill_between(t, m - K_STD * s, m + K_STD * s, color=RED, alpha=0.2, lw=0)
        ax.plot(t, g, color="k", linewidth=0.8, linestyle="-")
        ax.plot(t, m, color=RED, linewidth=1.2, linestyle="-")
        ax.set_xlim(-3.5, 3.5)
        ax.set_xlabel(r"$\theta$")
        ax.set_ylabel(r"$u|_{\Omega_{\mathrm{bd}}}$")
        twin = ax.twinx()
        twin.set_ylim(ax.get_ylim())
        fig.savefig(out, bbox_inches="tight", transparent=True)
        plt.close(fig)


def plot_montage(d, r, u_lim, out, usetex):
    X_bnd, X_obs = d["X_bnd"], d["X_obs"]
    order = np.argsort(np.arctan2(X_bnd[:, 1], X_bnd[:, 0]))
    xb, yb = X_bnd[order, 0], X_bnd[order, 1]
    Xg, Yg = r["r_g"] * np.cos(r["t_g"]), r["r_g"] * np.sin(r["t_g"])
    z_field = -3.2 * u_lim
    s_norm = Normalize(0, r["sF"].max())
    u_norm = Normalize(-u_lim, u_lim)

    plt.rcParams.update({"font.family": "serif", "font.size": 15, "text.usetex": usetex})
    fig = plt.figure(figsize=(5, 5.4))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)

    # Bottom: posterior std of the field, mean-field streamlines, observations
    ax.plot_surface(Xg, Yg, np.full_like(Xg, z_field),
                    facecolors=plt.cm.Greys(s_norm(r["sF"])), shade=False,
                    linewidth=0, antialiased=False, zorder=0, rasterized=True)
    tmp_fig, tmp_ax = plt.subplots()
    stream = tmp_ax.streamplot(r["XC"], r["YC"], r["Fx"], r["Fy"], density=1.1)
    plt.close(tmp_fig)
    for path in stream.lines.get_paths():
        v = path.vertices
        line = ax.plot(v[:, 0], v[:, 1], np.full(len(v), z_field), c="k", lw=0.35,
                       zorder=1)
        add_arrow_to_line3D(ax, line[0], z_field, arrow_locs=(0.5,), arrowsize=0.4)
    ax.plot(xb, yb, np.full_like(xb, z_field), c="k", lw=0.6, zorder=1)
    ax.scatter(X_obs[:, 0], X_obs[:, 1], np.full(len(X_obs), z_field), c=RED, s=4,
               depthshade=False, zorder=2)

    # Top: posterior-mean potential with the +-3 std band on the boundary
    ax.plot_surface(Xg, Yg, r["u"], facecolors=plt.cm.viridis(u_norm(r["u"])),
                    shade=False, linewidth=0, antialiased=False, zorder=3,
                    rasterized=True)
    ub, us = r["ub"][order], r["ub_std"][order]
    lo, hi = ub - K_STD * us, ub + K_STD * us
    quads = [[(xb[i], yb[i], lo[i]), (xb[i + 1], yb[i + 1], lo[i + 1]),
              (xb[i + 1], yb[i + 1], hi[i + 1]), (xb[i], yb[i], hi[i])]
             for i in range(len(xb) - 1)]
    ax.add_collection3d(Poly3DCollection(quads, facecolor=RED, alpha=0.25, rasterized=True,
                                         edgecolor="none", zorder=4))
    ax.plot(xb, yb, ub, c=RED, lw=1.5, zorder=5)

    # Guidelines at theta = 0 and pi, as in Figure 2
    for t in (0.0, np.pi):
        ax.plot([np.cos(t)] * 2, [np.sin(t)] * 2, [z_field, 0], "k:", lw=0.5)

    ax.set_box_aspect((1, 1, 1.1), zoom=1.25)
    ax.view_init(elev=30, azim=-60)
    ax.set_zlim(z_field, u_lim)
    ax.axis("off")

    cb = fig.colorbar(plt.cm.ScalarMappable(s_norm, "Greys"), ax=ax, shrink=0.4,
                      aspect=16, pad=0.0, location="bottom")
    cb.set_label(r"$\|\mathrm{std}(\mathbf{F})\|$")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--prefix", type=Path, default=FIGS / "posterior-reconstruction")
    parser.add_argument("--method", default="hmc")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()

    d = np.load(args.samples)
    X_bnd, X_obs = d["X_bnd"], d["X_obs"]
    theta = np.arctan2(X_bnd[:, 1], X_bnd[:, 0])

    # Evaluation grids: polar for surfaces (the gradient of r is undefined at the
    # origin, so it is avoided), Cartesian for the streamlines
    r_g, t_g = np.meshgrid(np.linspace(1e-3, 1, 30), np.linspace(-np.pi, np.pi, 121))
    P = np.stack([r_g * np.cos(t_g), r_g * np.sin(t_g)], -1).reshape(-1, 2)
    xc = np.linspace(-1, 1, 80)
    XC, YC = np.meshgrid(xc, xc)
    C = np.stack([XC.ravel(), YC.ravel()], -1)

    fr = d[f"Fr_{args.method}"]
    fr = fr[np.linspace(0, len(fr) - 1, min(N_SAMPLES, len(fr))).astype(int)]
    pot, f_p, f_c, u_bnd = reconstruct(fr, P, C, X_bnd)
    fr_gt = np.asarray(get_polar_field_2D(d["Y_gt"], X_bnd))[0]
    u_gt = reconstruct(fr_gt[None], P, C, X_bnd)[3][0]

    F = f_c.mean(0).reshape(*XC.shape, 2)
    outside = XC**2 + YC**2 > 1
    Fx, Fy = F[..., 0].copy(), F[..., 1].copy()
    Fx[outside], Fy[outside] = np.nan, np.nan
    r = {
        "r_g": r_g, "t_g": t_g, "XC": XC, "YC": YC, "Fx": Fx, "Fy": Fy,
        "u": pot.mean(0).reshape(r_g.shape),
        "sF": np.sqrt(f_p.var(0).sum(-1)).reshape(r_g.shape),
        "ub": u_bnd.mean(0), "ub_std": u_bnd.std(0),
    }
    u_lim = np.abs(np.r_[r["ub"] + K_STD * r["ub_std"], r["ub"] - K_STD * r["ub_std"],
                         u_gt]).max()

    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    out_b = args.prefix.with_name(args.prefix.name + "-boundary.pdf")
    out_m = args.prefix.with_name(args.prefix.name + "-montage.pdf")
    plot_boundary(theta, r["ub"], r["ub_std"], u_gt, np.arctan2(X_obs[:, 1], X_obs[:, 0]),
                  out_b, not args.no_tex)
    plot_montage(d, r, u_lim, out_m, not args.no_tex)
    print(f"Saved {out_b}\nSaved {out_m}")


if __name__ == "__main__":
    main()
