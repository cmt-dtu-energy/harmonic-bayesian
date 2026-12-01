from pathlib import Path

import imageio
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import prettytable
import scienceplots  # noqa
from jaxtyping import Array, Float
from matplotlib import cm, colors
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

# from mpl_toolkits.mplot3d.art3d import Poly3DCollection


class Arrow3D(FancyArrowPatch):  # Adds streamplots projections in 3D
    def __init__(self, xs, ys, zs, *args, **kwargs) -> None:
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None) -> np.ndarray:
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))

        return np.min(zs)


def add_arrow_to_line3D(
    axes,
    line,
    h,
    arrow_locs: tuple[float] = (0.5,),
    arrowstyle: str = "-|>",
    arrowsize: float = 1.0,
) -> None:
    x, y = line.get_xdata(), line.get_ydata()

    arrow_kw = {
        "arrowstyle": arrowstyle,
        "mutation_scale": 10 * arrowsize,
        "linewidth": line.get_linewidth(),
        "color": line.get_color(),
    }

    transform = axes.transData

    for loc in arrow_locs:
        s = np.cumsum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2))
        n = np.searchsorted(s, s[-1] * loc)
        arrow_tail = (x[n], y[n], h)
        arrow_head = (np.mean(x[n : n + 2]), np.mean(y[n : n + 2]), h)
        pos = list(zip(arrow_tail, arrow_head, strict=False))
        p = Arrow3D(*pos, transform=transform, **arrow_kw)
        if arrow_head[0] ** 2 + arrow_head[1] ** 2 < 1:
            axes.add_artist(p)


def plt_field_potential_circle(B, phi, dphi, cfg, res, b_idx, show=False) -> None:
    x, y = np.meshgrid(
        np.linspace(cfg.lim[0], cfg.lim[1], res),
        np.linspace(cfg.lim[0], cfg.lim[1], res),
    )
    phi = np.array(phi)[b_idx].reshape((res, res))
    Bx = np.array(B)[b_idx, :, 0].reshape((res, res))
    By = np.array(B)[b_idx, :, 1].reshape((res, res))
    theta = jnp.linspace(-jnp.pi, jnp.pi, cfg.circ_res)
    dx, dy = jnp.cos(theta), jnp.sin(theta)
    h = float(dphi.max() - dphi.min())

    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111, projection="3d")

        # Prevent surface cells outside the radius from being plotted
        phi[np.sqrt(x**2 + y**2) >= 1.0] = np.nan
        ax.plot_surface(x, y, phi, cmap="viridis", edgecolor="none")
        ax.axis("off")  # Hide the background 3D axis lines

        # Plot the reference circle at r = 1
        ax.plot(dx, dy, np.zeros_like(dx), "k-", linewidth=0.2)
        ax.plot(dx, dy, np.zeros_like(dx) - 2 * h, "k-", linewidth=0.2)

        # Plot the Dirichlet boundary condition
        ax.plot(dx, dy, dphi, "r-", linewidth=1)

        fig2, _ = plt.subplots()  # Temporary subplot for streamplot calculation
        stream = plt.streamplot(x, y, Bx, By, density=1.5)

        # Extract streamline paths and plot them in 3D
        for path in stream.lines.get_paths():
            v = path.vertices
            vx, vy = v[:, 0], v[:, 1]
            hp = np.zeros_like(vx) - 2 * h
            hp[vx**2 + vy**2 >= 1.0] = np.nan  # type: ignore
            line = ax.plot3D(vx, vy, hp, "k-", linewidth=0.25)
            add_arrow_to_line3D(ax, line[0], -2 * h, arrow_locs=(0.5,), arrowsize=0.5)

        # Plot dashed guidelines from boundary circle down to xy-plane
        t = np.pi / 2 - np.pi / 3
        xd, yd = np.cos(t), np.sin(t)
        ax.plot([xd, xd], [yd, yd], [-2 * h, 0.0], "k:", linewidth=0.25)
        ax.plot([-xd, -xd], [-yd, -yd], [-2 * h, 0.0], "k:", linewidth=0.25)

        plt.close(fig2)  # Close the temporary figure

        ax.view_init(elev=20.0)

        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "f_msp_circ.jpg"
            )
        plt.close()


def print_params(params: dict) -> None:
    # Pretty print results of optimisation:
    results_table = prettytable.PrettyTable()
    results_table.field_names = [
        "Parameter",
        "Length scales",
        "Variance",
        "Likelihood variance",
    ]
    results_table.add_row(
        [
            "Found",
            jnp.exp(params["log_lengthscale"]),
            float(jnp.exp(params["log_variance"])),
            float(jnp.exp(params["log_likelihood_variance"])),
        ]
    )
    results_table.float_format = "5.3"
    print(results_table)


def print_physics(dB_preds, dB_gt) -> None:
    div = jnp.abs(jnp.sum(dB_preds[:, 0], axis=1))
    curl = jnp.abs(jnp.sum(dB_preds[:, 1], axis=1))

    div_gt = jnp.abs(jnp.sum(dB_gt[0]))
    curl_gt = jnp.abs(jnp.sum(dB_gt[1]))

    phys_table = prettytable.PrettyTable()
    phys_table.field_names = [
        "Min Div",
        "Max Div",
        "Min Curl",
        "Max Curl",
        "Ground-truth Div",
        "Ground-truth Curl",
    ]

    phys_table.add_row(
        [
            float(jnp.min(div)),
            float(jnp.max(div)),
            float(jnp.min(curl)),
            float(jnp.max(curl)),
            float(div_gt),
            float(curl_gt),
        ]
    )
    phys_table.float_format = "5.3"
    print(phys_table)


def plt_field_potential_circle_stats(
    B_area, phi_area, dphi, pts_obs, cfg, res, magnify_std=1, show=False
) -> None:
    h_std = 2.5
    h_stream = -5

    x, y = np.meshgrid(
        np.linspace(cfg.lim[0], cfg.lim[1], res),
        np.linspace(cfg.lim[0], cfg.lim[1], res),
    )
    theta = jnp.linspace(-jnp.pi, jnp.pi, cfg.circ_res)
    dx, dy = jnp.cos(theta), jnp.sin(theta)
    dx_obs, dy_obs = pts_obs.T
    h = float(dphi.max() - dphi.min())

    mdphi = np.mean(dphi, axis=0)
    # stddphi = np.std(dphi, axis=0)

    mphi = np.mean(phi_area.reshape(-1, res, res), axis=0)
    stdphi = np.std(phi_area.reshape(-1, res, res), axis=0)

    B_mean = np.mean(B_area, axis=0)
    B_std = np.std(B_area, axis=0)
    mBx, mBy = B_mean.reshape(res, res, 2).transpose(2, 0, 1)
    sBx, sBy = B_std.reshape(res, res, 2).transpose(2, 0, 1)

    # Prevent surface cells outside the radius from being plotted
    mBx[np.sqrt(x**2 + y**2) >= 1.0] = np.nan
    mBy[np.sqrt(x**2 + y**2) >= 1.0] = np.nan
    mphi[np.sqrt(x**2 + y**2) >= 1.0] = np.nan
    stdphi[np.sqrt(x**2 + y**2) >= 1.0] = np.nan

    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection="3d")

        # Plot the Dirichlet boundary condition
        ax.plot(dx, dy, mdphi, "r-", linewidth=0.25)

        # above = [
        #     (dx[i].item(), dy[i].item(), mdphi[i] + 3 * stddphi[i])
        #     for i in range(len(dx))
        # ]
        # below = [
        #     (dx[i].item(), dy[i].item(), mdphi[i] - 3 * stddphi[i])
        #     for i in range(len(dx))
        # ]
        # verts = above + list(reversed(below))

        # ax.add_collection3d(
        #     Poly3DCollection(
        #         [verts], linewidth=0.1, edgecolor="none", color="red", alpha=0.15
        #     )
        # )

        ax.plot_surface(x, y, mphi, cmap="viridis", edgecolor="none", alpha=0.85)
        ax.axis("off")  # Hide the background 3D axis lines

        ax.plot_surface(
            x, y, stdphi + h_std * h, cmap="berlin", edgecolor="none", alpha=0.85
        )

        # Plot the observed points
        plt.plot(dx_obs, dy_obs, h_stream * h, "ro", markersize=1)

        # Plot the reference circles at r = 1
        # ax.plot(dx, dy, np.zeros_like(dx), "k-", linewidth=0.2)
        # ax.plot(dx, dy, np.zeros_like(dx) + h_std * h, "k-", linewidth=0.2)
        ax.plot(dx, dy, np.zeros_like(dx) + h_stream * h, "k-", linewidth=0.2)

        fig2, _ = plt.subplots()  # Temporary subplot for streamplot calculation
        uncertainty = np.sqrt(sBx**2 + sBy**2) / (0.1 + np.sqrt(mBx**2 + mBy**2))
        stream = plt.streamplot(x, y, mBx, mBy, density=1.5)

        # Uncertainties as a surface plot
        ax.plot_surface(
            x,
            y,
            np.sqrt(uncertainty) * magnify_std + h_stream * h,
            cmap="binary",
            edgecolor="none",
            alpha=0.85,
        )

        # Extract streamline paths and plot them in 3D
        for path in stream.lines.get_paths():
            v = path.vertices
            vx, vy = v[:, 0], v[:, 1]
            hp = np.zeros_like(vx) + h_stream * h
            hp[vx**2 + vy**2 >= 1.0] = np.nan  # type: ignore
            line = ax.plot3D(vx, vy, hp, "k-", linewidth=0.25)
            add_arrow_to_line3D(
                ax, line[0], h_stream * h, arrow_locs=(0.5,), arrowsize=0.5
            )

        # Plot dashed guidelines from boundary circle down to xy-plane
        t = np.pi / 2 - np.pi / 3
        xd, yd = np.cos(t), np.sin(t)
        ax.plot([xd, xd], [yd, yd], [h_stream * h, 0.0], "k:", linewidth=0.25)
        ax.plot([-xd, -xd], [-yd, -yd], [h_stream * h, 0.0], "k:", linewidth=0.25)
        ax.plot([xd, xd], [yd, yd], [h_std * h, 0.0], "k:", linewidth=0.25)
        ax.plot([-xd, -xd], [-yd, -yd], [h_std * h, 0.0], "k:", linewidth=0.25)

        plt.close(fig2)  # Close the temporary figure

        ax.view_init(elev=20.0, azim=0)

        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "f_msp_circ_stats.jpg"
            )
        plt.close()


def plt_field_stats(B_area, cfg, res, magnify_std=5, show=False) -> None:
    x, y = np.meshgrid(
        np.linspace(cfg.lim[0], cfg.lim[1], res),
        np.linspace(cfg.lim[0], cfg.lim[1], res),
    )

    field_mean = np.mean(B_area, axis=0)
    field_std = np.std(B_area, axis=0)

    mBx, mBy = field_mean.reshape(res, res, 2).transpose(2, 0, 1)
    sBx, sBy = field_std.reshape(res, res, 2).transpose(2, 0, 1)

    mBx[np.sqrt(x**2 + y**2) >= 1.0] = np.nan
    mBy[np.sqrt(x**2 + y**2) >= 1.0] = np.nan

    uncertainty = np.sqrt(sBx**2 + sBy**2) / (0.1 + np.sqrt(mBx**2 + mBy**2))

    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(5, 5))
        fig.add_subplot(111)
        plt.streamplot(
            x, y, mBx, mBy, density=1, linewidth=np.sqrt(uncertainty) * magnify_std
        )

        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "f_msp_circ_stats.jpg"
            )
        plt.close()


def plt_magfield(
    field, vmax=1, labels=("Bx-field", "By-field", "Bz-field"), show=False
) -> None:
    plt.clf()
    nrows = 3 if len(field.shape) == 4 else 1
    fig, axes = plt.subplots(
        nrows=nrows, ncols=3, sharex=True, sharey=True, figsize=(15, 10)
    )
    norm = colors.Normalize(vmin=-vmax, vmax=vmax)

    im = None
    if len(field.shape) == 3:
        for i, comp in enumerate(field):
            ax = axes.flat[i]
            im = ax.imshow(comp, cmap="bwr", norm=norm, origin="lower")
            ax.set_title(labels[i])

        for j in range(3 - field.shape[0]):
            k = field.shape[0] + j
            ax = axes.flat[k]
            comp = jnp.zeros(shape=(field.shape[1], field.shape[2]))
            im = ax.imshow(comp, cmap="bwr", norm=norm, origin="lower")
            ax.set_title(labels[k])

    elif len(field.shape) == 4:
        for i, z in enumerate([0, 1, 2]):
            for j, comp in enumerate(field[:, :, :, z]):
                ax = axes.flat[i * 3 + j]
                im = ax.imshow(comp, cmap="bwr", norm=norm, origin="lower")
                ax.set_title(labels[j] + f"@{z + 1}")

    else:
        raise NotImplementedError

    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.825, 0.345, 0.015, 0.3])
    fig.colorbar(im, cax=cbar_ax)
    if show:
        plt.show()
    else:
        plt.savefig(
            Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs" / "f_new.jpg",
            bbox_inches="tight",
        )
    plt.close()


def plt_sample_bnd(coords, bnd, path, lim=(0, 1), fname="eval_bnd") -> None:
    """Visualize the sampled boundary conditions for a square domain.

    Args:
        bnd (array): 2D array (C x H x W) containing the boundary field vectors.
    """
    plt.quiver(
        coords[:, 0],
        coords[:, 1],
        bnd[:, 0],
        bnd[:, 1],
        pivot="tail",
        headwidth=4,
        headlength=6,
        color="r",
        angles="xy",
        scale_units="xy",
        scale=0.75,
    )

    plt.xlim(lim[0] - 0.19, lim[1] + 0.19)
    plt.ylim(lim[0] - 0.19, lim[1] + 0.19)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.savefig(path / f"{fname}.jpg", bbox_inches="tight")
    plt.close()


def plt_sample_field(
    coords,
    field,
    path=None,
    bc_coords=None,
    dim=2,
    vmax=0.25,
    cmap="bwr",
    fname="pred_f",
    labels=("Bx-field", "By-field", "Bz-field"),
) -> None:
    """Visualize the sampled boundary conditions for a square domain.

    Args:
        bnd (array): 2D array (C x H x W) containing the boundary field vectors.
    """
    plt.clf()
    fig, axes = plt.subplots(
        nrows=1, ncols=dim, sharex=True, sharey=True, figsize=(15, 10)
    )
    if vmax is None:
        norm = colors.Normalize(vmin=jnp.min(field), vmax=jnp.max(field))
    elif isinstance(vmax, list):
        norm = colors.Normalize(vmin=vmax[0], vmax=vmax[1])
    else:
        norm = colors.Normalize(vmin=-vmax, vmax=vmax)

    for i in range(dim):
        ax = axes if dim == 1 else axes.flat[i]
        ax.scatter(coords[:, 0], coords[:, 1], c=field[:, i], norm=norm, cmap=cmap)
        if bc_coords is not None:
            for j in range(bc_coords.shape[0]):
                ax.plot(bc_coords[j, 0], bc_coords[j, 1], "rx")
        ax.set_title(labels[i])
        ax.set_aspect("equal", adjustable="box")

    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.825, 0.345, 0.015, 0.3])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    if path is None:
        plt.show()
    else:
        plt.savefig(path / f"{fname}.jpg", bbox_inches="tight")
    plt.close()


def plt_adf(adf, bc_coords=None, x_range=(-0.1, 1.1), grad=0, fname="adf") -> None:
    X = jnp.meshgrid(
        jnp.linspace(x_range[0], x_range[1], 128),
        jnp.linspace(x_range[0], x_range[1], 128),
    )
    X = jnp.stack(X, axis=-1)
    Z = jnp.apply_along_axis(adf, -1, X)
    if len(Z.shape) > 3:
        Z = Z[:, :, grad, grad]
    if len(Z.shape) == 3:
        Z = Z[:, :, grad]

    plt.clf()
    plt.scatter(X[:, :, 0], X[:, :, 1], c=jnp.array(Z))
    if bc_coords is not None:
        for i in range(bc_coords.shape[0]):
            plt.plot(bc_coords[i, 0], bc_coords[i, 1], "rx")

    plt.colorbar()
    plt.savefig(
        Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs" / f"{fname}.jpg",
        bbox_inches="tight",
    )


def plt_h(
    h,
    bc_coords=None,
    vmax=None,
    dim=2,
    fname="h_bc",
    labels=("Grad_x", "Grad_y", "Grad_z"),
) -> None:
    plt.clf()
    fig, axes = plt.subplots(
        nrows=1, ncols=dim, sharex=True, sharey=True, figsize=(15, 10)
    )
    norm = None if vmax is None else colors.Normalize(vmin=-vmax, vmax=vmax)
    X = None
    Z = None
    if bc_coords is None:
        X = jnp.meshgrid(jnp.linspace(-0.1, 1.1, 128), jnp.linspace(-0.1, 1.1, 128))
        X = jnp.stack(X, axis=-1)
        Z = jnp.apply_along_axis(h, -1, X)

    cmap = None
    ax = None
    for i in range(dim):
        ax = axes.flat[i]
        if bc_coords is None:
            cmap = "viridis"
            if len(Z.shape) > 3:
                Z = Z[:, :, i, i]
            elif len(Z.shape) > 2:
                Z = Z[:, :, i]
            ax.scatter(X[:, :, 0], X[:, :, 1], c=Z, cmap=cmap)
        else:
            cmap = "bwr"
            for j in range(bc_coords.shape[0]):
                res = h(bc_coords[j, :2])
                if len(res.shape) > 1:
                    ax.scatter(
                        bc_coords[j, 0],
                        bc_coords[j, 1],
                        c=res[i, i],
                        norm=norm,
                        cmap=cmap,
                    )
                else:
                    ax.scatter(
                        bc_coords[j, 0],
                        bc_coords[j, 1],
                        c=res[i],
                        norm=norm,
                        cmap=cmap,
                    )
        ax.set_title(labels[i])
        ax.set_aspect("equal", adjustable="box")

    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.825, 0.345, 0.015, 0.3])
    if norm is None:
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    else:
        ax.colorbar()
    plt.savefig(
        Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs" / f"{fname}.jpg",
        bbox_inches="tight",
    )


def plt_metrics(
    df,
    metrics=("mse", "mse_obs", "div", "curl"),
    setups=("msp", "field-bc", "msp-circ"),
    percentages=(5, 10, 25, 50, 100),
    show=False,
) -> None:
    oracle_dict = {
        "mse": [0, 0, 0, 0, 0],
        "mse_obs": [0, 0, 0, 0, 0],
        "div": [4.15e-07, 4.15e-07, 4.15e-07, 4.15e-07, 4.15e-07],
        "curl": [3.77e-07, 3.77e-07, 3.77e-07, 3.77e-07, 3.77e-07],
    }
    c_dict = {
        "msp": "blueviolet",
        "field-bc": "saddlebrown",
        "field-bc-fourier": "darkblue",
        "msp-bc": "darkgreen",
        "msp-bc-num": "turquoise",
        "msp-sca": "darkorange",
        "msp-fourier": "darkred",
        "msp-circ": "darkgreen",
    }

    for metric in metrics:
        for setup in setups:
            val = [
                abs(
                    df.loc[
                        (df["setup"] == setup) & (df["percentage"] == p),
                        metric,
                    ].iloc[0]
                )
                for p in percentages
            ]
            line_style = "--" if "field" in setup else "-"
            plt.plot(
                percentages, val, line_style, label=f"{setup}", color=c_dict[setup]
            )

        plt.plot(percentages, oracle_dict[metric], ":", label="oracle", color="red")
        plt.xlabel("Percentage of observed boundary [%]")
        plt.ylabel(f"{metric} [T]")
        plt.gca().set_yscale("log")
        plt.legend()
        plt.title(metric)

        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / f"{metric}.jpg"
            )
        plt.close()


def plt_bnd(
    theta, sample, c="g", label=r"$\partial\phi(\theta)$", title=None, show=False
) -> None:
    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(6, 2))

        # Right subplot: 2D line plot
        ax1 = fig.add_subplot(111)
        ax1.plot(theta, sample, f"{c}-")
        ax1.set_xlabel(r"$\theta$")
        ax1.set_ylabel(label)

        ax2 = ax1.twinx()
        ax2.set_ylabel(label)
        ax2.set_ylim(ax1.get_ylim())

        plt.tight_layout()
        if title is not None:
            plt.title(title)
        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "bnd.jpg"
            )
        plt.close()


def plt_bnd_scatter(
    theta, sample, c="g", label=r"$\partial\phi(\theta)$", show=False
) -> None:
    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(6, 2))

        # Right subplot: 2D line plot
        ax1 = fig.add_subplot(111)
        ax1.scatter(theta, sample, f"{c}-")
        ax1.set_xlabel(r"$\theta$")
        ax1.set_ylabel(label)

        ax2 = ax1.twinx()
        ax2.set_ylabel(label)
        ax2.set_ylim(ax1.get_ylim())

        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "bnd_scatter.jpg"
            )
        plt.close()


def plt_bnd_obs(
    theta_obs: Float[Array, "N D"],
    dphi_obs: Float[Array, "N D"],
    theta: Float[Array, "M D"],
    dphi: Float[Array, "M D"],
    sample: Float[Array, "M D"] | None = None,
    dphi_ensemble: Float[Array, "K M D"] | None = None,
    c: str = "g",
    label: str = r"$\partial\phi(\theta)$",
    fig: Figure | None = None,
    y_max: float | None = None,
    title: str | None = None,
    show: bool = False,
    ffolder: Path | None = None,
    fname: str = "bnd_obs",
) -> None:
    if ffolder is None:
        ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs"
    with plt.style.context(["science", "ieee"]):
        if fig is None:
            fig = plt.figure(figsize=(6, 2))
        plt.plot(theta_obs, dphi_obs, "ro", markersize=2)
        plt.plot(theta, dphi, color="black", linewidth=0.5)
        if sample is not None:
            plt.plot(theta, sample, f"{c}-", linewidth=0.5)
        if dphi_ensemble is not None:
            mdphi = np.mean(dphi_ensemble, axis=0)
            stddphi = np.std(dphi_ensemble, axis=0)
            plt.plot(theta.ravel(), mdphi, color="orange", linewidth=0.5)
            plt.fill_between(
                theta.ravel(),
                mdphi - 3 * stddphi,
                mdphi + 3 * stddphi,
                alpha=0.1,
                label=r"95% confidence interval",
            )

        plt.xlabel(r"$\theta$")
        plt.ylabel(label)
        if y_max is None:
            # Use only the fixed reference and observations to make axis limits
            # comparable across methods. Predictions and uncertainty bands must
            # not influence the scale of their own plot.
            y_max = 1.05 * max(
                float(np.nanmax(np.abs(dphi))),
                float(np.nanmax(np.abs(dphi_obs))),
            )
            if y_max == 0:
                y_max = 1.0
        plt.ylim(-y_max, y_max)
        if title is not None:
            plt.title(title)
        if show:
            plt.show()
        else:
            plt.savefig(ffolder / f"{fname}.jpg")
        plt.close()


def plt_obs(
    coord: Float[Array, "M D"],
    phi: Float[Array, "M D"],
    c_obs: Float[Array, "N D"] | None = None,
    dphi_ensemble: Float[Array, "K M D"] | None = None,
    label: str = r"$\partial\phi(\theta)$",
    fig: Figure | None = None,
    y_max: float | None = None,
    title: str | None = None,
    show: bool = False,
    ffolder: Path | None = None,
    fname: str = "obs",
    eps: float = 1e-8,
    cbar_shrink: float = 0.75,
) -> None:
    if ffolder is None:
        ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs"
    with plt.style.context(["science", "ieee"]):
        if fig is None:
            fig = plt.figure(figsize=(4, 4))

        if y_max is None:
            norm = colors.Normalize(vmin=-np.max(phi), vmax=np.max(phi))
        elif isinstance(y_max, list):
            norm = colors.Normalize(vmin=y_max[0], vmax=y_max[1])
        else:
            norm = colors.Normalize(vmin=-y_max, vmax=y_max)

        if dphi_ensemble is None:
            sc = plt.scatter(
                coord[:, 0], coord[:, 1], c=phi, cmap="berlin", norm=norm, s=5
            )
        else:
            mphi = np.mean(dphi_ensemble, axis=0)
            stdphi = np.std(dphi_ensemble, axis=0)
            sc = plt.scatter(
                coord[:, 0],
                coord[:, 1],
                c=mphi,
                cmap="berlin",
                norm=norm,
                s=5,
                alpha=np.clip(np.min(stdphi) * 10 / (stdphi + eps), 0.1, 1),
            )
        if c_obs is not None:
            plt.scatter(
                c_obs[:, 0],
                c_obs[:, 1],
                c="yellow",
                s=3,
                zorder=3,
                alpha=0.5,
                marker=".",
            )
        plt.colorbar(sc, label=label, shrink=cbar_shrink)
        plt.gca().set_aspect("equal")
        plt.axis("off")

        plt.xlabel(r"$x$")
        plt.ylabel(r"$y$")
        if title is not None:
            plt.title(title)
        if show:
            plt.show()
        else:
            plt.savefig(ffolder / f"{fname}.jpg")
        plt.close()


def plt_bnd_scat(
    theta,
    sample,
    ylim=(-0.014, 0.214),
    c="g",
    label=r"$\partial\phi(\theta)$",
    show=False,
) -> None:
    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(6, 2))

        # Right subplot: 2D line plot
        ax1 = fig.add_subplot(111)
        ax1.scatter(theta, sample, c=f"{c}", s=4)
        ax1.set_xlabel(r"$\theta$")
        ax1.set_ylabel(label)
        ax1.set_ylim(*ylim)

        ax2 = ax1.twinx()
        ax2.set_ylabel(label)
        ax2.set_ylim(ax1.get_ylim())

        plt.tight_layout()
        if show:
            plt.show()


def plt_field_obs(
    f_ij,
    lim,
    res,
    dpts_obs=None,
    dB_obs=None,
    dpts=None,
    dB=None,
    vmax=None,
    c="r",
    cmap="viridis",
    title=(r"$F_x$", r"$F_y$"),
    colorbar=False,
    circular=False,
    ffolder: Path | None = None,
    fname="field_obs",
    cbar_shrink: float | None = None,
    cbar_label: str | None = None,
    color_quantile=0.98,
    pad=0.04,
    show=False,
) -> None:
    if ffolder is None:
        ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs"
    with plt.style.context(["science", "ieee"]):
        fig, axes = plt.subplots(1, 2, figsize=(6, 3), sharex=True, sharey=True)
        X, Y = np.meshgrid(
            np.linspace(lim[0], lim[1], res),
            np.linspace(lim[0], lim[1], res),
            indexing="ij",
        )
        f_plot = np.array(f_ij)
        if circular:
            f_plot = f_plot.copy()
            f_plot[X**2 + Y**2 > 1.0] = np.nan

        if vmax is None:
            norm_data = f_plot
            if dB is not None:
                norm_data = np.concatenate([norm_data.reshape(-1), np.ravel(dB)])
            max_abs = np.nanquantile(np.abs(norm_data), color_quantile)
            norm = colors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
        elif isinstance(vmax, list):
            norm = colors.Normalize(*vmax)
        else:
            norm = colors.Normalize(0, vmax)

        for i, ax in enumerate(axes):
            # Interior solution
            ax.contourf(
                X, Y, f_plot[:, :, i], cmap=cmap, levels=20, alpha=0.8, norm=norm
            )

            # Solution on circular boundary
            if dB is not None:
                ax.plot(dpts[:, 0], dpts[:, 1])
                points = np.array([dpts[:, 0], dpts[:, 1]]).T.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                ax.add_collection(
                    LineCollection(
                        segments, cmap=cmap, norm=norm, linewidth=1.5, array=dB[:, i]
                    )
                )

            if title is not None:
                ax.set_title(title[i])

            # Observation points
            if dpts_obs is not None:
                if dB_obs is None:
                    ax.scatter(dpts_obs[:, 0], dpts_obs[:, 1], c=c, s=2)
                else:
                    ax.scatter(
                        dpts_obs[:, 0],
                        dpts_obs[:, 1],
                        c=dB_obs[:, i],
                        cmap=cmap,
                        norm=norm,
                        s=8,
                        edgecolors=c,
                        linewidths=0.35,
                        zorder=3,
                    )

            ax.set_xlim(lim[0] - pad, lim[1] + pad)
            ax.set_ylim(lim[0] - pad, lim[1] + pad)
            ax.set_aspect("equal")
            ax.axis("off")

        if colorbar:
            mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            if cbar_shrink is None and circular:
                fig.canvas.draw()
                circle_bottom = axes[-1].transData.transform((0, -1))
                circle_top = axes[-1].transData.transform((0, 1))
                _, y0 = fig.transFigure.inverted().transform(circle_bottom)
                _, y1 = fig.transFigure.inverted().transform(circle_top)
                cbar_ax = fig.add_axes(
                    [axes[-1].get_position().x1 + 0.02, y0, 0.015, y1 - y0]
                )
                fig.colorbar(mappable, cax=cbar_ax, label=cbar_label)
            else:
                fig.colorbar(
                    mappable,
                    ax=axes,
                    shrink=1.0 if cbar_shrink is None else cbar_shrink,
                    label=cbar_label,
                )

        if show:
            plt.tight_layout()
            plt.show()
        else:
            plt.savefig(ffolder / f"{fname}.pdf", bbox_inches="tight")
        plt.close()


def plt_msp_obs(
    msp_ij,
    lim,
    res,
    dpts_obs=None,
    dpts=None,
    dmsp=None,
    vmax=None,
    c="r",
    cmap="viridis",
    title=r"$\phi$",
    colorbar=False,
    show=False,
) -> None:
    with plt.style.context(["science", "ieee"]):
        fig = plt.figure(figsize=(3, 3))
        if vmax is None:
            if dmsp is not None:
                norm = colors.Normalize(dmsp.min(), dmsp.max())
            else:
                norm = colors.Normalize(msp_ij.min(), msp_ij.max())
        elif isinstance(vmax, list):
            norm = colors.Normalize(*vmax)
        else:
            norm = colors.Normalize(0, vmax)

        X, Y = np.meshgrid(
            np.linspace(lim[0], lim[1], res),
            np.linspace(lim[0], lim[1], res),
            indexing="ij",
        )

        ax = fig.add_subplot(111)
        # Interior solution
        ax.contourf(X, Y, msp_ij, cmap=cmap, levels=20, alpha=0.8, norm=norm)

        # Solution on circular boundary
        if dmsp is not None:
            ax.plot(dpts[:, 0], dpts[:, 1])
            points = np.array([dpts[:, 0], dpts[:, 1]]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            ax.add_collection(
                LineCollection(
                    segments, cmap=cmap, norm=norm, linewidth=1.5, array=dmsp
                )
            )

        ax.set_title(title)

        # Observation points
        if dpts_obs is not None:
            ax.scatter(dpts_obs[:, 0], dpts_obs[:, 1], c=c, s=2)

        if colorbar:
            plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax)

        if show:
            plt.tight_layout()
            plt.show()
        else:
            plt.savefig(
                Path(__file__).parent.resolve()
                / ".."
                / ".."
                / ".."
                / "figs"
                / "msp_obs.jpg"
            )
        plt.close()


def mcmc_multichain_trace_gif(
    samples: Float[Array, "K M D"],
    n_chains: int,
    theta_obs: Float[Array, "N D"],
    dphi_obs: Float[Array, "N D"],
    theta: Float[Array, "M D"],
    dphi: Float[Array, "M D"],
    filename="trace_multichain.gif",
    fps=20,
    min_alpha=0.05,
    max_alpha=0.9,
    figsize=(6, 2),
    label: str = r"$\partial\phi(\theta)$",
    fig: Figure | None = None,
    y_max: float | None = None,
    title: str = "MCMC Trace Accumulation (Multiple Chains)",
    ffolder: Path | None = None,
) -> None:
    """
    Create a GIF of accumulating MCMC trace plots for multiple chains.

    Parameters
    ----------
    samples : array-like, shape (n_chains, n_samples)
        MCMC samples.
    filename : str
        Output GIF filename.
    fps : int
        Frames per second.
    min_alpha, max_alpha : float
        Transparency range (oldest -> newest).
    """

    if ffolder is None:
        ffolder = (
            Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs" / "traces"
        )
    n_samples, n_pts = samples.shape
    samples_chains = samples.reshape(n_chains, n_samples // n_chains, n_pts)

    # distinct categorical colors
    colors = plt.cm.tab10.colors

    tmp_dir = ffolder / "_frames"
    Path(tmp_dir).mkdir(exist_ok=True, parents=True)
    frame_files = []

    for t in range(1, n_samples // n_chains + 1):
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(theta_obs, dphi_obs, "ro", markersize=2)
        ax.plot(theta, dphi, color="black", linewidth=0.5)

        for c in range(n_chains):
            chain = samples_chains[c, :t]
            alphas = np.linspace(min_alpha, max_alpha, t)

            for y, a in zip(chain, alphas, strict=False):
                ax.plot(theta, y, linewidth=0.5, color=colors[c % len(colors)], alpha=a)

        ax.set_xlabel(r"$\theta$")
        ax.set_ylabel(label)
        if y_max is not None:
            ax.set_ylim(-y_max, y_max)
        # ax.set_title(title)

        # Legend (static colors)
        handles = [
            Line2D(
                [],
                [],
                color=colors[c % len(colors)],
                marker="_",
                linestyle="",
                label=f"chain {c + 1}",
            )
            for c in range(n_chains)
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.95),
            ncol=len(handles) if n_chains < 5 else (n_chains + 1) // 2,
            frameon=False,
            handletextpad=0.6,
            columnspacing=0.8,
            fontsize=6,
        )

        frame_path = tmp_dir / f"frame_{t:04d}.png"
        fig.savefig(frame_path, dpi=150)
        plt.close(fig)

        frame_files.append(frame_path)

    # Build GIF
    with imageio.get_writer(ffolder / filename, mode="I", fps=fps) as writer:
        for frame in frame_files:
            writer.append_data(imageio.imread(frame))

    # Cleanup
    for frame in frame_files:
        frame.unlink()
    tmp_dir.rmdir()

    print(f"Saved GIF to {str(ffolder / filename)[-30:]}")


def plt_calibration(
    x_obs: Float[Array, "N_obs D"],
    y_obs: Float[Array, "N_obs"],
    y_obs_pred: Float[Array, "K N_obs"],
    x: Float[Array, "M D"],
    y_pred: Float[Array, "K M"] | None = None,
    y_true: Float[Array, "M"] | None = None,
    n_bins: int = 10,
    suptitle: str | None = None,
    xlabel: str = "Input",
    ylabel: str = "Output",
    show: bool = False,
    ffolder: Path | None = None,
    fname: str = "calibration",
) -> tuple[Float[Array, "n_bins"], Float[Array, "n_bins"]]:
    """
    Create a calibration plot to assess if predicted credible intervals have correct
    coverage.

    Computes empirical coverage at multiple confidence levels by checking what fraction
    of ground truth values fall within the predicted quantile intervals.
    A well-calibrated model should have observed coverage close to expected coverage
    (perfect calibration lies on the diagonal).

    Parameters:
    -----------
    x_obs : array, shape (N_obs, D)
        Input coordinates of observed points.
    y_obs : array, shape (N_obs,)
        Observed output values.
    y_obs_pred : array, shape (K, N_obs)
        Predicted output samples at observation points.
    x : array, shape (M, D)
        Full input grid for plotting the full solution.
    y_pred : array, shape (K, M), optional
        Predicted output samples for full input grid (K samples, M grid points).
        If None, only observed points are visualized.
    y_true : array, shape (M,), optional
        Ground truth output values at full resolution.
        If provided, used for visualization.
    n_bins : int, default 10
        Number of confidence levels to evaluate (evenly spaced from 0.1 to 0.9).
    suptitle : str | None
        Suptitle for the plot.
    xlabel : str
        X-axis label for the input variable (right subplot).
    ylabel : str
        Y-axis label for predictions (right subplot).
    show : bool
        If True, display the plot; otherwise save to file.
    ffolder : Path, optional
        Folder where plots are saved. Defaults to the figs directory.
    fname : str
        Filename (without extension) for saving the plot.

    Returns:
    --------
    observed_coverage : array, shape (n_bins,)
        Fraction of observed values within credible intervals for each confidence level.
    expected_coverage : array, shape (n_bins,)
        Target coverage for each confidence level.
    """
    if ffolder is None:
        ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs"

    # Calculate empirical quantiles
    confidence_levels = jnp.linspace(0.1, 0.9, n_bins)
    observed_coverage = []
    expected_coverage = []

    for conf in confidence_levels:
        expected_coverage.append(conf)

        # Calculate empirical lower and upper quantiles
        alpha = (1 - conf) / 2
        lower_quantile = jnp.quantile(y_obs_pred, alpha, axis=0)
        upper_quantile = jnp.quantile(y_obs_pred, 1 - alpha, axis=0)

        # Check if OBSERVED values fall within the interval
        within_bounds = (y_obs >= lower_quantile) & (y_obs <= upper_quantile)
        observed_coverage.append(float(jnp.mean(within_bounds)))

    observed_coverage = jnp.array(observed_coverage)
    expected_coverage = jnp.array(expected_coverage)

    # Create calibration plot
    with plt.style.context(["science", "ieee"]):
        plt.rcParams.update({"font.size": 14})
        _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Calibration curve
        ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
        ax1.plot(expected_coverage, observed_coverage, "o-", label="Observed")
        ax1.set_xlabel("Expected Coverage")
        ax1.set_ylabel("Observed Coverage")
        ax1.set_title("Calibration Curve")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])

        # Samples spread visualization
        if y_pred is not None:
            mean_preds = jnp.mean(y_pred, axis=0)
            std_preds = jnp.std(y_pred, axis=0)

            if y_true is not None:
                ax2.plot(x, y_true, alpha=0.5, label="Ground truth", color="black")
            ax2.plot(x, mean_preds, "--", alpha=0.7, label="mean", color="orange")
            ax2.fill_between(
                x.ravel(),
                mean_preds - 2 * std_preds,
                mean_preds + 2 * std_preds,
                alpha=0.2,
                label="±2 std (95%% approx)",
            )

        ax2.plot(x_obs, y_obs, "ro", markersize=2, label="Observations")
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel(ylabel)
        ax2.set_title("Predictions")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        if suptitle is not None:
            plt.suptitle(suptitle)

        plt.tight_layout()

        if show:
            plt.show()
        else:
            plt.savefig(ffolder / f"{fname}.jpg", bbox_inches="tight")
        plt.close()

    return observed_coverage, expected_coverage


def plt_pit(
    y_true: Float[Array, "M"],
    y_pred: Float[Array, "K M"],
    n_bins: int = 20,
    suptitle: str | None = None,
    show: bool = False,
    ffolder: Path | None = None,
    fname: str = "pit_histogram",
) -> Float[Array, "n_bins"]:
    """
    Create a Probability Integral Transform (PIT) histogram to assess calibration.

    The PIT values should be uniformly distributed if the predictive distribution
    is well-calibrated.

    Parameters:
    -----------
    y_true : array, shape (M,)
        Ground truth values.
    y_pred : array, shape (K, M)
        Predicted output samples (K samples, M evaluation points).
    n_bins : int, default 20
        Number of histogram bins.
    suptitle : str | None
        Suptitle for the plot.
    show : bool
        If True, display the plot; otherwise save to file.
    ffolder : Path, optional
        Folder where plots are saved. Defaults to the figs directory.
    fname : str
        Filename (without extension) for saving the plot.

    Returns:
    --------
    pit_values : array, shape (M,)
        PIT values for each prediction.
    """
    if ffolder is None:
        ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs"

    # Calculate empirical CDFs for each prediction
    pit_values = []
    for i in range(len(y_true)):
        # Count how many samples are less than the true value
        cdf_value = jnp.mean(y_pred[:, i] <= y_true[i])
        pit_values.append(float(cdf_value))

    pit_values = jnp.array(pit_values)

    # Create PIT histogram
    with plt.style.context(["science", "ieee"]):
        _, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # PIT histogram
        ax1.hist(
            pit_values,
            bins=n_bins,
            alpha=0.7,
            density=True,
            edgecolor="black",
            linewidth=0.5,
        )

        # Add uniform reference line
        uniform_height = 1.0  # For uniform distribution on [0,1]
        ax1.axhline(
            y=uniform_height,
            color="red",
            linestyle="--",
            label="Uniform (well-calibrated)",
            linewidth=2,
        )

        ax1.set_xlabel("PIT Values")
        ax1.set_ylabel("Density")
        ax1.set_title("PIT Histogram")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])

        # Q-Q plot against uniform distribution
        uniform_quantiles = jnp.linspace(0, 1, len(pit_values))
        sorted_pit = jnp.sort(pit_values)

        ax2.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
        ax2.scatter(uniform_quantiles, sorted_pit, alpha=0.6, s=20)
        ax2.set_xlabel("Uniform Quantiles")
        ax2.set_ylabel("PIT Quantiles")
        ax2.set_title("Q-Q Plot vs Uniform")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1])

        if suptitle is not None:
            plt.suptitle(suptitle)

        plt.tight_layout()

        if show:
            plt.show()
        else:
            plt.savefig(ffolder / f"{fname}.jpg", bbox_inches="tight")
        plt.close()

    return pit_values
