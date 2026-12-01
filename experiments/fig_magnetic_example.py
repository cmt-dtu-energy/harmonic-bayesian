import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from exp_eval import MODES, predict_setup
from exp_vis import (
    FIG_FOLDER,
    GP_METHODS,
    METHOD_STYLE,
    PRINT_FONTS,
    TEXT_WIDTH,
    to_long,
)
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation

from hb.utils.data_utils import get_polar_angle_2D

SETUP = {"noise": 0.01, "size_seg": 20, "field_idx": 10}


def get_row(df: pd.DataFrame, data_type: str, percentage: float) -> pd.Series:
    mask = (df["mode"] == "pinn") & (df["data"] == data_type)
    for k, v in {**SETUP, "percentage": percentage}.items():
        mask &= df[k] == v
    return df[mask].iloc[0]


def flatten(outputs: dict) -> dict[str, np.ndarray]:
    """method -> field samples, with GP + Fourier as separate methods."""
    return {
        mode + suffix: np.asarray(y_pred)
        for mode, (_, preds) in outputs.items()
        for suffix, (y_pred, _) in preds.items()
    }


def plot_boundary(summary: dict, fname: str, component: int = 0) -> None:
    theta = np.asarray(get_polar_angle_2D(summary["X"]))
    order = np.argsort(theta)
    theta_obs = np.asarray(get_polar_angle_2D(summary["X_obs"]))

    methods = [m for m in METHOD_STYLE if m in summary["mean"]]
    fig, axes = plt.subplots(
        int(np.ceil(len(methods) / 2)), 2, figsize=(8, 1.6 * len(methods) / 2 + 1),
        sharex=True, sharey=True,
    )
    for ax, method in zip(axes.flat, methods, strict=False):
        label, color, *_ = METHOD_STYLE[method]
        mean = summary["mean"][method][order, component]
        std = summary["std"][method][order, component]
        ax.fill_between(theta[order], mean - 3 * std, mean + 3 * std, color="0.8",
                        lw=0)
        ax.plot(theta[order], summary["Y"][order, component], c="k", lw=1)
        ax.plot(theta[order], mean, c=color, lw=1.5, ls="--")
        ax.scatter(theta_obs, summary["Y_obs"][:, component], s=6,
                   facecolors="none", edgecolors="#e34948", lw=0.6, zorder=3)
        ax.set_title(label, fontsize=8)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\theta$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$H_x(\theta)$")
    fig.tight_layout()
    fig.savefig(FIG_FOLDER / f"{fname}.pdf", bbox_inches="tight")
    plt.close(fig)


def best_gp_from_eval(df_eval: pd.DataFrame, percentage: float, modes: list[str]):
    """GP method (incl. + Fourier) with the lowest held-out error on the db_2d setup."""
    mask = (df_eval["data"] == "db_2d") & (df_eval["percentage"] == percentage)
    for k, v in SETUP.items():
        mask &= df_eval[k] == v
    df_long = to_long(df_eval[mask & df_eval["mode"].isin(modes)])
    if df_long.empty:
        return None
    df_long = df_long[df_long["method"].isin(GP_METHODS)]
    return df_long.loc[df_long["rel_l2"].idxmin(), "method"]


def summarise(data, samples: dict[str, np.ndarray]) -> dict:
    """Everything the interior figure needs, small enough to cache (< 1 MB)."""
    _, training_set, gt_set, _, idx_obs, *_ = data
    return {
        "X": np.asarray(gt_set.X),
        "Y": np.asarray(gt_set.Y),
        "X_obs": np.asarray(training_set.X),
        "Y_obs": np.asarray(training_set.Y),
        "idx_obs": np.asarray(idx_obs),
        "mean": {m: s.mean(axis=0) for m, s in samples.items()},
        "std": {m: s.std(axis=0) for m, s in samples.items()},
    }


def interior_errors(summary: dict, best_gp: str | None):
    """Error maps and held-out relative L2 errors of HMC, the PINN and the best GP."""
    X, Y = summary["X"], summary["Y"]
    idx_eval = np.setdiff1d(np.arange(len(Y)), summary["idx_obs"])

    errors = {m: np.linalg.norm(mu - Y, axis=-1) for m, mu in summary["mean"].items()}
    rel_l2 = {
        m: np.linalg.norm(e[idx_eval]) / np.linalg.norm(Y[idx_eval])
        for m, e in errors.items()
    }
    if best_gp is None:
        best_gp = min((m for m in rel_l2 if m not in ["hmc", "pinn"]), key=rel_l2.get)
    shown = ["hmc", "pinn", best_gp]
    return X, Y, summary["X_obs"], {m: (errors[m], rel_l2[m]) for m in shown}


@plt.rc_context(PRINT_FONTS)
def plot_interior(rows: list[tuple[float, tuple]], fname: str) -> None:
    """MagTense |F| and error maps, one row per fraction of observed segments p.

    Args:
        rows: (p, output of ``interior_errors``) per row
        fname: File name without extension
    """
    # Shared error scale across rows, so sparse and dense examples are comparable
    vmax = np.quantile(
        np.concatenate([e for _, (*_, err) in rows for e, _ in err.values()]), 0.99
    )
    # |F| on a common scale too: one colour bar per quantity, below the panels
    fmax = max(np.linalg.norm(Y, axis=-1).max() for _, (_, Y, *_) in rows)
    fig, axes = plt.subplots(
        len(rows), 4, figsize=(TEXT_WIDTH, 1.85 * len(rows) + 0.6), squeeze=False,
        layout="constrained",
    )
    for r, (p, (X, Y, X_obs, err)) in enumerate(rows):
        # Delaunay triangulation of the scattered evaluation points (convex disk)
        tri = Triangulation(X[:, 0], X[:, 1])
        im_f = axes[r, 0].tricontourf(tri, np.linalg.norm(Y, axis=-1),
                                      levels=np.linspace(0, fmax, 31), cmap="Blues")
        axes[r, 0].set_title("MagTense")
        axes[r, 0].set_ylabel(f"$p$ = {p:g}")
        for ax, (method, (e, rel)) in zip(axes[r, 1:], err.items(), strict=True):
            # Errors above vmax get the top colour (extend) instead of a blank patch
            im_e = ax.tricontourf(tri, e, levels=np.linspace(0, vmax, 31),
                                  cmap="Oranges", extend="max")
            # Long names on two lines ("Divergence-free" / "GP + Fourier")
            label = METHOD_STYLE[method][0].replace("-free GP +", "-free\nGP +")
            ax.set_title(rf"{label}" + "\n" + rf"$\epsilon_{{L2}}$ = {100 * rel:.1f}%")
        for ax in axes[r]:
            ax.scatter(*X_obs.T, s=2, c="k", marker="x", lw=0.35)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im_f, ax=axes[:, 0], location="bottom", shrink=0.9, aspect=12,
                 ticks=MaxNLocator(3), label="$|F|$")
    fig.colorbar(im_e, ax=axes[:, 1:], location="bottom", shrink=0.75, aspect=32,
                 ticks=MaxNLocator(5), label=r"$|\bar F - F|$")
    fig.savefig(FIG_FOLDER / f"{fname}.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--percentage", nargs="+", type=float, default=[0.05, 0.2])
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument(
        "--boundary", action="store_true", help="Also plot the boundary examples"
    )
    parser.add_argument(
        "--replot", action="store_true", help="Redraw from the cache without refitting"
    )
    args = parser.parse_args()

    output_folder = Path(__file__).parent.resolve() / ".." / "output"
    cache_path = output_folder / "fig_magnetic_example.pkl"
    if args.replot:
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        rows = [
            (p, interior_errors(cache[p]["summary"], cache[p]["best_gp"]))
            for p in args.percentage
        ]
        plot_interior(rows, "magnetic_example_interior")
        if args.boundary:
            for p in args.percentage:
                plot_boundary(cache[p]["boundary"], f"magnetic_example_boundary_p{p:g}")
        raise SystemExit
    df_old = pd.read_pickle(output_folder / "results.pkl")
    eval_path = output_folder / "results_eval.pkl"
    df_eval = pd.read_pickle(eval_path) if eval_path.exists() else pd.DataFrame()
    FIG_FOLDER.mkdir(parents=True, exist_ok=True)

    # Merge into an existing cache, so e.g. a run without --boundary keeps the
    # cached boundary results
    cache = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
    rows = []
    for p in args.percentage:
        cache.setdefault(p, {})
        if args.boundary:
            row = get_row(df_old, "db", p)
            data, outputs = predict_setup(row, args.modes, n_gp=100)
            cache[p]["boundary"] = summarise(data, flatten(outputs))
            plot_boundary(cache[p]["boundary"], f"magnetic_example_boundary_p{p:g}")

        # The interior figure shows HMC, the PINN and the best GP only, so only the
        # best GP (from the held-out evaluation, if available) is refitted
        best_gp = best_gp_from_eval(df_eval, p, args.modes) if len(df_eval) else None
        modes = args.modes
        if best_gp is not None:
            modes = [m for m in args.modes if m in ["hmc", "pinn"]]
            modes.append(best_gp.removesuffix("_fourier"))
        print(f"Interior p={p}: best GP {best_gp}, modes {modes}")
        row = get_row(df_old, "db_2d", p)
        data, outputs = predict_setup(row, modes, n_gp=100)
        summary = summarise(data, flatten(outputs))
        cache[p].update(summary=summary, best_gp=best_gp, modes=modes)
        rows.append((p, interior_errors(summary, best_gp)))

    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)
    plot_interior(rows, "magnetic_example_interior")
