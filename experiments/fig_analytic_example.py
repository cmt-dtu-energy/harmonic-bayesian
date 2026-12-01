"""Boundary reconstructions on the analytic solution (Fig. 4).

One panel per method with the x-component of the field along the boundary, in the
style of ``plt_bnd_obs``: noisy observations (red), noise-free ground truth (black),
posterior mean (orange, dashed) and mean +- 3 std (grey). The setup is the example
of Section 4.3 (p = 0.1, sigma = 0.01, segments of 20 points), with 100 GP samples.

The posterior mean and std of every method are cached in
``output/fig_analytic_example.pkl``, so ``--replot`` redraws the panels without
refitting.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scienceplots  # noqa: F401, registers the "science" style
from exp_eval import MODES, predict_setup
from exp_vis import FIG_FOLDER, METHOD_STYLE, PRINT_FONTS, STIX, TEXT_WIDTH
from fig_magnetic_example import flatten, summarise
from matplotlib import pyplot as plt

from hb.utils.data_utils import get_polar_angle_2D

SETUP = {"percentage": 0.1, "noise": 0.01, "size_seg": 20}
LABELS = [r"$F_x(\theta)$", r"$F_y(\theta)$"]


def plot_panels(summary: dict, component: int = 0) -> None:
    """One file per method, with a y-range shared by all panels."""
    theta = np.asarray(get_polar_angle_2D(summary["X"]))
    order = np.argsort(theta)
    theta_obs = np.asarray(get_polar_angle_2D(summary["X_obs"]))
    methods = [m for m in METHOD_STYLE if m in summary["mean"]]

    y_max = 1.05 * max(
        np.abs(summary["mean"][m][:, component]).max()
        + 3 * summary["std"][m][:, component].max()
        for m in methods
    )
    folder = FIG_FOLDER / "analytic_example"
    folder.mkdir(parents=True, exist_ok=True)
    for method in methods:
        mean = summary["mean"][method][order, component]
        std = summary["std"][method][order, component]
        # STIX after the style, which would otherwise switch to Times with usetex
        with plt.style.context(["science", "ieee", STIX, PRINT_FONTS]):
            # Printed at 0.49 text widths
            fig, ax = plt.subplots(figsize=(0.49 * TEXT_WIDTH, 1.12))
            ax.fill_between(theta[order], mean - 3 * std, mean + 3 * std,
                            color="0.5", alpha=0.25, lw=0)
            ax.plot(theta[order], summary["Y"][order, component], c="k", lw=0.5,
                    ls="-")
            ax.plot(theta[order], mean, c="orange", lw=0.8, ls="--")
            ax.plot(theta_obs, summary["Y_obs"][:, component], "ro", markersize=1.2)
            ax.set_xlabel(r"$\theta$")
            ax.set_ylabel(LABELS[component])
            ax.set_ylim(-y_max, y_max)
            fig.savefig(folder / f"{method}_{'xy'[component]}.pdf",
                        bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument(
        "--replot", action="store_true", help="Redraw from the cache without refitting"
    )
    args = parser.parse_args()

    output_folder = Path(__file__).parent.resolve() / ".." / "output"
    cache_path = output_folder / "fig_analytic_example.pkl"
    if args.replot:
        with open(cache_path, "rb") as f:
            summary = pickle.load(f)
    else:
        df = pd.read_pickle(output_folder / "results_eval_fn.pkl")
        mask = df["mode"] == "pinn"
        for k, v in SETUP.items():
            mask &= df[k] == v
        data, outputs = predict_setup(df[mask].iloc[0], args.modes, n_gp=100)
        summary = summarise(data, flatten(outputs))
        with open(cache_path, "wb") as f:
            pickle.dump(summary, f)

    for component in range(2):
        plot_panels(summary, component)
