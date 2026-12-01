"""Re-plot the unwrapped boundary of Figure 2 with the Omega_bd notation.

The original curve was exported by hand from ``nbs/pinn_bnd.ipynb`` and the trained
network is not in the repository, so the red curve is read back from the published
``unwrapped-boundary.png`` (axes calibrated on its tick positions), passed with
``--source``.  Only the labels and fonts differ from the original.
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  # Register the "science" and "ieee" styles.
from PIL import Image

FIGS = Path(__file__).parents[1] / "figs"

# Pixel positions of tick marks in unwrapped-boundary.png: (pixel, value).
X_TICKS = ((426.0, -3.0), (2847.0, 3.0))
Y_TICKS = ((152.0, 10.0), (818.0, -5.0))


def digitize(path: Path) -> tuple[np.ndarray, np.ndarray]:
    red, green, blue, alpha = np.asarray(Image.open(path).convert("RGBA")).astype(int).transpose(2, 0, 1)
    mask = (red > 180) & (green < 90) & (blue < 90) & (alpha > 100)
    columns = np.flatnonzero(mask.any(axis=0))
    rows = np.array([np.flatnonzero(mask[:, c]).mean() for c in columns])
    (x0, v0), (x1, v1) = X_TICKS
    (y0, w0), (y1, w1) = Y_TICKS
    theta = v0 + (columns - x0) * (v1 - v0) / (x1 - x0)
    values = w0 + (rows - y0) * (w1 - w0) / (y1 - y0)
    return theta, values


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Original unwrapped-boundary.png."
    )
    parser.add_argument("--output", type=Path, default=FIGS / "unwrapped-boundary-new.pdf")
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()

    theta, values = digitize(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["science", "ieee"]):
        plt.rcParams.update(
            {"font.family": "serif", "font.size": 16, "text.usetex": not args.no_tex}
        )
        fig, ax = plt.subplots(figsize=(6, 2.1))
        ax.plot(theta, values, color="red", linewidth=1.2)
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-8.0, 12.7)
        ax.set_xlabel(r"$\theta$")
        ax.set_ylabel(r"$u|_{\Omega_{\mathrm{bd}}}$")
        twin = ax.twinx()
        twin.set_ylim(ax.get_ylim())
        fig.savefig(args.output, bbox_inches="tight", transparent=True)
        fig.savefig(args.output.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
