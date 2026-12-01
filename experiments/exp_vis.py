from pathlib import Path

import numpy as np
import pandas as pd
import prettytable
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter

# One font for all paper figures: the Times-like STIX fonts, with mathtext rather
# than usetex (usetex drops the minus signs in the PDF backend)
STIX = {
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
}
plt.rcParams.update(STIX)

# Figures drawn at their printed width (text width of the paper: 5.4 in), so that
# these are the font sizes on the page
TEXT_WIDTH = 5.4
PRINT_FONTS = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
}


# Paper label, colour (fixed categorical slot per method) and line style
METHOD_STYLE = {
    "standard": ("Standard GP", "#2a78d6", "-", "o"),
    "standard_fourier": ("Standard GP + Fourier", "#2a78d6", "--", "o"),
    "curl-free": ("Curl-free GP", "#eb6834", "-", "s"),
    "curl-free_fourier": ("Curl-free GP + Fourier", "#eb6834", "--", "s"),
    "div-free": ("Divergence-free GP", "#1baf7a", "-", "^"),
    "div-free_fourier": ("Divergence-free GP + Fourier", "#1baf7a", "--", "^"),
    "hmc": ("BNN (HMC)", "#4a3aa7", "-", "o"),
    "pinn": ("PINN ensemble", "#e34948", "-", "s"),
}
GP_METHODS = [m for m in METHOD_STYLE if m not in ["hmc", "pinn"]]
NON_GP_METHODS = ["hmc", "pinn"]
EVAL_METRICS = [
    "rel_l2",
    "mse",
    "mae",
    "mae_rel",
    "div",
    "curl",
    "div_rel",
    "curl_rel",
    "cov",
    "cov_x",
    "cov_y",
    "pit_hist",
    "pit_hist_x",
    "pit_hist_y",
    "rmsce",
    "rmsce_x",
    "rmsce_y",
    "msd",
    "msd_x",
    "msd_y",
    "crps",
    "w90",
]
# Metrics stored as vectors per row (others are scalars or per-sample arrays)
VECTOR_METRICS = [
    "cov",
    "cov_x",
    "cov_y",
    "pit_hist",
    "pit_hist_x",
    "pit_hist_y",
]
FIG_FOLDER = Path(__file__).parent.resolve() / ".." / "figs"
METRIC_LABELS = {
    "rel_l2": "Relative $L_2$ error (held-out)",
    "crps": "CRPS (held-out)",
    "rmsce": "RMSCE",
    "w90": "Width of 90% interval",
    "msd": "Mean signed coverage deviation (MSD)",
}
# The letter \u03f5 of LaTeX's \epsilon, which mathtext draws as \varepsilon
SIGMA_EPS = "$\\sigma_{\u03f5}$"
CRITERIA_LABELS = {
    "noise": f"Noise level {SIGMA_EPS}",
    "percentage": r"Fraction of segments observed $p$",
    "size_seg": "Segment length",
}
CRITERIA_SYMBOLS = {"noise": SIGMA_EPS, "percentage": "$p$", "size_seg": "segment"}
DATA_LABELS = {"db": "Boundary observations", "db_2d": "Interior observations"}


def to_long(df_eval: pd.DataFrame) -> pd.DataFrame:
    """One row per (setup, method), with GP + Fourier as separate methods."""
    metric_cols = {m + suffix for m in EVAL_METRICS for suffix in ["", "_fourier"]}
    meta = [c for c in df_eval.columns if c not in metric_cols]
    rows = []
    for _, row in df_eval.iterrows():
        for suffix in ["", "_fourier"]:
            if f"rel_l2{suffix}" not in row or not isinstance(
                row[f"rel_l2{suffix}"], np.ndarray
            ):
                continue
            out = {k: row[k] for k in meta}
            out["method"] = row["mode"] + suffix
            for m in EVAL_METRICS:
                if m + suffix not in row:
                    continue
                value = np.asarray(row[m + suffix])
                # Per-sample physics metrics are summarised by their mean
                out[m] = value if m in VECTOR_METRICS else float(np.mean(value))
            rows.append(out)
    return pd.DataFrame(rows)


def mean_ci(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over the first axis and the half-width of its 95% confidence interval."""
    return values.mean(axis=0), 1.96 * values.std(axis=0) / np.sqrt(len(values))


def median_ci(values: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    """Bootstrap 95% confidence interval of the median."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(values), (n_boot, len(values)))
    return tuple(np.quantile(np.median(values[idx], axis=1), [0.025, 0.975]))


def no_minor_labels(ax, axis: str = "x") -> None:
    """Hide minor tick labels of a log axis, which overlap on short ranges."""
    getattr(ax, f"{axis}axis").set_minor_formatter(NullFormatter())


def save_fig(fig, fname: str) -> None:
    FIG_FOLDER.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_FOLDER / f"{fname}.pdf", bbox_inches="tight")
    plt.close(fig)


@plt.rc_context(PRINT_FONTS)
def plot_calibration_grouped(
    df_long: pd.DataFrame, by: str | None = None, component: str = ""
) -> None:
    """Calibration curves of all methods: GP methods left, non-GP methods right.

    Each curve is the mean observed coverage over setups with the 95% confidence
    interval of the mean as band. The right panel repeats the best-calibrated GP
    (lowest median RMSCE) in grey. ``component`` selects the pooled coverage ("") or
    that of H_x ("_x") or H_y ("_y").
    """
    levels = np.linspace(0.1, 0.9, 10)
    groups = [None] if by is None else sorted(df_long[by].unique())
    fig, axes = plt.subplots(
        len(groups),
        2,
        figsize=(0.8 * TEXT_WIDTH, 1.5 * len(groups) + 1.35),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    title_comp = {"": "", "_x": r" ($H_x$)", "_y": r" ($H_y$)"}[component]

    best_gps = {}
    for group in groups:
        df_g = df_long if group is None else df_long[df_long[by] == group]
        rmsce = df_g.groupby("method")["rmsce" + component].median()
        best_gps[group] = rmsce[rmsce.index.isin(GP_METHODS)].idxmin()

    handles = {}
    for g, group in enumerate(groups):
        df_g = df_long if group is None else df_long[df_long[by] == group]
        best_gp = best_gps[group]

        panels = [
            ("Gaussian processes", GP_METHODS),
            ("Neural networks", [*NON_GP_METHODS, best_gp]),
        ]
        for j, (title, methods) in enumerate(panels):
            ax = axes[g, j]
            (handles["Perfect calibration"],) = ax.plot(
                [0, 1], [0, 1], c="0.6", lw=1, ls=":"
            )
            for method in methods:
                cov = df_g[df_g["method"] == method]["cov" + component]
                if cov.empty:
                    continue
                label, color, ls, marker = METHOD_STYLE[method]
                if j == 1 and method == best_gp:
                    # Named in the legend only if it is the same for all groups
                    same = len(set(best_gps.values())) == 1
                    color, label = "0.55", f"{label} (best)" if same else "Best GP"
                mean, ci = mean_ci(np.stack(cov.values))
                (handles[label],) = ax.plot(
                    levels, mean, ls=ls, c=color, lw=1.4, marker=marker, ms=3
                )
                ax.fill_between(levels, mean - ci, mean + ci, color=color,
                                alpha=0.15, lw=0)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            if g == 0:
                ax.set_title(title + title_comp)
            if group is not None:
                ax.text(0.04, 0.95, f"{CRITERIA_SYMBOLS[by]} = {group}",
                        transform=ax.transAxes, va="top")
            if g == len(groups) - 1:
                ax.set_xlabel("Nominal coverage")
            if j == 0:
                ax.set_ylabel("Observed coverage")

    fig.legend(handles.values(), handles.keys(), ncols=2, frameon=False,
               loc="outside lower center", handlelength=2.4, columnspacing=1.2,
               labelspacing=0.25)
    save_fig(
        fig,
        "calibration_gp_vs_nongp"
        + ("" if by is None else f"_by_{by}")
        + {"": "", "_x": "_Hx", "_y": "_Hy"}[component],
    )


@plt.rc_context(PRINT_FONTS)
def plot_metric_vs(
    df_long: pd.DataFrame,
    criteria: tuple[str, ...] = ("noise", "percentage"),
    metric: str = "rel_l2",
) -> None:
    """Median of a held-out metric against experimental settings, one panel each.

    Bands are the bootstrap 95% confidence intervals of the median.
    """
    fig, axes = plt.subplots(
        1, len(criteria), figsize=(TEXT_WIDTH, 3.4), sharey=True, squeeze=False,
        layout="constrained",
    )
    for ax, crit in zip(axes[0], criteria, strict=True):
        values = sorted(df_long[crit].unique())
        # Evenly spaced settings (noise and p are not linear in the experiment grid)
        x = np.arange(len(values))
        for method, (label, color, ls, marker) in METHOD_STYLE.items():
            df_m = df_long[df_long["method"] == method]
            if df_m.empty:
                continue
            per_value = [df_m[df_m[crit] == v][metric].values for v in values]
            med = [np.median(v) for v in per_value]
            lo, hi = np.array([median_ci(v) for v in per_value]).T
            ax.plot(x, med, ls=ls, c=color, lw=1.5, marker=marker, ms=3.5, label=label)
            ax.fill_between(x, lo, hi, color=color, alpha=0.08, lw=0)
        ax.set_xticks(x, [f"{v:g}" for v in values])
        ax.set_yscale("log")
        ax.set_xlabel(CRITERIA_LABELS[crit])
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel(METRIC_LABELS.get(metric, metric))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=2, frameon=False,
               loc="outside lower center", handlelength=2.8, labelspacing=0.25)
    save_fig(fig, f"{'_'.join(criteria)}_{metric}_heldout")


@plt.rc_context(PRINT_FONTS)
def plot_metrics_by_data(
    df_long: pd.DataFrame, metrics: tuple[str, ...] = ("rel_l2", "crps", "rmsce")
) -> None:
    """Dot plot of held-out metrics per method for boundary and interior data.

    Dots are medians over setups and whiskers the IQR. Filled markers are boundary
    observations (db), open markers interior observations (db_2d).
    """
    methods = [m for m in METHOD_STYLE if m in df_long["method"].unique()]
    y = np.arange(len(methods))[::-1]
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(TEXT_WIDTH, 3.7), sharey=True, layout="constrained"
    )
    for ax, metric in zip(np.atleast_1d(axes), metrics, strict=True):
        for yi, method in zip(y, methods, strict=True):
            _, color, _, marker = METHOD_STYLE[method]
            for d, (data_type, offset) in enumerate([("db", 0.17), ("db_2d", -0.17)]):
                vals = df_long[
                    (df_long["method"] == method) & (df_long["data"] == data_type)
                ][metric]
                if vals.empty:
                    continue
                q1, med, q3 = vals.quantile([0.25, 0.5, 0.75])
                ax.plot([q1, q3], [yi + offset] * 2, c=color, lw=1.3)
                ax.plot(med, yi + offset, marker=marker, ms=4.5, ls="none", c=color,
                        mfc=color if d == 0 else "white", mew=1.2)
        ax.set_xscale("log")
        no_minor_labels(ax)
        ax.set_xlabel(METRIC_LABELS.get(metric, metric).replace(" (", "\n("))
        ax.grid(True, axis="x", alpha=0.3)
        ax.axhline(len(NON_GP_METHODS) - 0.5, c="0.7", lw=0.8)
    axes[0].set_yticks(y, [METHOD_STYLE[m][0] for m in methods])
    handles = [
        plt.Line2D([], [], marker="o", c="0.4", mfc=mfc, ls="none", label=label)
        for mfc, label in [("0.4", DATA_LABELS["db"]), ("white", DATA_LABELS["db_2d"])]
    ]
    fig.legend(handles=handles, ncols=2, frameon=False, loc="outside lower center")
    save_fig(fig, "metrics_by_data_heldout")


def plot_pit(df_long: pd.DataFrame, component: str = "") -> None:
    """PIT histograms per method, averaged over setups.

    Uniform (density 1) if calibrated; U-shaped if over-confident and hump-shaped if
    under-confident. The stored 20 bins are merged pairwise into 10, as the PIT of
    the 10-member PINN ensemble only takes the values k/10.
    """
    layout = [
        ["standard", "curl-free", "div-free", "hmc"],
        ["standard_fourier", "curl-free_fourier", "div-free_fourier", "pinn"],
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, sum(layout, []), strict=True):
        label, color, *_ = METHOD_STYLE[method]
        hists = df_long[df_long["method"] == method]["pit_hist" + component]
        if hists.empty:
            ax.set_visible(False)
            continue
        density = np.stack(hists.values).mean(axis=0).reshape(-1, 2).mean(axis=1)
        edges = np.linspace(0, 1, len(density) + 1)
        ax.stairs(density, edges, fill=True, color=color, alpha=0.35)
        ax.stairs(density, edges, color=color, lw=1.5)
        ax.axhline(1, c="0.3", lw=1, ls=":")
        ax.set_title(label, fontsize=8)
        ax.set_xlim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("PIT")
    for ax in axes[:, 0]:
        ax.set_ylabel("Density")
    title_comp = {"": "", "_x": r" ($H_x$)", "_y": r" ($H_y$)"}[component]
    fig.suptitle("PIT histograms" + title_comp, fontsize=10)
    fig.tight_layout()
    save_fig(fig, "pit_hist" + {"": "", "_x": "_Hx", "_y": "_Hy"}[component])


def plot_sharpness_calibration(df_long: pd.DataFrame) -> None:
    """Sharpness (W90) against signed miscalibration (MSD) per method.

    Points are medians over setups and error bars the IQR. MSD > 0 means
    under-confident, MSD < 0 over-confident. Open markers are GP + Fourier.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axhline(0, c="0.6", lw=1, ls=":")
    for method, (label, color, ls, marker) in METHOD_STYLE.items():
        df_m = df_long[df_long["method"] == method]
        if df_m.empty:
            continue
        w = df_m["w90"].quantile([0.25, 0.5, 0.75]).values
        m = df_m["msd"].quantile([0.25, 0.5, 0.75]).values
        ax.errorbar(
            w[1], m[1],
            xerr=[[w[1] - w[0]], [w[2] - w[1]]],
            yerr=[[m[1] - m[0]], [m[2] - m[1]]],
            c=color, marker=marker, ms=7, mfc="white" if ls == "--" else color,
            mew=1.5, elinewidth=1, capsize=0, alpha=0.9, label=label,
        )
    ax.set_xscale("log")
    no_minor_labels(ax)
    ax.set_xlabel(METRIC_LABELS["w90"])
    ax.set_ylabel(METRIC_LABELS["msd"])
    ax.text(0.02, 0.97, "under-confident", transform=ax.transAxes, va="top",
            fontsize=8, c="0.4")
    ax.text(0.02, 0.03, "over-confident", transform=ax.transAxes, va="bottom",
            fontsize=8, c="0.4")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save_fig(fig, "sharpness_calibration_heldout")


def table_magnetic(df_long: pd.DataFrame) -> str:
    """LaTeX rows of Table 2: median [IQR] over setups."""

    def fmt(series, scale=1.0, digits=2):
        q = series.quantile([0.25, 0.5, 0.75]).values * scale
        return f"{q[1]:.{digits}f} [{q[0]:.{digits}f}, {q[2]:.{digits}f}]"

    lines = [
        r"Method & $\epsilon_{L2}$ (\%) & $\epsilon_{\nabla\cdot}$ (\%) & "
        r"$\epsilon_{\nabla\times}$ (\%) & RMSCE & MSD & CRPS ($\times10^{-3}$) "
        r"& Runtime (s) \\"
    ]
    for method, (label, *_) in METHOD_STYLE.items():
        df_m = df_long[df_long["method"] == method]
        if df_m.empty:
            continue
        cells = [
            label,
            fmt(df_m["rel_l2"], 100, 1),
            fmt(df_m["div_rel"], 100, 1),
            fmt(df_m["curl_rel"], 100, 1),
            fmt(df_m["rmsce"], 1, 3),
            fmt(df_m["msd"], 1, 3),
            fmt(df_m["crps"], 1e3, 2),
            f"{df_m['runtime'].median():.1f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    table = "\n".join(lines)
    print(table)
    return table


def calc_stats(
    df, mode, mae_rel_lim=1e12, fourier=False, printing=True
) -> dict[str, tuple[float, float]]:
    res_dict = {}
    div_key = "div_fourier" if fourier else "div"
    div = df[df["mode"] == mode][div_key].apply(np.mean).mean()
    div_std = df[df["mode"] == mode][div_key].apply(np.std).mean()

    curl_key = "curl_fourier" if fourier else "curl"
    curl = df[df["mode"] == mode][curl_key].apply(np.mean).mean()
    curl_std = df[df["mode"] == mode][curl_key].apply(np.std).mean()

    mse_key = "mse_fourier" if fourier else "mse"
    mse = df[df["mode"] == mode][mse_key].apply(np.mean).mean()
    mse_std = df[df["mode"] == mode][mse_key].apply(np.std).mean()

    mae_rel_key = "mae_rel_fourier" if fourier else "mae_rel"
    df_mae = df[df["mode"] == mode][mae_rel_key]
    mae_rel = (
        np.stack(df_mae.apply(np.mean)[df_mae.apply(np.mean) < mae_rel_lim].values)
    ).mean() * 100
    mae_rel_std = (
        np.stack(df_mae.apply(np.std)[df_mae.apply(np.std) < mae_rel_lim].values)
    ).mean() * 100
    if printing:
        print(f"{div_key}: {div:.2f}")
        print(f"{curl_key}: {curl:.2f}")
        print(f"{mae_rel_key} (median): {np.median(mae_rel):.2f}%")

    cov_key = "cov_fourier" if fourier else "cov"
    if cov_key not in df.columns:
        observed_coverage_mean = None
        observed_coverage_std = None
    else:
        observed_coverage = np.stack(
            df[df["mode"] == mode][cov_key].apply(np.array).values
        )
        observed_coverage_mean = np.mean(observed_coverage, axis=0)
        observed_coverage_std = np.std(observed_coverage, axis=0)
    if printing:
        print(f"Mean coverage: {observed_coverage_mean}")

    res_dict["div"] = (div, div_std)
    res_dict["curl"] = (curl, curl_std)
    res_dict["mse"] = (mse, mse_std)
    res_dict["mae_rel"] = (mae_rel, mae_rel_std)
    res_dict["observed_coverage_mean"] = (observed_coverage_mean, observed_coverage_std)

    return res_dict


def res_specific(df, criteria, metric, plotting=True, printing=False) -> None:
    if criteria == "data":
        crit_values = df["data"].unique()
    elif criteria == "percentage":
        crit_values = df["percentage"].unique()
    elif criteria == "noise":
        crit_values = df["noise"].unique()
    else:
        crit_values = df["size_seg"].unique()

    fname = f"{criteria}_{metric}"
    print(f"Experiment Results Summary by {criteria}:")

    # Pretty print results of optimisation:
    res_table = prettytable.PrettyTable()
    res_table.field_names = [
        "Mode",
        f"{criteria.capitalize()}",
        f"{metric.capitalize()}",
        f"{metric.capitalize()} Std",
    ]

    # Plotting metric vs criteria
    plt.clf()
    colors = {
        "pinn": "b",
        "hmc": "brown",
        "standard": "g",
        "standard_fourier": "g",
        "curl-free": "c",
        "curl-free_fourier": "c",
        "div-free": "y",
        "div-free_fourier": "y",
        "curl-free-msp": "r",
        "curl-free-msp_fourier": "r",
    }
    for crit in crit_values:
        print(f"\n--- {criteria.capitalize()}: {crit} ---")
        df_subset = df[df[criteria] == crit]

        for mode in df_subset["mode"].unique():
            print(f"===={mode.upper()}====")

            res_dict = calc_stats(df_subset, mode, printing=printing)
            res_table.add_row(
                [
                    mode,
                    crit,
                    res_dict[metric][0],
                    res_dict[metric][1],
                ]
            )

            if mode in ["standard", "curl-free", "div-free", "curl-free-msp"]:
                res_dict_f = calc_stats(
                    df_subset, mode, fourier=True, printing=printing
                )
                res_table.add_row(
                    [
                        f"{mode}_fourier",
                        crit,
                        res_dict_f[metric][0],
                        res_dict_f[metric][1],
                    ]
                )

            if plotting:
                plt.plot(
                    crit,
                    res_dict[metric][0],
                    "o-",
                    c=colors[mode],
                )
                if mode in [
                    "standard",
                    "curl-free",
                    "div-free",
                    "curl-free-msp",
                ]:
                    plt.plot(
                        crit,
                        res_dict_f[metric][0],
                        "o-",
                        c=colors[f"{mode}_fourier"],
                        alpha=0.25,
                    )

    plt.xlabel(f"{criteria.capitalize()}")
    plt.ylabel(f"{metric.capitalize()}")
    # plt.legend(
    #     handles=[Line2D([0], [0], color=c, lw=2) for c in colors.values()],
    #     labels=list(colors.keys()),
    # )
    plt.grid(True, alpha=0.3)

    ffolder = Path(__file__).parent.resolve() / ".." / "figs"
    if not ffolder.exists():
        ffolder.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        ffolder / f"{fname}.jpg",
        bbox_inches="tight",
    )
    plt.close()

    if printing:
        res_table.float_format = "5.5"
        print(res_table)


def res_scenario(df, printing=False) -> None:
    print("Experiment Results Summary:")
    for percentage in [0.01, 0.05, 0.1, 0.2]:
        for noise in [1e-3, 1e-2, 5e-2]:
            for size_seg in [1, 20]:
                if size_seg == 20 and percentage == 0.01:
                    continue
                for data_type in ["db", "db_2d", "fn"]:
                    if data_type == "fn" and percentage == 0.05 and noise == 0.01:
                        continue
                    if data_type == "fn" and percentage == 0.1 and noise == 0.001:
                        continue
                    if data_type == "fn" and percentage == 0.1 and noise == 0.01:
                        continue
                    if data_type == "fn" and percentage == 0.1 and noise == 0.05:
                        continue
                    if data_type == "fn" and percentage == 0.2 and noise == 0.001:
                        continue
                    if data_type == "fn" and percentage == 0.2 and noise == 0.01:
                        continue
                    # fname = f"p{percentage}_n{noise}_s{size_seg}_{data_type}"
                    print(
                        f"\n--- Setting: Percentage={percentage}, Noise={noise}, "
                        f"Seg={size_seg}, Type={data_type} ---"
                    )
                    # Pretty print results of optimisation:
                    res_table = prettytable.PrettyTable()
                    res_table.field_names = [
                        "Mode",
                        "Div",
                        "Curl",
                        "MSE (1e-3)",
                        "MAE (%)",
                    ]
                    df_subset = df[
                        (df["percentage"] == percentage)
                        & (df["noise"] == noise)
                        & (df["size_seg"] == size_seg)
                        & (df["data"] == data_type)
                    ]
                    for mode in df_subset["mode"].unique():
                        print(f"===={mode.upper()}====")

                        res_dict = calc_stats(df_subset, mode, printing=printing)
                        res_table.add_row(
                            [
                                mode,
                                res_dict["div"][0],
                                res_dict["curl"][0],
                                res_dict["mse"][0],
                                res_dict["mae_rel"][0],
                            ]
                        )

                        if mode in [
                            "standard",
                            "curl-free",
                            "div-free",
                            "curl-free-msp",
                        ]:
                            res_dict_f = calc_stats(
                                df_subset, mode, fourier=True, printing=printing
                            )
                            res_table.add_row(
                                [
                                    f"{mode}_fourier",
                                    res_dict_f["div"][0],
                                    res_dict_f["curl"][0],
                                    res_dict_f["mse"][0],
                                    res_dict_f["mae_rel"][0],
                                ]
                            )

                    res_table.float_format = "5.3"
                    print(res_table)


def join_results(output_folder: Path) -> None:
    pkl_files = [f for f in output_folder.glob("*.pkl") if f.stem != "results"]
    dfs = [pd.read_pickle(f) for f in pkl_files]
    df = pd.concat(dfs, ignore_index=True)
    df.to_pickle(output_folder / "results.pkl")


if __name__ == "__main__":
    output_folder = Path(__file__).parent.resolve() / ".." / "output"
    if not output_folder.exists():
        output_folder.mkdir(parents=True, exist_ok=True)

    # Held-out evaluation of the analytical solution: Table 1 of the paper
    eval_fn_path = output_folder / "results_eval_fn.pkl"
    if eval_fn_path.exists():
        df_fn = to_long(pd.read_pickle(eval_fn_path))
        table_magnetic(df_fn[df_fn["method"].isin(METHOD_STYLE)])

    # Held-out evaluation of the magnetic experiments (experiments/exp_eval.py)
    eval_path = output_folder / "results_eval.pkl"
    if eval_path.exists():
        df_long = to_long(pd.read_pickle(eval_path))
        # Only the methods in the paper (the potential GP is equivalent to the
        # curl-free GP and is left out)
        df_long = df_long[df_long["method"].isin(METHOD_STYLE)]
        # Paper: Table 2 and Fig. 6 (Fig. 7 is fig_magnetic_example.py)
        table_magnetic(df_long)
        plot_metric_vs(df_long, ("noise", "percentage"), "rel_l2")
        plot_calibration_grouped(df_long)

    # Original metrics at the observed points
    # df = pd.read_pickle(output_folder / "results.pkl")
    # res_scenario(df, printing=False)
    # res_specific(df, criteria="noise", metric="mae_rel")
