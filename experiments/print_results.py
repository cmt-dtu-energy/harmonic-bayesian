from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def mean_std_plt(x, val, ax) -> None:
    m = np.mean(val, axis=1)
    std = np.std(val, axis=1)
    ax.plot(x, m, color="orange", linewidth=0.5)
    ax.fill_between(
        x,
        m - 3 * std,
        m + 3 * std,
        alpha=0.1,
        label=r"95% confidence interval",
    )


def main(
    percentages: list[float],
    noise: list[float],
    modes: list[str],
    data: str = "db",
    gp_name: str | None = None,
    hmc_name: str | None = None,
    fname: str = "",
) -> None:
    noise_str = "_".join([str(n) for n in noise])
    filename = f"res_{noise_str}_{fname}.png"

    # Load the CSV file from the output folder
    output_folder = Path(__file__).parent.resolve() / ".." / "output"

    df_gp = (
        pd.read_pickle(output_folder / Path(gp_name))
        if gp_name is not None
        else pd.DataFrame()
    )

    df_hmc = (
        pd.read_pickle(output_folder / Path(hmc_name))
        if hmc_name is not None
        else pd.DataFrame()
    )

    df = None
    for noise_lvl in noise:
        df_noise = pd.concat(
            [df_gp[df_gp["noise"] == noise_lvl], df_hmc[df_hmc["noise"] == noise_lvl]],
            ignore_index=True,
        )
        df = df_noise if df is None else pd.concat([df, df_noise], ignore_index=True)

    # Plot metrics for each mode
    colors = ["r", "g", "b", "r", "g", "b"]
    metrics = [
        "div",
        "curl",
        "mae_rel",
        "div_fourier",
        "curl_fourier",
        "mae_rel_fourier",
    ]
    y_labels = ["Divergence", "Curl", "MAE [%]"]
    _, ax = plt.subplots(3, 1, figsize=(10, 15))
    for i, metric in enumerate(metrics):
        for mode in modes:
            if mode == "hmc" and "fourier" not in metric:
                continue
            plot_list = []
            plot_list_std = []
            for percentage in percentages:
                df_mean = df[
                    (df["percentage"] == percentage)
                    & (df["mode"] == mode)
                    & (df["data"] == data)
                ].apply(lambda row, metric=metric: row[metric].mean(), axis=1)
                plot_list.append(df_mean.iloc[0])
                print(df_mean.iloc[0])

                if "mae" in metric:
                    df_std = df[
                        (df["percentage"] == percentage)
                        & (df["mode"] == mode)
                        & (df["data"] == data)
                    ].apply(lambda row, metric=metric: row[metric].std(), axis=1)
                    plot_list_std.append(df_std.iloc[0])

            ax[i % 3].plot(
                percentages,
                plot_list,
                label=metric,
                color=colors[modes.index(mode) % len(modes)],
                linewidth=0.5,
                marker="o",
                linestyle="-" if "f" in metric else "--",
                alpha=1.0 if "f" in metric else 0.5,
            )
            if "mae" in metric:
                ax[i % 3].fill_between(
                    percentages,
                    np.maximum(
                        np.zeros(len(plot_list)),
                        np.array(plot_list) - np.array(plot_list_std),
                    ),
                    np.array(plot_list) + np.array(plot_list_std),
                    alpha=0.2,
                    color=colors[modes.index(mode) % len(modes)],
                )

        ax[i % 3].set_xlabel("Percentage")
        # ax[i].set_ylim(0, 0.1)
        if "mae" not in metric:
            ax[i % 3].set_yscale("log")
        # ax[i % 3].set_title(f"{metric} vs Percentage")

        ax[i % 3].set_ylabel(y_labels[metrics.index(metric) % 3])
        ax[i % 3].legend(modes)

    plt.tight_layout()
    ffolder = Path(__file__).parent.resolve() / ".." / "figs"
    plt.savefig(ffolder / filename)


if __name__ == "__main__":
    main(
        percentages=[0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5],
        noise=[1e-1],
        modes=["hmc"],  # ["curl-free-msp", "curl-free", "div-free"]
        data="db",
        gp_name="results_gp_fn_db_real_noise.pkl",
        hmc_name="results_hmc_ensemble.pkl",
        fname="db_fn_ensemble",
    )
