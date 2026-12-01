"""Magnetic-experiment figures by noise level and setting, without the Potential GP.

Uses the plotting functions of ``exp_vis.py`` on ``output/results_eval.pkl``,
restricted to the methods reported in the paper's tables, and writes
  figs/magnetic_calibration_by_noise.pdf   calibration curves per noise level
  figs/magnetic_metrics_by_setting.pdf     error, CRPS and RMSCE per setting
Run from experiments/.
"""

from pathlib import Path

import exp_vis
import pandas as pd

OUTPUTS = {
    "calibration_gp_vs_nongp_by_noise.pdf": "magnetic_calibration_by_noise.pdf",
    "metrics_by_data_heldout.pdf": "magnetic_metrics_by_setting.pdf",
}

df_long = exp_vis.to_long(
    pd.read_pickle(Path(__file__).parent / ".." / "output" / "results_eval.pkl")
)
# The Potential GP is not reported in the paper (equivalent to the curl-free GP)
df_long = df_long[~df_long["method"].str.startswith("curl-free-msp")]

exp_vis.plot_calibration_grouped(df_long, by="noise")
exp_vis.plot_metrics_by_data(df_long)

for src, dst in OUTPUTS.items():
    (exp_vis.FIG_FOLDER / src).replace(exp_vis.FIG_FOLDER / dst)
    print(f"Saved {(exp_vis.FIG_FOLDER / dst).resolve()}")
