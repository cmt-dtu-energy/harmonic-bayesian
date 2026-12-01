"""LaTeX rows of the table "error by segment size and observation setting".

Median relative L2 error (%) at the held-out points of the magnetic experiments,
grouped by segment size and by observation setting (boundary/interior), from
``output/results_eval.pkl``. Run from experiments/ and paste the printed rows.
"""

from pathlib import Path

import pandas as pd
from exp_vis import to_long

ROWS = [
    ("standard", r"Std.\ GP"),
    ("standard_fourier", r"Std.\ GP + F."),
    ("curl-free", "Curl-free GP"),
    ("curl-free_fourier", "Curl-free GP + F."),
    ("div-free", "Div-free GP"),
    ("div-free_fourier", "Div-free GP + F."),
    ("hmc", "BNN (HMC)"),
    ("pinn", "PINN ensemble"),
]
COLUMNS = [("size_seg", 1), ("size_seg", 20), ("data", "db"), ("data", "db_2d")]

df = to_long(pd.read_pickle(Path(__file__).parent / ".." / "output" / "results_eval.pkl"))
n = df[df["method"] == "hmc"]
print("% setups per column:", [int((n[c] == v).sum()) for c, v in COLUMNS])
for method, label in ROWS:
    d = df[df["method"] == method]
    cells = [f"{100 * d[d[c] == v]['rel_l2'].median():.1f}" for c, v in COLUMNS]
    print(f"{label:18s} & " + " & ".join(cells) + r" \\")
