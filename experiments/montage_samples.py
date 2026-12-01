"""Collect boundary posterior samples for the montage figure (run from experiments/).

Rebuilds one boundary-observation setup from its stored seed, loads the saved HMC
chain of the B-PINN (never retrains) and stores the radial field
samples on the boundary, which determine each harmonic reconstruction.

Arguments: output file, field index, observed fraction, noise level, segment size.
The samples of the montage figure are written by
    python montage_samples.py ../output/montage_samples.npz 10 0.1 0.01 20
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from exp_eval import predict_setup  # noqa: E402  (patches train/train_hmc to load-only)

out = Path(sys.argv[1])
SETUP = {"data": "db", "field_idx": int(sys.argv[2]), "percentage": float(sys.argv[3]),
         "noise": float(sys.argv[4]), "size_seg": int(sys.argv[5])}
MODES = ["hmc"]

df = pd.read_pickle(Path.cwd() / ".." / "output" / "results.pkl")
mask = df["mode"] == "pinn"
for k, v in SETUP.items():
    mask &= df[k] == v
row = df[mask].iloc[0]

data, outputs = predict_setup(row, MODES, n_gp=100)
_, training_set, gt_set, X_test, idx_obs, _, _ = data

# Reproduction check: the HMC observed-point MSE must match the original run
for mode in MODES:
    stored = df[(df["mode"] == mode) & np.all([df[k] == row[k] for k in SETUP], axis=0)]
    new = float(np.mean(outputs[mode][0]["mse"]))
    old = float(np.mean(np.asarray(stored["mse"].values[0])))
    print(f"{mode}: observed-point MSE new={new:.6e} stored={old:.6e}")

np.savez(
    out,
    X_bnd=np.asarray(X_test),
    X_obs=np.asarray(training_set.X),
    Y_obs=np.asarray(training_set.Y),
    Y_gt=np.asarray(gt_set.Y),
    **{f"Fr_{m}": np.asarray(outputs[m][1][""][1])[:, 0] for m in MODES},
)
print("saved", out)
