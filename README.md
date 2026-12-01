# Statistical solutions to underdetermined Laplace's equation

Official code for the paper *Statistical solutions to underdetermined Laplace's equation*.

We infer a distribution over harmonic potentials from sparse, noisy observations of the field F = -∇u. The unknown potential is represented by its values on the boundary of a circular domain and extended into the interior with a Fourier series, so every reconstruction satisfies Laplace's equation exactly. The boundary is inferred with three probabilistic methods: Gaussian processes (standard, curl-free and divergence-free kernels), Bayesian physics-informed neural networks (B-PINNs, sampled with HMC) and ensembles of PINNs. They are evaluated on an analytical solution and on magnetic fields simulated with [MagTense](https://github.com/cmt-dtu-energy/MagTense).

## Installation

Requires Python >= 3.12 (tested with 3.12). From the repository root:

```bash
conda create -n harmonic-bayes python=3.12
conda activate harmonic-bayes
pip install -e .
```

This installs all dependencies, including `dgp` pinned to a fixed commit.

Some notebooks use the `scienceplots` style with LaTeX; see the
[SciencePlots FAQ](https://github.com/garrettj403/SciencePlots/wiki/FAQ#installing-latex)
for installing LaTeX.

## Repository structure

```text
src/hb/          Python package: models, training, GP kernels and utilities
experiments/     Scripts that run the experiments and make the paper's figures
nbs/             Notebooks demonstrating each method
data/            Simulated magnetic fields (MagTense) and boundary data
output/          Stored results of the experiments
```

## Data

`data/magfield_256.h5` and `data/magfield_symm_256.h5` contain the magnetic fields
simulated with MagTense. The analytical test case is generated in the code.

## Reproducing the results

All scripts are run from `experiments/`. Figures are written to `figs/`.

**1. Run the experiments.** `exp_matrix.py` fits every method (GPs, HMC, PINN
ensemble) for all observation settings, each with a fixed seed, and stores the
trained models in `output/`. The trained PINNs are included in this repository,
but the HMC chains (1.1 GB) are not. Regenerate them with

```bash
python exp_matrix.py --modes hmc
```

which takes roughly 1–2 hours on a laptop. HMC sampling is not bit-identical across
hardware and JAX versions, so the HMC results may differ slightly from the paper;
`exp_eval.py` prints a warning when this happens.

**2. Evaluate on held-out points.** `exp_eval.py` rebuilds each setup from its
stored seed and computes the metrics at the held-out points:

```bash
python exp_eval.py                                         # magnetic fields -> output/results_eval.pkl
python exp_eval.py --data fn --out results_eval_fn.pkl     # analytical case -> output/results_eval_fn.pkl
```

Setups already in the output file are skipped, so pass a new `--out` name to
recompute them. Long runs can be split into independent jobs with
`--shard i --n-shards n` and combined afterwards with `--merge`.

The results of step 2 are included in `output/`, so Tables 1–3 and Figs. 6, 8 and 9
can be made without rerunning anything. Figs. 4, 5 and 7 also need the HMC chains.

**3. Figures and tables.**

| Paper | Script |
| --- | --- |
| Fig. 1 | `illustrate_harmonic_nonuniqueness.py` |
| Fig. 2 | `plot_unwrapped_boundary.py` (left), `plot_reconstruction.py` (right) |
| Fig. 3 | Drawn by `exp_matrix.py` with `stats = True`, for every magnetic setup, as `figs/<setup>/B_2d.pdf` |
| Fig. 4 | `fig_analytic_example.py` |
| Fig. 5 | `montage_samples.py`, then `montage_plot.py` |
| Table 1, Table 2, Fig. 6 | `exp_vis.py` (prints the LaTeX rows of Tables 1 and 2) |
| Fig. 7 | `fig_magnetic_example.py` |
| Fig. 8, Fig. 9 | `fig_magnetic_extra.py` |
| Table 3 | `table_magnetic_settings.py` |

`fig_analytic_example.py` and `fig_magnetic_example.py` cache their fits in
`output/`; add `--replot` to redraw from the cache.

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{pollok2026statistical,
  title   = {Statistical solutions to underdetermined {L}aplace's equation},
  author  = {Pollok, Stefan and Peis, Ignacio and Baker, Elizabeth Louise and
             James, Berian and Stensbo-Smidt, Kristoffer and Frellsen, Jes and
             Bj{\o}rk, Rasmus},
  year    = {2026}
}
```
