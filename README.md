# HDF: hierarchical dynamic factor models of marketing sensitivities

Code for Ryan Dew and Yuhao Fan, "Modeling Correlated Dynamics in Marketing Sensitivities," *Journal of
Marketing Research*.

The hierarchical dynamic factor model (HDF) lets each household's brand intercepts, price and promotion
sensitivities move over time, across categories, as household-specific weightings of a few shared latent
paths drawn from Gaussian processes. The weights give a low-dimensional, correlated description of how
sensitivities change together. The package fits HDF and the benchmarks the paper compares it with, in
NumPyro on JAX:

| Model (`--model`) | What it is |
|---|---|
| `mcdh_global` | HDF with global factors; `--kernel matern32` (the paper's HDF), `matern12` (HDF-AR(1)) or `rw` (HDF-RW) |
| `mcdh_full` | HDF with global, category and individual factors |
| `mcdh_me` | HDF with observed macroeconomic factors |
| `gpdh` | GPDH, Gaussian-process dynamic heterogeneity |
| `mixed_logit` | CML, a correlated mixed logit |

## Contents

- `hdf/`: the models (`model.py`), inference (`inference.py`), data reading, analysis, simulation, kernels and paths.
- `scripts/fit.py`: fits one model; `scripts/fits/fits.json` is the registry of every fit in the paper, with
  one `run_<id>.sh` per fit (`scripts/fits/README.md`).
- `scripts/metrics/` and `scripts/exhibits/`: the holdout metrics and the paper's figures and tables, computed
  from the chains.
- `data/`: the lookup tables and the public macroeconomic series; the IRI panel itself is licensed and not
  included (`data/README.md`).
- `simulated_example/`: `simulate_panel.py`, which writes a synthetic panel of 1000 households in
  the layout of the IRI data, and `run_example.sh`, which simulates it, fits HDF, GPDH and CML to it and builds
  the basic exhibits. The panel itself is not included; the script writes the same file on every run.
- `environment/`: pinned requirements and a setup script.

Each exhibit script and the figures and tables it makes:

| Script | Makes |
|---|---|
| `fig01_heterogeneity_illustration.py` | Figure 1 |
| `fig03_four_factors.py` | Figure 3 |
| `fig04_price_promo_heatmap.py` | Figure 4 |
| `fig05_individual_trajectories.py` | Figure 5 |
| `fig06_recession_timing_coffee.py` | Figure 6 |
| `fig07_avg_elasticity_across_models.py` | Figure 7 |
| `fig08_ind_elasticity_across_models.py` | Figure 8 |
| `fig09_switchers.py` | Figure 9, Figure 10 |
| `fig11_sim_elasticity_sra.py` | Figure 11 |
| `fig12_cross_elasticity.py` | Figure 12, Table 4 |
| `fig13_macro_series.py` | Figure 13 |
| `fig14_trajectory_comparison.py` | Figure 14 |
| `fig15_accuracy_diff_by_obs.py` | Figure 15 |
| `fig16_full_correlation_matrix.py` | Figure 16 |
| `fig17_category_price_elasticity.py` | Figure 17 |
| `fig18_prob_change_price.py` | Figure 18 |
| `fig19_first_exceedance_price.py` | Figure 19 |
| `fig20_duration_histograms.py` | Figure 20 |
| `fig21_trajectory_examples.py` | Figure 21 |
| `fig23_profit_gain.py` | Figure 23 |
| `tab02_performance_by_category.py` | Table 2, Table 9 |
| `tab03_avg_brand_correlations.py` | Table 3 |
| `tab05_combined_factors.py` | Table 5 |
| `tab06_macro_loadings.py` | Table 6 |
| `tab07_gamma_appendix.py` | Table 7 |
| `tab08_data_summary.py` | Table 8 |
| `tab10_loglik_brier.py` | Table 10 |
| `tab11_accuracy_non_modal.py` | Table 11 |
| `tab12_correlation_tables.py` | Table 12, Table 13, Table 14 |
| `tab15_reasonable_elasticities.py` | Table 15 |
| `tab16_weight_taxonomy.py` | Figure 22, Table 16 |
| `tab17_coupon_profits.py` | Table 17 |

## Install

Python 3.11, with the versions the paper used (JAX 0.4.19, NumPyro 0.13.2, ArviZ 0.17.0):

```
JAX_EXTRA=cpu bash environment/setup_env.sh      # CPU
bash environment/setup_env.sh                    # NVIDIA GPU with a CUDA 12 driver
source .venv/bin/activate
```

`environment/README.md` has the details.

## Run the example

```
bash simulated_example/run_example.sh
```

This runs the package the way you would run it on your own data. It writes a synthetic panel and its lookup
tables to `simulated_example/data/`, points the package there with `HDF_DATA_DIR`, fits HDF, GPDH and CML with
`scripts/fit.py` at the paper's chain settings, computes holdout metrics with
`scripts/metrics/compute_holdout_metrics.py`, builds Table 2 and several figures with the exhibit scripts, and
checks how well the fits recover the parameters that generated the data.

The fits are meant for a GPU: on one NVIDIA GPU slice they took 48.2 minutes
(HDF), 58.6 (GPDH) and 15.1 (CML)
(`simulated_example/outputs/fit_jobs.json`), and on a CPU alone they take many hours. HDF's holdout accuracy is
0.646 against 0.674 for the true coefficients
(`simulated_example/outputs/recovery_metrics.json`). `simulated_example/README.md` has the settings and results,
and how to fit on a GPU and run the rest on a CPU.

## Fit your own data

Put your panel in a folder as `cat.csv`, in the layout of `data/README.md`, with its lookup tables
(`category_table.csv` and one `<category>_brand_table.csv` per category) beside it, and point the package at
the folder:

```
export HDF_DATA_DIR=<your folder>
python scripts/fit.py --model mcdh_global --kernel matern32 --n_global_f 4 --name my_fit
```

The metrics and exhibit scripts read the same folder. `simulated_example/run_example.sh` shows the whole
sequence.

## The paper's results

The journal's replication package, archived with the article, holds the paper's exhibits computed from the
paper's chains, the data-cleaning scripts and instructions for placing the chains. The chains themselves are in
a shared folder: <https://www.dropbox.com/scl/fo/ndow5gal2we16qqkx2126/AIBNJ_Fm_dssbUc8M-qJGDU?rlkey=pprc32scpt64mukgeuliwvqda&dl=0>.

## Acknowledgment

Claude (Anthropic) assisted in compiling, organizing and verifying this replication package.

## License

MIT (`LICENSE`).
