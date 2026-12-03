# Simulated example

This folder runs the package end to end without the licensed IRI panel, exactly as you would run it on your
own data. `simulate_panel.py` writes a synthetic panel of 1000 households and
48 quarters, in the schema of `data/cat.csv` (`data/README.md`) and with synthetic
brand names, into the data folder `simulated_example/data/`. The package's standard scripts then fit HDF (the
paper's main specification), GPDH and CML to it, compute their holdout metrics and draw the exhibits, and
`check_recovery.py` compares the estimates with the parameters that generated the data.

The outputs have the paper's layout but say nothing about the paper's results. The choices are drawn from
the HDF model itself, so HDF is the correctly specified model here. Only category- and panel-level aggregates
of the IRI panel (`data/category_calibration.json`; no brand, household, store or week value) and posterior
means from the paper's HDF chain (`data/generating_params.npz`; households resampled, noised and shuffled)
enter the simulation. Both files are committed, so the simulation needs neither the panel nor the chain. The
synthetic panel itself is not shipped: `run_example.sh` writes it first, and with its seed it is the same file
on every run (`cat.csv`, sha256 `19bcc0498159b5d1204427629f951c00da08eb096e77c8bf37fb9f495921fac6`).

## Running it

From the repository root, with the environment of `environment/README.md` (tested with Python 3.11,
jax 0.4.19, numpyro 0.13.2, arviz 0.17):

```
bash simulated_example/run_example.sh               # everything, with the paper's chain settings
SKIP_FITS=1 bash simulated_example/run_example.sh   # metrics, exhibits and recovery on chains already fit
```

**How long it takes.** With the paper's chain settings (800 warmup and 200
samples, NUTS tree depth 10, seed 0) the three fits took
48.2 minutes (HDF), 58.6 (GPDH) and
15.1 (CML) on one NVIDIA GPU slice with 45 GB of memory, and the metrics,
exhibits and recovery check on those chains 540.2 seconds on a CPU; on a CPU alone the fits
take many hours. To fit on a GPU machine and run the rest elsewhere, run the simulation and the three
`scripts/fit.py` commands of `run_example.sh` with the environment it sets, copy the chains to
`simulated_example/outputs/chains/`, then use `SKIP_FITS=1`, which writes the same panel again if the data
folder has none.

**Settings.** Every seed and size sits at the top of `run_example.sh`. From the environment: `HDF_WARMUP`,
`HDF_SAMPLES`, `HDF_TREE_DEPTH` (and the same for `GPDH_` and `CML_`) override one chain setting; `DATA_DIR`
moves the data folder (never the repository's `data/`); `OUT_DIR` moves the outputs; `PYTHON` picks the
interpreter; `PARALLEL_FITS=1` runs the three fits side by side. Chains much shorter than the paper's only
check that the pipeline runs; on this panel they do not recover the truth.

## What `run_example.sh` does

Each stage is logged to `<OUT_DIR>/logs/<stage>.log`, with its start and end in `stage_times.tsv`.

1. `simulate_panel.py --out-dir simulated_example/data` writes `cat.csv`, the lookup tables
   (`category_table.csv`, `<category>_brand_table.csv`), `truth.npz` (the generating parameters) and
   `sim_provenance.json` (seeds, sizes and the achieved aggregates).
2. It points the package at the example: `HDF_DATA_DIR=simulated_example/data`,
   `HDF_OUTPUTS_DIR=simulated_example/outputs`, `HDF_CHAINS_DIR=simulated_example/outputs/chains`. Every
   script then reads the panel and the lookup tables from the data folder and writes its outputs and chains
   under the example's folders, so the repository's `data/` and `outputs/` are never touched.
3. `scripts/fit.py` fits HDF with 4 global Matérn-3/2 factors (`--name sim_hdf_f4`), GPDH
   (`sim_gpdh`, Matérn-3/2) and CML (`sim_cml`), all with `--test_type fore --n_periods_holdout
   4`.
4. `scripts/metrics/compute_holdout_metrics.py` scores each fit on the held-out quarters →
   `metrics/holdout_metrics_sim_{hdf_f4,gpdh,cml}.json`.
5. The exhibit scripts below.
6. `check_recovery.py` compares the fits with `data/truth.npz` → `recovery_metrics.json`.

Steps 2 to 5 are how the package runs on any panel: put your `cat.csv` and its lookup tables in a folder, set
`HDF_DATA_DIR` to it, and run the same commands.

## What it produces

Under `outputs/`, each exhibit with its values JSON in `metrics/` or `tables/`:

| Script | Output |
|---|---|
| `tab02_performance_by_category.py --models HDF=sim_hdf_f4 CML=sim_cml GPDH=sim_gpdh` | `tables/tab02_performance_by_category.tex`, `tables/full_prediction_results.tex` (Tables 2 and 9) |
| `fig03_four_factors.py` | `figures/latent_factors_with_credible_intervals.pdf` |
| `fig04_price_promo_heatmap.py` | `figures/pt_tp_heatmap.pdf` |
| `fig07_avg_elasticity_across_models.py` | `figures/compare_avg_elas_across_models.pdf` |
| `fig08_ind_elasticity_across_models.py --ids ...` | `figures/compare_ind_elas_across_models.pdf` |
| `fig16_full_correlation_matrix.py` | `figures/full_corr.pdf` |
| `tab03_avg_brand_correlations.py`, `tab12_correlation_tables.py` | `tables/tab03_*.tex`, `tables/tab12_*`, `tab13_*`, `tab14_*` |
| `input_lambda_block_means.py`, `tab08_data_summary.py` | `metrics/lambda_block_means.json`, `tables/tab08_data_summary.tex` |
| `fig15_accuracy_diff_by_obs.py`, `fig17_category_price_elasticity.py` | `figures/accuracy_diff_by_total_obs_with_err.pdf`, `figures/avg_elas.pdf` |
| `tab15_reasonable_elasticities.py` | `tables/tab15_reasonable_elasticities.tex` |

Table 2 has three columns, HDF, CML and GPDH, the models fit here. Figure 3's shaded quarters mark the Great
Recession in the IRI panel and nothing here. Figure 8 plots the three synthetic households with the most
training quarters with a soda purchase (`data/sim_provenance.json`, `fig08_case_study_ids`).

These exhibit scripts need the IRI panel or the paper's own chains and do not run on the example:

| Script | Why |
|---|---|
| `tab11_accuracy_non_modal.py`, `fig05`, `fig06`, `fig21`, `fig09`, `fig18`, `tab10`, `fig23` | read the cache of the paper's chains (`setup_data.pkl`) or map the paper's fit ids, with no option for other fits |
| `fig14_trajectory_comparison.py` | households and parameters picked by hand from the real panel |
| `fig06`, `fig19_first_exceedance_price.py`, `fig20_duration_histograms.py`, `input_descriptive_context.py` | defined around the timing of the Great Recession |
| `fig13`, `tab06`, `tab07` | the observed macroeconomic series and the paper's observed-factor fits |
| `tab16_weight_taxonomy.py` | the paper's chain and the recession-period behaviour of the real households |
| `input_cross_elasticity.py`, `fig12` | the paper's canonical HDF chain, or the elasticity JSON computed from it |
| `tab05_combined_factors.py` | the paper's combined-factor fits by id |
| `tab17_coupon_profits.py` | its 95%-interval column is read from `fig23`'s output, which needs the paper's cache |
| `fig11_sim_elasticity_sra.py`, `fig01` | the identification simulation in `iden_sims/`, and a stand-alone illustration |

## The synthetic panel

With the seeds in `run_example.sh`, step 1 writes this panel (`data/sim_provenance.json` records it).
7 categories with 38 coefficients (brand intercepts, price
and promotion sensitivities), 48 quarters, the last 4 held
out; 512,204 purchases, 512.2 per household on average
(min 10, max 3061), against
509.2 per household in the real panel.

- **Occasions.** Household *i*'s purchases in category *c* in quarter *t* are Poisson with mean
  m_c A_i g_ic s_it / mu trend_t. m_c is the category's purchases per household per quarter in the real
  panel. A_i is the household's shopping level, Gamma with mean 1 and shape
  2.31, shared by all categories. g_ic is its taste for
  the category, Gamma with mean 1 and a shape per category. s_it is 1 if the household shops at all in quarter
  *t*: a two-state Markov chain whose long-run share of active quarters is the household's own draw from a
  Beta with mean mu = 0.85 and concentration
  6.2, with lag-1 autocorrelation
  0.68, so idle quarters come in runs and some
  households are idle much more often than others. trend_t changes volume by
  -0.015 per quarter on the log scale, the slope in
  the real panel. The shapes, mu, the concentration and the autocorrelation are fitted so that the summaries in
  the second table below match the real panel's (`calibrate_categories.py`, `data/category_calibration.json`,
  `household_activity`).
- **Prices and promotions.** Each brand-occasion cell is on promotion with the category's promotion
  frequency. The log price combines a brand offset, a quarter movement shared by the category's brands, each
  brand's own quarter movement (both AR(1) over quarters) and occasion noise, less a cut proportional to the
  promoted share. The four parts are weighted to the category's variance shares and quarter persistences in the
  real panel (`price_variance_shares`, `price_quarter_persistence` in `data/category_calibration.json`), and the
  sum is shifted and scaled to the category's pooled mean and SD. The promotion depth and the promoted-share
  distribution are fixed constants (`data/sim_provenance.json`, `fixed_design_constants`).
- **Choices.** `beta_it = alpha_i + sum_l softplus(w_il) f_l(t)` (`hdf/model.py`, `mcdh_global`), with the
  factor paths f_l the posterior means of the paper's HDF chain and each household's (alpha_i, w_i) a
  posterior mean resampled with replacement, plus Gaussian noise with standard deviation
  0.25 times the parameter's cross-household SD. Choices are Gumbel-max logit draws
  (`hdf.sim.get_choices`). Seeds: `SIM_SEED` 20261103 for the panel, `PARAMS_SEED`
  20261103 for the resampling.

Real against synthetic, by category (`data/category_calibration.json`, `data/sim_provenance.json`):

| Category | Brands | Purchases per household-quarter (real / synthetic) | Coefficient of variation of household totals (real / synthetic) | Log price mean (real / synthetic) | Log price SD (real / synthetic) | Promotion frequency (real / synthetic) |
|---|---|---|---|---|---|---|
| Coffee | 4 | 0.76 / 0.80 | 1.39 / 1.37 | 1.46 / 1.46 | 0.33 / 0.33 | 0.43 / 0.43 |
| Paper towels | 4 | 0.76 / 0.72 | 1.54 / 1.33 | 0.70 / 0.70 | 0.31 / 0.31 | 0.37 / 0.37 |
| Soda | 6 | 3.96 / 3.99 | 1.03 / 0.99 | 1.47 / 1.47 | 0.28 / 0.28 | 0.77 / 0.77 |
| Toilet paper | 5 | 1.11 / 1.09 | 1.16 / 1.10 | -0.55 / -0.55 | 0.30 / 0.30 | 0.42 / 0.42 |
| Cereal | 6 | 3.36 / 3.41 | 0.99 / 0.96 | 1.15 / 1.15 | 0.23 / 0.23 | 0.63 / 0.63 |
| Mustard | 3 | 0.22 / 0.21 | 1.22 / 1.21 | 0.66 / 0.66 | 0.30 / 0.30 | 0.30 / 0.30 |
| Ketchup | 3 | 0.43 / 0.45 | 1.04 / 1.01 | -0.07 / -0.07 | 0.29 / 0.29 | 0.40 / 0.40 |

Purchase activity, real against synthetic (`data/sim_provenance.json`, `household_activity/moments`):

| Summary | Real panel | Synthetic panel |
|---|---|---|
| SD across households of log(1 + purchases) | 0.84 | 0.82 |
| Correlation across categories of log(1 + a household's purchases), mean over pairs of categories | 0.42 | 0.40 |
| Share of quarters with a purchase, mean over households | 0.83 | 0.84 |
| Share of quarters with a purchase, SD across households | 0.18 | 0.17 |
| Buying in a quarter, lag-1 autocorrelation within households | 0.55 | 0.56 |

## How recovery is judged

`check_recovery.py` computes the posterior summaries from the chains and writes every number to
`recovery_metrics.json`:

- **Factors** (`factor_recovery`): each true factor is matched to an estimated one by the permutation and
  sign that maximise the summed correlation of the posterior means with the truth; then the correlation, the
  RMSE after the best affine map onto the truth (scale is shared with the loadings, so only the shape is
  identified), the coverage of the true path by the mapped 95% band, and the R² of each true factor on all
  estimated ones.
- **Coefficients** (`beta_recovery`): every household-coefficient-quarter `beta_it`, posterior mean against
  truth: correlation, RMSE and 95%-interval coverage, overall and by type, for HDF, GPDH and CML (CML is
  static, so its error includes the dynamics it cannot represent).
- **Loading correlation** (`loading_correlation_recovery`): the posterior mean of Lambda_omega against the
  realised correlation of the generating households' loadings.
- **Holdout accuracy** (`holdout_accuracy`): the three models on the held-out quarters, next to the accuracy of
  the true coefficients, the ceiling the logit noise leaves.

**Results at the paper's settings** (`outputs/recovery_metrics.json`): holdout accuracy HDF
0.646, GPDH 0.636, CML 0.592;
true coefficients 0.674. Each model is a single chain, as in the
paper, so a refit on other hardware can settle on a somewhat different posterior. Factor correlations after
alignment 0.999, 0.947, 0.989, 0.994; the R² of each true factor on all estimated ones is 0.998, 0.998, 0.999, 0.997.
Loading correlation, off-diagonal correlation with the truth 0.846. Coefficients:

| Model | Correlation with the truth | RMSE | 95% interval coverage |
|---|---|---|---|
| HDF | 0.896 | 1.315 | 0.933 |
| GPDH | 0.851 | 1.537 | 0.901 |
| CML | 0.876 | 1.411 | 0.733 |
