#!/bin/bash
# me_all3_latent_1: HDF with observed factors (CPI, employment and interest rate; 1 latent factor)
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
python scripts/fit.py --model mcdh_me --data me --kernel matern32 --n_global_f 1 --macro_names avg_cpi_urban avg_employment avg_interest_rate --macro_csv data/macro/macro_combined.csv --standardize_macro --n_warmup 800 --n_samples 200 --seed 0 --test_type fore --n_periods_holdout 4 --name me_all3_latent_1
