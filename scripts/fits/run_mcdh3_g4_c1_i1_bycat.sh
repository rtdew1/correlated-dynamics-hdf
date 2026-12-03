#!/bin/bash
# mcdh3_g4_c1_i1_bycat: HDF with category and individual factors (4 global, 1 category, 1 individual)
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
python scripts/fit.py --model mcdh_full --data iri --kernel matern32 --n_global_f 4 --n_cat_f 1 --n_ind_f 1 --n_warmup 800 --n_samples 200 --seed 0 --test_type fore --n_periods_holdout 4 --name mcdh3_g4_c1_i1_bycat
