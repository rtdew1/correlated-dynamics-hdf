#!/bin/bash
# hdf_m12_dfa: HDF-AR(1)
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
python scripts/fit.py --model mcdh_global --data iri --kernel matern12 --n_global_f 4 --n_warmup 800 --n_samples 200 --seed 0 --test_type fore --n_periods_holdout 4 --name hdf_m12_dfa
