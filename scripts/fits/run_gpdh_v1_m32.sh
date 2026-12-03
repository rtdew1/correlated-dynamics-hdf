#!/bin/bash
# gpdh_v1_m32: GPDH
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
python scripts/fit.py --model gpdh --data iri --kernel matern32 --n_warmup 800 --n_samples 200 --seed 0 --test_type fore --n_periods_holdout 4 --name gpdh_v1_m32
