#!/bin/bash
# cml_v1: CML
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
python scripts/fit.py --model mixed_logit --data iri --n_warmup 800 --n_samples 200 --seed 0 --test_type fore --n_periods_holdout 4 --name cml_v1
