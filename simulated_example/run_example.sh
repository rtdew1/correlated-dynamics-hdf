#!/usr/bin/env bash
# The simulated example, run the way the package is run on any data: simulate a panel into a data folder,
# point the package at it (HDF_DATA_DIR, HDF_OUTPUTS_DIR, HDF_CHAINS_DIR), fit HDF, GPDH and CML with
# scripts/fit.py, compute their holdout metrics with scripts/metrics/compute_holdout_metrics.py, run the
# exhibit scripts, and finally compare the fits with the known truth (check_recovery.py).
# See simulated_example/README.md. Run from anywhere:  bash simulated_example/run_example.sh
#
# Environment:
#   PYTHON=/path/to/python   interpreter (default: python3 on PATH; the tested one is in the README)
#   HDF_WARMUP=... etc.      any single chain setting, overriding the paper's (below)
#   SKIP_FITS=1              no fits: use the chains already in $OUT_DIR/chains
#                            (e.g. chains fit as separate GPU jobs) and the panel in
#                            DATA_DIR, simulated first only if DATA_DIR has none; the fit timings already in
#                            $OUT_DIR/stage_times.tsv are kept
#   DATA_DIR=...             the data folder (default simulated_example/data); never the repository's data/
#   OUT_DIR=...              where outputs go (default simulated_example/outputs)
#   PARALLEL_FITS=1          run the three fits side by side instead of one after another
set -euo pipefail

# ---- Every seed and size of the example, in one place --------------------------------------------------
SIM_SEED=20261103          # prices, promotions, occasions and choices (simulate_panel.py)
PARAMS_SEED=20261103       # resampling and noise of the households (extract_generating_params.py; needs the
                           # paper chain, so it is not rerun here: data/generating_params.npz is its output)
N_HOUSEHOLDS=1000
FIT_SEED_HDF=0             # NUTS seeds (scripts/fit.py --seed), as in the paper's fits
FIT_SEED_GPDH=0
FIT_SEED_CML=0
N_GLOBAL_F=4
KERNEL=matern32
N_HOLDOUT=4                # last 4 quarters held out, as in the paper
# Chain lengths: 800 warmup, 200 samples, NUTS tree depth 10, as in the paper's fits.
D_HDF=(800 200 10); D_GPDH=(800 200 10); D_CML=(800 200 10)
HDF_WARMUP=${HDF_WARMUP:-${D_HDF[0]}};   HDF_SAMPLES=${HDF_SAMPLES:-${D_HDF[1]}};   HDF_TREE_DEPTH=${HDF_TREE_DEPTH:-${D_HDF[2]}}
GPDH_WARMUP=${GPDH_WARMUP:-${D_GPDH[0]}}; GPDH_SAMPLES=${GPDH_SAMPLES:-${D_GPDH[1]}}; GPDH_TREE_DEPTH=${GPDH_TREE_DEPTH:-${D_GPDH[2]}}
CML_WARMUP=${CML_WARMUP:-${D_CML[0]}};   CML_SAMPLES=${CML_SAMPLES:-${D_CML[1]}};   CML_TREE_DEPTH=${CML_TREE_DEPTH:-${D_CML[2]}}
FIT_HDF=sim_hdf_f4; FIT_GPDH=sim_gpdh; FIT_CML=sim_cml
# ----------------------------------------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
cd "$REPO"
PY="${PYTHON:-python3}"
PARALLEL_FITS="${PARALLEL_FITS:-0}"
SKIP_FITS="${SKIP_FITS:-0}"

# The three settings every script reads through hdf/paths.py
DATA="${DATA_DIR:-$HERE/data}"
mkdir -p "$DATA"
DATA="$(cd "$DATA" && pwd)"
[ "$DATA" != "$REPO/data" ] || { echo "DATA_DIR must not be the repository's data/ (the real panel's folder)" >&2; exit 1; }
OUT="${OUT_DIR:-$HERE/outputs}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export HDF_DATA_DIR="$DATA"             # the panel cat.csv and its lookup tables
export HDF_OUTPUTS_DIR="$OUT"           # figures/, tables/, metrics/
export HDF_CHAINS_DIR="$OUT/chains"     # fitted chains
# hdf.util.maternk builds kernels through jax, in float32 unless x64 is on; reconstructing the GPDH
# coefficients then can fail Cholesky (scripts/metrics/compute_full_metrics.py notes the same for mcdh_full).
# The fits switch x64 on themselves.
export JAX_ENABLE_X64=1
mkdir -p "$OUT/chains" "$OUT/logs" "$OUT/figures" "$OUT/tables" "$OUT/metrics"

# Stage timings. With SKIP_FITS=1 the simulation and fit rows of the run that made the chains are kept.
TIMES="$OUT/stage_times.tsv"
if [ "$SKIP_FITS" = "1" ] && [ -f "$TIMES" ]; then
    grep -E '^(simulate|fit_[a-z0-9]+|fits_wall)'$'\t' "$TIMES" > "$TIMES.tmp" || true
    mv "$TIMES.tmp" "$TIMES"
else
    : > "$TIMES"
fi
cat > "$OUT/run_settings.json" <<EOF
{"sim_seed": $SIM_SEED, "params_seed": $PARAMS_SEED, "n_households": $N_HOUSEHOLDS, "n_global_f": $N_GLOBAL_F,
 "kernel": "$KERNEL", "n_periods_holdout": $N_HOLDOUT, "skip_fits": $SKIP_FITS,
 "hdf": {"seed": $FIT_SEED_HDF, "n_warmup": $HDF_WARMUP, "n_samples": $HDF_SAMPLES, "max_tree_depth": $HDF_TREE_DEPTH},
 "gpdh": {"seed": $FIT_SEED_GPDH, "n_warmup": $GPDH_WARMUP, "n_samples": $GPDH_SAMPLES, "max_tree_depth": $GPDH_TREE_DEPTH},
 "cml": {"seed": $FIT_SEED_CML, "n_warmup": $CML_WARMUP, "n_samples": $CML_SAMPLES, "max_tree_depth": $CML_TREE_DEPTH}}
EOF

stage() {   # stage NAME CMD ...: run CMD, log it to $OUT/logs/NAME.log, record start and end times
    local name="$1"; shift
    local start; start=$(date +%s)
    echo "[$(date +%H:%M:%S)] $name" >&2
    "$@" > "$OUT/logs/$name.log" 2>&1 || { echo "stage $name failed; see $OUT/logs/$name.log" >&2; tail -20 "$OUT/logs/$name.log" >&2; return 1; }
    printf '%s\t%s\t%s\n' "$name" "$start" "$(date +%s)" >> "$TIMES"
}

if [ "$SKIP_FITS" != "1" ] || [ ! -f "$DATA/cat.csv" ]; then
    # 1. Simulate the panel into the data folder (from data/category_calibration.json and data/generating_params.npz).
    #    The panel is not shipped; with the seed above, simulate_panel.py writes the same file on every run.
    stage simulate "$PY" "$HERE/simulate_panel.py" --seed "$SIM_SEED" --n-households "$N_HOUSEHOLDS" --out-dir "$DATA"
fi

if [ "$SKIP_FITS" != "1" ]; then
    # 2. Fit. scripts/fit.py reads $HDF_DATA_DIR/cat.csv and writes $HDF_CHAINS_DIR/<name>-<timestamp>.nc; the
    #    newest chain of each name is used downstream.
    fit_hdf()  { "$PY" scripts/fit.py --model mcdh_global --kernel "$KERNEL" --n_global_f "$N_GLOBAL_F" \
                   --n_warmup "$HDF_WARMUP" --n_samples "$HDF_SAMPLES" --max_tree_depth "$HDF_TREE_DEPTH" \
                   --test_type fore --n_periods_holdout "$N_HOLDOUT" --seed "$FIT_SEED_HDF" --name "$FIT_HDF"; }
    fit_gpdh() { "$PY" scripts/fit.py --model gpdh --kernel "$KERNEL" \
                   --n_warmup "$GPDH_WARMUP" --n_samples "$GPDH_SAMPLES" --max_tree_depth "$GPDH_TREE_DEPTH" \
                   --test_type fore --n_periods_holdout "$N_HOLDOUT" --seed "$FIT_SEED_GPDH" --name "$FIT_GPDH"; }
    fit_cml()  { "$PY" scripts/fit.py --model mixed_logit \
                   --n_warmup "$CML_WARMUP" --n_samples "$CML_SAMPLES" --max_tree_depth "$CML_TREE_DEPTH" \
                   --test_type fore --n_periods_holdout "$N_HOLDOUT" --seed "$FIT_SEED_CML" --name "$FIT_CML"; }
    # One after another by default: each JAX process spreads over every core, and on the tested machine three
    # side by side ran each fit 3-5 times slower than alone, which more than cancels the parallelism.
    fits_start=$(date +%s)
    if [ "$PARALLEL_FITS" = "1" ]; then
        stage fit_hdf fit_hdf & p1=$!
        stage fit_gpdh fit_gpdh & p2=$!
        stage fit_cml fit_cml & p3=$!
        rc=0
        wait $p1 || rc=1
        wait $p2 || rc=1
        wait $p3 || rc=1
        [ "$rc" = 0 ] || { echo "a fit failed; see $OUT/logs/" >&2; exit 1; }
    else
        stage fit_hdf fit_hdf
        stage fit_gpdh fit_gpdh
        stage fit_cml fit_cml
    fi
    printf '%s\t%s\t%s\n' fits_wall "$fits_start" "$(date +%s)" >> "$TIMES"
fi

# 3. Holdout metrics -> $OUT/metrics/holdout_metrics_<fit>.json. The fits are not in scripts/fits/fits.json, so
#    each is named by its chain (newest match), model and kernel. Paths inside the repository are passed
#    relative to it, so the JSONs record no machine path.
relpath() { case "$1" in "$REPO"/*) echo "${1#"$REPO"/}" ;; *) echo "$1" ;; esac; }
CH="$(relpath "$OUT/chains")"; MD="$(relpath "$OUT/metrics")"
M=scripts/metrics/compute_holdout_metrics.py
stage metrics_hdf "$PY" $M --model mcdh_global --kernel "$KERNEL" --n_periods_holdout "$N_HOLDOUT" \
    --nc "$CH/$FIT_HDF-*.nc" --out "$MD/holdout_metrics_$FIT_HDF.json"
stage metrics_gpdh "$PY" $M --model gpdh --kernel "$KERNEL" --n_periods_holdout "$N_HOLDOUT" \
    --nc "$CH/$FIT_GPDH-*.nc" --out "$MD/holdout_metrics_$FIT_GPDH.json"
stage metrics_cml "$PY" $M --model mixed_logit --n_periods_holdout "$N_HOLDOUT" \
    --nc "$CH/$FIT_CML-*.nc" --out "$MD/holdout_metrics_$FIT_CML.json"

# 4. Exhibits: the repository's exhibit scripts on the simulated fits
E=scripts/exhibits
FIG08_IDS=$("$PY" -c "import json,sys; print(*json.load(open(sys.argv[1]))['fig08_case_study_ids'])" "$DATA/sim_provenance.json")
stage tab02 "$PY" $E/tab02_performance_by_category.py --models HDF="$FIT_HDF" CML="$FIT_CML" GPDH="$FIT_GPDH"
stage fig03 "$PY" $E/fig03_four_factors.py --fit-id "$FIT_HDF"
stage fig04 "$PY" $E/fig04_price_promo_heatmap.py --fit-id "$FIT_HDF"
stage fig07 "$PY" $E/fig07_avg_elasticity_across_models.py --hdf-fit "$FIT_HDF" --gpdh-fit "$FIT_GPDH" --cml-fit "$FIT_CML" --kernel "$KERNEL"
# shellcheck disable=SC2086
stage fig08 "$PY" $E/fig08_ind_elasticity_across_models.py --hdf-fit "$FIT_HDF" --gpdh-fit "$FIT_GPDH" --cml-fit "$FIT_CML" --kernel "$KERNEL" --ids $FIG08_IDS
stage fig16 "$PY" $E/fig16_full_correlation_matrix.py --fit-id "$FIT_HDF"
stage tab03 "$PY" $E/tab03_avg_brand_correlations.py --fit-id "$FIT_HDF"
stage tab12 "$PY" $E/tab12_correlation_tables.py --fit-id "$FIT_HDF"
stage lambda_block_means "$PY" $E/input_lambda_block_means.py --fit-id "$FIT_HDF"
stage tab08 "$PY" $E/tab08_data_summary.py
stage fig15 "$PY" $E/fig15_accuracy_diff_by_obs.py --hdf-fit "$FIT_HDF" --gpdh-fit "$FIT_GPDH" --kernel "$KERNEL"
stage fig17 "$PY" $E/fig17_category_price_elasticity.py --hdf-fit "$FIT_HDF" --kernel "$KERNEL"
stage tab15 "$PY" $E/tab15_reasonable_elasticities.py --hdf-fit "$FIT_HDF" --gpdh-fit "$FIT_GPDH" \
    --cml-fit "$FIT_CML" --chains-dir "$OUT/chains" --cache "$OUT/chains/setup_data_sim.pkl" --rebuild-cache

# 5. The one step specific to a simulation: recovery of the known truth (reads the stage times above)
stage recovery "$PY" "$HERE/check_recovery.py" --kernel "$KERNEL" --n_periods_holdout "$N_HOLDOUT"
cat "$OUT/logs/recovery.log"
