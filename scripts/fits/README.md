# Model fits

`fits.json` is the registry of every fit the paper needs, one entry per fit: the model and its settings,
the exact arguments to `scripts/fit.py` (`command`), the chain it writes, which chain family the paper's own
chain came from, and the exhibits it feeds. `run_<id>.sh` runs one entry's command from anywhere, with
`HDF_CHAINS_DIR` pointed at `outputs/chains`. Run it on a machine with a GPU (`environment/README.md`),
directly or as a batch job.

## What the registry holds

Every fit in `fits.json` feeds at least one figure, table or quoted number. The NF benchmark (`nf1_donnelly`)
was fit with external code (Donnelly et al. 2021) and has no script here. The factor-count comparison and the
robustness fits mentioned in the paper's text are not part of the package.

Chain families: `v1_2024` are the January 2024 HDF, GPDH and CML chains behind most of the main text;
`paper_2026` are the paper's 2026 fits (the HDF twin, AR(1) and RW kernels, the observed-factor fits and the
identification simulation); `refit_2026` are the 2026 refits behind Table 5's lower rows (four `_bycat` fits with category factors and
three with individual factors only); `unknown` is the NF benchmark.

## Run order

The fits are independent of each other, so they can run in any order or all at once. Start with the three
v1 fits (`hdf_v1_f4_m32`, `gpdh_v1_m32`, `cml_v1`), which feed most of the main text, then the HDF variants
(`hdf_m32_twin`, `hdf_m12_dfa`, `hdf_rw_dfa`), the observed-factor fits (`me_*`), and the combined-factor
grid (`mcdh3_*`). The identification simulation is two GPU jobs (`sim_big_constrained`,
`sim_big_unconstrained`). After the chains exist, run `scripts/metrics/` and then `scripts/exhibits/`.

## Cost

On one NVIDIA GPU with 45 GB of memory, under the package environment, the 19 IRI fits
took 0.41 to 2.48 hours each (median
1.96; the longest is GPDH) and the two identification-simulation fits
0.45 and 0.48 hours,
36.88 GPU-hours in all. Each entry's `sizing` records its measured wall time. The fits
were not timed on a CPU under this environment. `scripts/fit.py` writes `outputs/chains/<id>-<timestamp>.nc`
(or under `$HDF_CHAINS_DIR`), and `hdf.paths.chain_path(<id>)` finds it, or a chain renamed to `<id>.nc`.
