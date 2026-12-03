"""Filesystem layout of the replication package: where the data, the fitted chains and the outputs live.
Every script finds its inputs and writes its outputs through this module, so no other file hard-codes a path.
"""
import glob
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# HDF_DATA_DIR points every script at another data folder: the panel <data dir>/cat.csv (the schema of
# data/README.md) with its lookup tables category_table.csv and <category>_brand_table.csv beside it. Unset, it
# is data/, which holds the licensed IRI panel (not distributed, see data/README.md). The simulated example
# sets it to simulated_example/data.
DATA_DIR = Path(os.environ.get('HDF_DATA_DIR', str(REPO_ROOT / 'data'))).expanduser()
CAT_CSV = DATA_DIR / 'cat.csv'
MACRO_DIR = REPO_ROOT / 'data' / 'macro'   # the public macroeconomic series, whatever the data folder
MACRO_CSV = MACRO_DIR / 'macro_combined.csv'

# HDF_OUTPUTS_DIR redirects every output (the simulated example writes under simulated_example/outputs).
OUTPUTS_DIR = Path(os.environ.get('HDF_OUTPUTS_DIR', str(REPO_ROOT / 'outputs'))).expanduser()
# Chains are large (hundreds of MB to several GB each), so they can be kept on another disk.
CHAINS_DIR = Path(os.environ.get('HDF_CHAINS_DIR', str(OUTPUTS_DIR / 'chains'))).expanduser()

OUTPUT_DIRS = {kind: OUTPUTS_DIR / kind for kind in ('figures', 'tables', 'metrics', 'verification')}
FIGURES_DIR = OUTPUT_DIRS['figures']
TABLES_DIR = OUTPUT_DIRS['tables']
METRICS_DIR = OUTPUT_DIRS['metrics']
VERIFICATION_DIR = OUTPUT_DIRS['verification']


def ensure_output_dirs():
    """Create the output folders if they are missing (idempotent)."""
    for d in OUTPUT_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)


def output_path(kind, name):
    """Path of an output file of the given kind ('figures', 'tables', 'metrics', 'verification')."""
    d = OUTPUT_DIRS[kind]
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def figure_path(name):
    return output_path('figures', name)


def table_path(name):
    return output_path('tables', name)


def metrics_path(name):
    return output_path('metrics', name)


def chain_path(fit_id, chains_dir=None):
    """The chain for a fit id from scripts/fits/fits.json.

    scripts/fit.py writes <CHAINS_DIR>/<fit_id>-<timestamp>.nc; a chain renamed to <fit_id>.nc is
    found too. When several timestamped chains exist the newest name wins, as in the original scripts.
    """
    d = Path(chains_dir).expanduser() if chains_dir else CHAINS_DIR
    exact = d / f'{fit_id}.nc'
    if exact.exists():
        return exact
    matches = sorted(glob.glob(str(d / f'{fit_id}-*.nc')))
    if not matches:
        raise FileNotFoundError(
            f'no chain for fit {fit_id!r} in {d} (expected {fit_id}.nc or {fit_id}-<timestamp>.nc); '
            f'fit it with scripts/fits/run_{fit_id}.sh or set HDF_CHAINS_DIR')
    return Path(matches[-1])


ensure_output_dirs()
