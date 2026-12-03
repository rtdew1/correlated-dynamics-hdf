"""Shared loader for the exhibits built on the three main posteriors (HDF, GPDH, CML) and the data.

What it builds. `setup()` returns a dict of 30 entries (plus `_fit_ids` when it was built here):
  hdf_beta_draws, gpdh_beta_draws, cml_beta_draws   (draws, 38 parameters, 3292 people, 48 quarters)
  hdf_lf_draws (draws, 4, 48); gpdh_mu_draws (draws, 38, 48)
  data, n_brands_per_cat, the train/test split (period < 44 is training) and the name/index helpers
  (category_nice_names, brand_par_names, price_idx, promo_idx, ...).
The betas are reconstructed deterministically from each chain (GP Cholesky factors times the stored
standard-normal draws), so the cache is a pure function of the three chain files and data/cat.csv.

Where it looks.
  chains   hdf.paths.chain_path(<fit id>, chains_dir); fit ids default to the v1 fits
           hdf_v1_f4_m32 / gpdh_v1_m32 / cml_v1 (DEFAULT_FITS) and can be overridden per call.
  cache    $HDF_CACHE if set, else <chains dir>/setup_data.pkl (hdf.paths.CHAINS_DIR by default).
           The cache is about 30 GB and loads in a few seconds; rebuilding it from the chains takes
           tens of minutes and most of the memory a 64 GB machine has.

Rebuilding. `setup(use_pickle=False)` (or a missing cache) rebuilds from the chains and writes the
cache. From the command line:
    python scripts/exhibits/_lib_targeting.py --rebuild                 # full rebuild, writes the cache
    python scripts/exhibits/_lib_targeting.py --check --max-draws 3     # rebuild 3 draws, compare to cache
`--check` reconstructs the first few posterior draws of each model from the chains and compares them
with the same draws in the existing cache; it writes nothing.

Exhibit scripts add the shared command-line options with add_fit_args(parser) and load with
setup_from_args(args).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import numpy as np
import pandas as pd
import random
import os
import pickle
import time

from hdf import data_processing
from hdf import analysis

DEFAULT_FITS = {'hdf': 'hdf_v1_f4_m32', 'gpdh': 'gpdh_v1_m32', 'cml': 'cml_v1'}
CACHE_NAME = 'setup_data.pkl'
HDF_KERNEL, HDF_JITTER = 'matern32', 1e-6     # GP kernel and diagonal jitter of the reconstruction
GPDH_KERNEL, GPDH_JITTER = 'matern32', 1e-4    # the GPDH kernels are borderline non-PD at 1e-6
N_PERIODS = 48
TRAIN_PERIODS = 44                             # periods 0-43 train, 44-47 holdout
INIT_SEED = 0                                  # initialize(); nothing downstream is random


def initialize(seed=INIT_SEED):
    np.random.seed(seed)
    random.seed(seed)


def cache_path(pickle_path=None, chains_dir=None):
    """The cache file: an explicit path, else $HDF_CACHE, else <chains dir>/setup_data.pkl."""
    if pickle_path:
        return str(pickle_path)
    env = os.environ.get('HDF_CACHE')
    if env:
        return os.path.expanduser(env)
    d = os.path.expanduser(str(chains_dir)) if chains_dir else str(paths.CHAINS_DIR)
    return os.path.join(d, CACHE_NAME)


def _open_stacked(fit_id, chains_dir, stack_dim, max_draws):
    from hdf.util import load_chain   # reads the chain with (chain, draw) stacked, under arviz 0.x and 1.x
    path = str(paths.chain_path(fit_id, chains_dir))
    res = load_chain(path, sample_dim=stack_dim)
    if max_draws is not None:
        res.posterior = res.posterior.isel({stack_dim: slice(0, int(max_draws))})
    return res, path


def load_mcdh_results(dir=None, fit_id=DEFAULT_FITS['hdf'], max_draws=None):
    """HDF latent factors (draws, 4, 48) and betas (draws, 38, 3292, 48)."""
    hdf_az_res, _ = _open_stacked(fit_id, dir, 'samples', max_draws)
    hdf_lf_draws, hdf_beta_draws = analysis.infer_deterministics_mcdh_global(
        az_res=hdf_az_res, kernel=HDF_KERNEL, jitter=HDF_JITTER, constmf=True)
    return hdf_lf_draws, hdf_beta_draws


def load_gpdh_results(dir=None, fit_id=DEFAULT_FITS['gpdh'], max_draws=None):
    """GPDH population means (draws, 38, 48) and betas (draws, 38, 3292, 48)."""
    gpdh_az_res, _ = _open_stacked(fit_id, dir, 'draws', max_draws)
    gpdh_mu_draws, gpdh_beta_draws = analysis.infer_deterministics_gpdh(
        gpdh_az_res, kernel=GPDH_KERNEL, jitter=GPDH_JITTER)
    gpdh_beta_draws = gpdh_beta_draws.transpose(0, 1, 3, 2)
    return gpdh_mu_draws, gpdh_beta_draws


def load_cml_results(dir=None, fit_id=DEFAULT_FITS['cml'], max_draws=None):
    """CML betas, constant over time, broadcast to (draws, 38, 3292, 48)."""
    cml_az_res, _ = _open_stacked(fit_id, dir, 'draws', max_draws)
    cml_beta_draws = np.repeat(cml_az_res.posterior['betas'].to_numpy()[:, :, :, np.newaxis],
                               N_PERIODS, axis=3)
    return cml_beta_draws.transpose(2, 1, 0, 3)


def process_data():
    """The processed data, its training/holdout split, and the category / parameter name helpers."""
    data, n_brands_per_cat = data_processing.process(str(paths.CAT_CSV))
    train_mask = data['period'] < TRAIN_PERIODS
    X_train, id_train, cat_train, period_train, y_train = tuple([arr[train_mask] for arr in data.values()])
    X_test, id_test, cat_test, period_test, y_test = tuple([arr[~train_mask] for arr in data.values()])

    out = {
        "data": data, "n_brands_per_cat": n_brands_per_cat,
        "X_train": X_train, "id_train": id_train, "cat_train": cat_train,
        "period_train": period_train, "y_train": y_train,
        "X_test": X_test, "id_test": id_test, "cat_test": cat_test,
        "period_test": period_test, "y_test": y_test,
    }
    out.update(name_helpers(n_brands_per_cat))
    return out


def name_helpers(n_brands_per_cat):
    """The category / parameter name helpers (category_nice_names ... promo_idx), from the lookup tables."""
    category_nice_names = {0: "Coffee", 1: "Paper Towels", 2: "Soda", 3: "Toilet Paper",
                           4: "Cereal", 5: "Mustard", 6: "Ketchup"}
    n_cats = len(category_nice_names)
    n_feats = 2
    n_brands_per_cat = np.asarray(n_brands_per_cat)

    raw_cat_names = pd.read_csv(paths.DATA_DIR / "category_table.csv")
    cat_brands = {}
    brand_list = []
    for c in raw_cat_names.category:
        # The model's brand index is sub_id - 1 (hdf.data_processing.process_iri drops the composite
        # sub_id 0 and sorts the codes), so names must follow sub_id, not the table's row order:
        # data/soda_brand_table.csv lists PRIVATE LABEL (sub_id 6) third. Sort by sub_id first.
        cat_c = pd.read_csv(paths.DATA_DIR / f"{c}_brand_table.csv")
        cat_c = cat_c.sort_values('sub_id', kind='stable').reset_index(drop=True)
        cat_c = cat_c.drop(0)
        cat_brands[c] = list(cat_c.sub_brand)
        brand_list += [f"{c}_{brand}" for brand in cat_c.sub_brand]

    # which parameters belong to which category: brand intercepts first, then (price, promo) per category
    cat_pars_idx = np.repeat(np.arange(n_cats), n_brands_per_cat - 1)
    cat_pars_idx = np.concatenate([cat_pars_idx, np.repeat(np.arange(n_cats), n_feats)])

    par_names = []
    for c in range(n_cats):
        for b in range(2, n_brands_per_cat[c] + 1):
            par_names.append(f"{category_nice_names[c]} - Brand {b}")
    for c in range(n_cats):
        par_names.append(f"{category_nice_names[c]} - Price")
        par_names.append(f"{category_nice_names[c]} - Promo")
    par_names = np.array(par_names)

    brand_par_names = []
    for c in range(n_cats):
        category = raw_cat_names.category[c]
        for b in range(1, n_brands_per_cat[c]):
            brand = cat_brands[category][b]
            pretty_brand = ' '.join(word.capitalize() for word in brand.split())
            brand_par_names.append(f"{category_nice_names[c]} - {pretty_brand}")
    for c in range(n_cats):
        brand_par_names.append(f"{category_nice_names[c]} - Price")
        brand_par_names.append(f"{category_nice_names[c]} - Promo")
    brand_par_names = np.array(brand_par_names)

    price_idx_bool = np.char.find(brand_par_names.astype(str), 'Price') != -1
    price_idx = np.where(price_idx_bool)[0]
    promo_idx_bool = np.char.find(brand_par_names.astype(str), 'Promo') != -1
    promo_idx = np.where(promo_idx_bool)[0]

    return {
        "category_nice_names": category_nice_names, "n_cats": n_cats, "n_feats": n_feats,
        "raw_cat_names": raw_cat_names, "cat_brands": cat_brands, "brand_list": brand_list,
        "cat_pars_idx": cat_pars_idx, "par_names": par_names, "brand_par_names": brand_par_names,
        "price_idx_bool": price_idx_bool, "price_idx": price_idx,
        "promo_idx_bool": promo_idx_bool, "promo_idx": promo_idx,
    }


def build(chains_dir=None, hdf_fit=DEFAULT_FITS['hdf'], gpdh_fit=DEFAULT_FITS['gpdh'],
          cml_fit=DEFAULT_FITS['cml'], max_draws=None, with_data=True):
    """Reconstruct the cache contents from the chains (no file is read or written besides the inputs)."""
    initialize()
    hdf_lf_draws, hdf_beta_draws = load_mcdh_results(chains_dir, hdf_fit, max_draws)
    gpdh_mu_draws, gpdh_beta_draws = load_gpdh_results(chains_dir, gpdh_fit, max_draws)
    cml_beta_draws = load_cml_results(chains_dir, cml_fit, max_draws)
    out = {
        "hdf_lf_draws": hdf_lf_draws, "hdf_beta_draws": hdf_beta_draws,
        "gpdh_mu_draws": gpdh_mu_draws, "gpdh_beta_draws": gpdh_beta_draws,
        "cml_beta_draws": cml_beta_draws,
    }
    if with_data:
        out.update(process_data())
    out["_fit_ids"] = {'hdf': hdf_fit, 'gpdh': gpdh_fit, 'cml': cml_fit}
    return out


def setup(dir=None, use_pickle=True, pickle_path=None, hdf_fit=DEFAULT_FITS['hdf'],
          gpdh_fit=DEFAULT_FITS['gpdh'], cml_fit=DEFAULT_FITS['cml'], write_pickle=True):
    """Load the cache if it exists (and use_pickle), else rebuild it from the chains and write it.

    dir is the chains directory (default hdf.paths.CHAINS_DIR). A cache written by this module records
    the fit ids it came from; asking for other fit ids than the cache holds is an error rather than a
    silent mismatch. A cache without a `_fit_ids` entry is taken to hold the default (v1) fits.
    """
    path = cache_path(pickle_path, dir)
    wanted = {'hdf': hdf_fit, 'gpdh': gpdh_fit, 'cml': cml_fit}
    if use_pickle and os.path.exists(path):
        with open(path, 'rb') as f:
            sv = pickle.load(f)
        have = sv.get('_fit_ids', dict(DEFAULT_FITS))
        if have != wanted:
            raise ValueError(f'cache {path} holds fits {have}, not {wanted}; rebuild it with '
                             f'use_pickle=False or point HDF_CACHE at another file')
        # A cache may store names built from the brand tables' row order (soda's labels shifted);
        # the names are cheap, so they are always rebuilt from the tables in sub_id order.
        if 'n_brands_per_cat' in sv:
            sv.update(name_helpers(sv['n_brands_per_cat']))
        return sv
    setup_vars = build(dir, hdf_fit, gpdh_fit, cml_fit)
    if write_pickle:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(setup_vars, f, protocol=pickle.HIGHEST_PROTOCOL)
    return setup_vars


def add_fit_args(parser):
    """The command-line options shared by the exhibit scripts that load the cache."""
    parser.add_argument('--hdf-fit', default=DEFAULT_FITS['hdf'], help='HDF fit id (default %(default)s)')
    parser.add_argument('--gpdh-fit', default=DEFAULT_FITS['gpdh'], help='GPDH fit id (default %(default)s)')
    parser.add_argument('--cml-fit', default=DEFAULT_FITS['cml'], help='CML fit id (default %(default)s)')
    parser.add_argument('--chains-dir', default=str(paths.CHAINS_DIR),
                        help='directory holding <fit id>.nc (default hdf.paths.CHAINS_DIR)')
    parser.add_argument('--cache', default=None,
                        help='cache file (default $HDF_CACHE, else <chains dir>/setup_data.pkl)')
    parser.add_argument('--rebuild-cache', action='store_true',
                        help='rebuild the cache from the chains before running (slow, ~30 GB)')
    return parser


def setup_from_args(args):
    return setup(dir=args.chains_dir, use_pickle=not args.rebuild_cache, pickle_path=args.cache,
                 hdf_fit=args.hdf_fit, gpdh_fit=args.gpdh_fit, cml_fit=args.cml_fit)


def check_rebuild(max_draws=3, chains_dir=None, pickle_path=None, hdf_fit=DEFAULT_FITS['hdf'],
                  gpdh_fit=DEFAULT_FITS['gpdh'], cml_fit=DEFAULT_FITS['cml'], with_data=False):
    """Rebuild the first max_draws draws from the chains and compare them with the cache's.

    Every reconstruction is per draw, so the first k rebuilt draws must equal cache[:k] up to
    floating-point noise. Returns a dict of per-array max absolute differences.
    """
    t0 = time.time()
    fresh = build(chains_dir, hdf_fit, gpdh_fit, cml_fit, max_draws=max_draws, with_data=with_data)
    t_build = time.time() - t0
    with open(cache_path(pickle_path, chains_dir), 'rb') as f:
        cached = pickle.load(f)
    if 'n_brands_per_cat' in cached:   # same name refresh as setup(): the cache's names are row-order
        cached.update(name_helpers(cached['n_brands_per_cat']))
    out = {'max_draws': int(max_draws), 'build_s': round(t_build, 1), 'arrays': {}}
    for k in ('hdf_lf_draws', 'hdf_beta_draws', 'gpdh_mu_draws', 'gpdh_beta_draws', 'cml_beta_draws'):
        a, b = np.asarray(fresh[k]), np.asarray(cached[k])[:max_draws]
        out['arrays'][k] = {'shape_rebuilt': list(a.shape), 'shape_cache_full': list(np.shape(cached[k])),
                            'max_abs_diff': float(np.max(np.abs(a - b))) if a.shape == b.shape else None,
                            'max_abs_value': float(np.max(np.abs(b)))}
    if with_data:
        dd = {}
        for k in ('X_train', 'X_test', 'id_train', 'cat_train', 'period_train', 'y_train', 'y_test',
                  'n_brands_per_cat', 'price_idx', 'promo_idx', 'brand_par_names'):
            dd[k] = bool(np.array_equal(np.asarray(fresh[k]), np.asarray(cached[k])))
        out['data_equal'] = dd
    return out


def compute_summary_stats(draws):
    median = np.median(draws, axis=0)
    lower = np.percentile(draws, 2.5, axis=0)
    upper = np.percentile(draws, 97.5, axis=0)
    return median, lower, upper


if __name__ == '__main__':
    import argparse, json
    ap = add_fit_args(argparse.ArgumentParser(description='Rebuild or check the targeting cache.'))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--rebuild', action='store_true', help='rebuild the full cache from the chains and write it')
    g.add_argument('--check', action='store_true', help='rebuild a few draws and compare with the cache')
    ap.add_argument('--max-draws', type=int, default=3, help='draws to rebuild for --check')
    ap.add_argument('--with-data', action='store_true', help='--check also rebuilds and compares the data')
    ap.add_argument('--out', default=None, help='--check: write the comparison JSON here')
    a = ap.parse_args()
    t0 = time.time()
    if a.rebuild:
        setup(dir=a.chains_dir, use_pickle=False, pickle_path=a.cache,
              hdf_fit=a.hdf_fit, gpdh_fit=a.gpdh_fit, cml_fit=a.cml_fit)
        print(f'wrote {cache_path(a.cache, a.chains_dir)}')
    else:
        res = check_rebuild(a.max_draws, a.chains_dir, a.cache, a.hdf_fit, a.gpdh_fit, a.cml_fit,
                            with_data=a.with_data)
        print(json.dumps(res, indent=1))
        if a.out:
            with open(a.out, 'w') as f:
                json.dump(res, f, indent=1)
    print(f'elapsed {time.time() - t0:.1f} s')
