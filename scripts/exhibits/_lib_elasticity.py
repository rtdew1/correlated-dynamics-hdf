"""Shared helpers for the elasticity and accuracy exhibits (Figures 7, 8, 15 and 17).

What it provides:
  * add_common_args(): --hdf-fit / --gpdh-fit / --cml-fit (default: the v1 fit ids), --chains-dir,
    --from-chains, --n-draws, --kernel.
  * load_inputs(): the processed IRI panel plus the reconstructed beta draws of the requested models,
    each as an array (draws, parameters, people, periods). For the v1 fit ids it reads the cache
    <chains-dir>/setup_data.pkl written by _lib_targeting.setup() (loads in about 5 s); for any other
    fit id, with --from-chains, or when the cache is absent, it rebuilds the draws from the chains
    exactly as _lib_targeting does (the same deterministic reconstructions and jitters).
    Rebuilding never writes the cache.
  * category_elasticity_mean(): posterior-mean own-price elasticity of every observation in a
    category, i.e. hdf.analysis.compute_category_elasticity(..., return_draws=True).mean(0),
    computed over chunks of draws so the per-draw arrays never all sit in memory at once.
  * write_json(): writes a dict of arrays to outputs/metrics.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # so `import _lib_targeting` works from any cwd
import json
import pickle
import time
from pathlib import Path

import os
import numpy as np

from hdf import paths
from hdf import analysis
from hdf.util import load_chain   # reads the chain with (chain, draw) stacked, under arviz 0.x and 1.x

DEFAULT_FITS = {'hdf': 'hdf_v1_f4_m32', 'gpdh': 'gpdh_v1_m32', 'cml': 'cml_v1'}
CACHE_NAME = 'setup_data.pkl'      # written by _lib_targeting.setup() from the three v1 chains
HDF_JITTER = 1e-6                  # as in _lib_targeting
GPDH_JITTER = 1e-4                 # the v1 GPDH kernels are borderline non-PD at 1e-6
PRICE_IDX = 0                      # feature 0 of X is price, feature 1 is promotion
DRAW_CHUNK = 25                    # draws per elasticity chunk (soda: ~2 GB of temporaries per chunk)


def add_common_args(parser, models=('hdf', 'gpdh', 'cml')):
    for m in models:
        parser.add_argument(f'--{m}-fit', default=DEFAULT_FITS[m],
                            help=f'fit id of the {m.upper()} chain (default {DEFAULT_FITS[m]})')
    parser.add_argument('--chains-dir', default=None,
                        help='folder holding the chains and setup_data.pkl (default: hdf.paths.CHAINS_DIR)')
    parser.add_argument('--from-chains', action='store_true',
                        help='ignore setup_data.pkl and reconstruct the draws from the chains')
    parser.add_argument('--n-draws', type=int, default=None,
                        help='use N evenly spaced posterior draws instead of all of them (faster, approximate)')
    parser.add_argument('--kernel', default='matern32',
                        help='GP kernel of the HDF and GPDH fits, for the reconstruction from chains (default matern32)')
    return parser


def _load_hdf(fit_id, chains_dir, kernel):
    res = load_chain(paths.chain_path(fit_id, chains_dir), sample_dim='samples')
    lf, beta = analysis.infer_deterministics_mcdh_global(az_res=res, kernel=kernel, jitter=HDF_JITTER, constmf=True)
    return np.asarray(beta)                                   # (draws, pars, people, periods)


def _load_gpdh(fit_id, chains_dir, kernel):
    res = load_chain(paths.chain_path(fit_id, chains_dir), sample_dim='draws')
    mu, beta = analysis.infer_deterministics_gpdh(res, kernel=kernel, jitter=GPDH_JITTER)
    return np.asarray(beta).transpose(0, 1, 3, 2)            # (draws, pars, periods, people) -> (draws, pars, people, periods)


def _load_cml(fit_id, chains_dir, n_periods):
    res = load_chain(paths.chain_path(fit_id, chains_dir), sample_dim='draws')
    betas = res.posterior['betas'].to_numpy()                 # (people, pars, draws): static coefficients
    beta = np.repeat(betas[:, :, :, np.newaxis], n_periods, axis=3)
    return beta.transpose(2, 1, 0, 3)                         # (draws, pars, people, periods)


def load_inputs(args, models):
    """Data plus '<model>_beta_draws' for each requested model; returns (inputs, description of the source)."""
    t0 = time.time()
    chains_dir = Path(args.chains_dir).expanduser() if args.chains_dir else paths.CHAINS_DIR
    cache = Path(os.path.expanduser(os.environ['HDF_CACHE'])) if os.environ.get('HDF_CACHE') else chains_dir / CACHE_NAME   # $HDF_CACHE wins, as in _lib_targeting.cache_path
    defaults = all(getattr(args, f'{m}_fit') == DEFAULT_FITS[m] for m in models)
    if defaults and not args.from_chains and cache.exists():
        with open(cache, 'rb') as f:
            inputs = pickle.load(f)
        source = f'cache {CACHE_NAME} (v1 chains)'
    else:
        import _lib_targeting
        inputs = _lib_targeting.process_data()
        n_periods = int(inputs['data']['period'].max()) + 1
        for m in models:
            fit_id = getattr(args, f'{m}_fit')
            print(f'reconstructing {m} draws from chain {fit_id} ...', flush=True)
            if m == 'hdf':
                inputs['hdf_beta_draws'] = _load_hdf(fit_id, chains_dir, args.kernel)
            elif m == 'gpdh':
                inputs['gpdh_beta_draws'] = _load_gpdh(fit_id, chains_dir, args.kernel)
            elif m == 'cml':
                inputs['cml_beta_draws'] = _load_cml(fit_id, chains_dir, n_periods)
        source = 'chains ' + ', '.join(getattr(args, f'{m}_fit') for m in models)
    if args.n_draws is not None:
        for m in models:
            b = inputs[f'{m}_beta_draws']
            keep = np.unique(np.round(np.linspace(0, b.shape[0] - 1, args.n_draws)).astype(int))
            inputs[f'{m}_beta_draws'] = b[keep]
        source += f', thinned to {args.n_draws} draws'
    print(f'inputs loaded from {source} in {time.time() - t0:.1f} s', flush=True)
    return inputs, source


def category_elasticity_mean(cat, beta_draws, inputs, chunk=DRAW_CHUNK):
    """Posterior-mean own-price elasticity, (n_obs in category, n_brands in category).

    Same quantity as analysis.compute_category_elasticity(..., return_draws=True).mean(0): for each
    observation and brand, beta_price * price * (1 - choice probability), averaged over draws.
    """
    n = beta_draws.shape[0]
    total = None
    for s in range(0, n, chunk):
        e = analysis.compute_category_elasticity(
            cat=cat, price_idx=PRICE_IDX, n_cats=inputs['n_cats'], n_brands_per_cat=inputs['n_brands_per_cat'],
            data=inputs['data'], beta_draws=beta_draws[s:s + chunk], return_draws=True)
        part = e.sum(0)
        total = part if total is None else total + part
        del e
    return total / n


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def write_json(name, obj):
    path = paths.metrics_path(name)
    with open(path, 'w') as f:
        json.dump(_jsonable(obj), f, indent=1)
    return path


def rel(path):
    """Path relative to the repository root, for printing and for the JSON records; the file name alone for a
    path outside the repository (outputs redirected with HDF_OUTPUTS_DIR)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(paths.REPO_ROOT.resolve()))
    except ValueError:
        return p.name
