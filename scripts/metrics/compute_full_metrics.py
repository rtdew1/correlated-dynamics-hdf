"""Holdout accuracy, precision and recall for an mcdh_full fit (HDF with global, category and individual factors).

Feeds Table 5 (tab:combined_factors_performance, Web Appendix B; scripts/exhibits/tab05_combined_factors.py):
one run per lower-panel row, fits mcdh3_g4_c1_i0_bycat, mcdh3_g4_c2_i0_bycat, mcdh3_g4_c3_i0_bycat,
mcdh3_g4_c0_i1, mcdh3_g4_c0_i2, mcdh3_g4_c0_i3, mcdh3_g4_c1_i1_bycat in scripts/fits/fits.json.
Output: outputs/metrics/full_metrics_<fit_id>.json,
with the same layout as compute_dfa_metrics.py ({overall: {acc, prec, rec}, by_cat: {...}}).

Procedure (as compute_dfa_metrics.py does for mcdh_global): process data/cat.csv, hold out the last
--n_periods_holdout quarters (the 'fore' split of scripts/fit.py), reconstruct the person-period
coefficients for every posterior draw with hdf.analysis.infer_deterministics_mcdh_full, predict each holdout
purchase as the argmax of the posterior-mean choice probability (hdf.analysis.pred), and score with
hdf.analysis.get_metrics (accuracy; macro precision and recall).

Inputs: the chain (--fit <id> resolved by hdf.paths.chain_path, or --nc PATH), data/cat.csv. The factor counts
and kernel come from the fit's entry in scripts/fits/fits.json, or from --n_global_f/--n_cat_f/--n_ind_f/--kernel.
--n_people must match the fit's --n_people (only for small test fits; the paper's fits use everyone).
Category factors load by parameter (hdf.model.cat_param_index).

Run: PYTHONPATH=. python scripts/metrics/compute_full_metrics.py --fit mcdh3_g4_c1_i0_bycat
     PYTHONPATH=. python scripts/metrics/compute_full_metrics.py --nc "outputs/chains/<id>-*.nc" --out outputs/metrics/full_metrics_<id>.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import arviz as az
import jax

from hdf import paths, data_processing, analysis
from hdf.util import load_chain

FITS_JSON = paths.REPO_ROOT / 'scripts' / 'fits' / 'fits.json'


def fit_entry(fit_id):
    with open(FITS_JSON) as f:
        fits = json.load(f)['fits']
    for e in fits:
        if e['id'] == fit_id:
            return e
    raise KeyError(f'fit {fit_id!r} not in scripts/fits/fits.json')


def rel(path):
    p = Path(path).resolve()
    try:
        return str(p.relative_to(paths.REPO_ROOT.resolve()))
    except ValueError:
        return p.name


def main():
    p = argparse.ArgumentParser(description='Holdout metrics for an mcdh_full fit')
    p.add_argument('--fit', default=None, help='fit id from scripts/fits/fits.json')
    p.add_argument('--nc', default=None, help='path or glob of the chain (newest match); overrides --fit for the chain')
    p.add_argument('--chains-dir', default=None, help='where chains live (default outputs/chains or $HDF_CHAINS_DIR)')
    p.add_argument('--n_global_f', type=int, default=None)
    p.add_argument('--n_cat_f', type=int, default=None)
    p.add_argument('--n_ind_f', type=int, default=None)
    p.add_argument('--kernel', default=None)
    p.add_argument('--n_periods_holdout', type=int, default=None)
    p.add_argument('--n_people', type=int, default=None, help='only for test fits run with --n_people')
    p.add_argument('--out', default=None, help='output JSON (default outputs/metrics/full_metrics_<fit>.json)')
    args = p.parse_args()
    t0 = time.time()

    spec = fit_entry(args.fit) if args.fit else {}
    if spec and spec['model'] != 'mcdh_full':
        raise ValueError(f"fit {args.fit} is model {spec['model']}, not mcdh_full")
    n_global = args.n_global_f if args.n_global_f is not None else spec.get('n_global_f')
    n_cat = args.n_cat_f if args.n_cat_f is not None else spec.get('n_cat_f', 0)
    n_ind = args.n_ind_f if args.n_ind_f is not None else spec.get('n_ind_f', 0)
    kernel = args.kernel or spec.get('kernel') or 'matern32'
    n_hold = args.n_periods_holdout or spec.get('n_periods_holdout') or 4
    assert n_global is not None, 'give --fit or --n_global_f'

    if args.nc:
        files = sorted(glob.glob(args.nc))
        assert files, f'no file matches {args.nc}'
        nc = files[-1]
    else:
        assert args.fit, 'pass --fit <id> or --nc <path>'
        nc = str(paths.chain_path(args.fit, args.chains_dir))
    out = args.out or str(paths.metrics_path(f'full_metrics_{args.fit}.json'))
    print(f'analyzing {rel(nc)}: {n_global} global, {n_cat} category, {n_ind} individual factors, {kernel}', flush=True)

    # Same data and forecast split as scripts/fit.py --test_type fore
    data, n_brands_per_cat = data_processing.process(str(paths.CAT_CSV), n_people=args.n_people)
    n_periods_train = data['period'].max() - (n_hold - 1)
    test = data['period'] >= n_periods_train
    X_test, y_test = data['X'][test], data['y'][test]
    id_test, period_test, cat_test = data['id'][test], data['period'][test], data['cat'][test]
    n_feats = data['X'].shape[2]
    print(f'holdout: periods >= {n_periods_train}, n_obs = {int(test.sum())}', flush=True)

    az_res = load_chain(nc)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
    def reconstruct():
        return analysis.infer_deterministics_mcdh_full(
            az_res, n_global_factors=n_global, n_ind_factors=n_ind, n_cat_factors=n_cat,
            n_pars_per_cat=np.asarray(n_brands_per_cat) - 1 + n_feats, kernel=kernel, constrain_weights=True,
            n_feats=n_feats)
    # hdf.util.maternk builds the kernel through jax, in float32 unless jax x64 is on. With long lengthscales the
    # 48x48 kernel plus the model's 1e-6 jitter can fail Cholesky at float32; the reconstruction is then redone in
    # float64 (same kernel, same jitter), and the JSON records which precision was used.
    precision = 'float32'
    try:
        beta, _, _, _ = reconstruct()
    except np.linalg.LinAlgError:
        print('kernel not positive definite at float32; redoing the reconstruction with jax float64', flush=True)
        jax.config.update('jax_enable_x64', True)
        precision = 'float64'
        beta, _, _, _ = reconstruct()
    # infer_deterministics_mcdh_full returns (draws, people, pars, periods); pred wants (draws, pars, periods, people)
    beta_draws = beta.transpose(0, 2, 3, 1)
    print(f'beta draws (draws, pars, periods, people): {beta_draws.shape}', flush=True)

    y_pred = analysis.pred(X=X_test, beta_draws=beta_draws, n_brands_per_cat=n_brands_per_cat,
                           pd_idx=period_test, id_idx=id_test, cat_idx=cat_test)
    acc, prec, rec = analysis.get_metrics(y_test, y_pred, verbose=True)
    result = {
        'fit': args.fit,
        'nc': rel(nc),
        'model': 'mcdh_full',
        'n_global_f': n_global, 'n_cat_f': n_cat, 'n_ind_f': n_ind, 'kernel': kernel,
        'n_people_arg': args.n_people,
        'n_draws': int(beta_draws.shape[0]),
        'kernel_precision': precision,
        'n_obs_holdout': int(test.sum()),
        'overall': {'acc': float(acc), 'prec': float(prec), 'rec': float(rec)},
        'by_cat': {},
    }
    for c in np.unique(cat_test):
        m = cat_test == c
        a, pr, rc = analysis.get_metrics(y_test[m], y_pred[m], verbose=False)
        result['by_cat'][int(c)] = {'acc': float(a), 'prec': float(pr), 'rec': float(rc)}
    result['runtime_s'] = round(time.time() - t0, 2)
    with open(out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'wrote {rel(out)}', flush=True)
    print(f'elapsed {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
