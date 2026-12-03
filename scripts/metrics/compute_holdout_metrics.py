# scripts/metrics/compute_holdout_metrics.py
# Holdout accuracy, precision and recall, overall and by category, for a fit of any model type the package
# fits: mcdh_global (HDF, any kernel: matern32, matern12 = HDF-AR(1), rw = HDF-RW, ...), gpdh (GPDH) and
# mixed_logit (CML). Feeds the HDF, GPDH and CML columns of Table 2 and Table 9 and the HDF row of Table 5.
# mcdh_me and mcdh_full fits have their own scripts (compute_me_metrics.py needs the macro
# series, compute_full_metrics.py the factor counts), and this one points to them.
#
# Same conventions and JSON layout as compute_dfa_metrics.py: the fit id comes from scripts/fits/fits.json,
# the chain is found by hdf.paths.chain_path (or --nc), the forecast split is the last --n_periods_holdout
# quarters, each holdout purchase is predicted as the argmax of the posterior-mean choice probability
# (hdf.analysis.pred) and scored with hdf.analysis.get_metrics (accuracy; macro precision and recall).
# For mcdh_global it runs the same reconstruction as compute_dfa_metrics.py and writes the same numbers,
# phi included. Output: outputs/metrics/holdout_metrics_<fit id>.json.
#
#   python scripts/metrics/compute_holdout_metrics.py --fit gpdh_v1_m32
#   python scripts/metrics/compute_holdout_metrics.py --fit cml_v1
#   python scripts/metrics/compute_holdout_metrics.py --fit hdf_v1_f4_m32

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
import argparse, glob, json, time
import numpy as np

from hdf import paths, data_processing, analysis
from hdf.util import load_chain

FITS_JSON = paths.REPO_ROOT / 'scripts' / 'fits' / 'fits.json'
HDF_JITTER = 1e-6    # analysis.infer_deterministics_mcdh_global's default, as in compute_dfa_metrics.py
GPDH_JITTER = 1e-4   # as in scripts/exhibits/_lib_elasticity.py: the GPDH fit's kernels are borderline non-PD at 1e-6
OTHER_SCRIPTS = {'mcdh_me': 'scripts/metrics/compute_me_metrics.py',
                 'mcdh_full': 'scripts/metrics/compute_full_metrics.py'}

p = argparse.ArgumentParser(description='Holdout accuracy, precision and recall for an HDF, GPDH or CML fit.')
p.add_argument('--fit', default=None, help='fit id from scripts/fits/fits.json; the chain is found by hdf.paths.chain_path')
p.add_argument('--nc', default=None, help='path or glob for the chain (newest match used); overrides the chain of --fit')
p.add_argument('--model', default=None, choices=['mcdh_global', 'gpdh', 'mixed_logit', 'mcdh_me', 'mcdh_full'],
               help='model type (default: from fits.json for --fit)')
p.add_argument('--kernel', default=None, help='GP kernel of an mcdh_global or gpdh fit (default: from fits.json)')
p.add_argument('--jitter', type=float, default=None,
               help=f'kernel jitter for the reconstruction (default {HDF_JITTER} for mcdh_global, {GPDH_JITTER} for gpdh)')
p.add_argument('--n_people', type=int, default=None, help='the --n_people the fit used (default: all households)')
p.add_argument('--n_periods_holdout', type=int, default=None, help='default: from fits.json, else 4')
p.add_argument('--out', default=None, help='output json path (default outputs/metrics/holdout_metrics_<fit>.json)')
args = p.parse_args()

rec = {}
if args.fit:
    rec = next((f for f in json.loads(FITS_JSON.read_text())['fits'] if f['id'] == args.fit), None)
    assert rec is not None, f'fit {args.fit!r} is not in {FITS_JSON}'
model = args.model or rec.get('model')
assert model, 'pass --model when giving --nc without --fit'
if model in OTHER_SCRIPTS:
    _sys.exit(f'{model} fits: use {OTHER_SCRIPTS[model]}, which this script defers to')
kernel = args.kernel or rec.get('kernel') or 'matern32'
n_hold = args.n_periods_holdout or rec.get('n_periods_holdout') or 4
if args.nc is None:
    assert args.fit, 'pass --fit <id> (scripts/fits/fits.json) or --nc <path>'
    args.nc = str(paths.chain_path(args.fit))
if args.out is None:
    assert args.fit, 'pass --out when giving --nc without --fit'
    args.out = str(paths.metrics_path(f'holdout_metrics_{args.fit}.json'))
files = sorted(glob.glob(args.nc))
assert files, f'no file matches {args.nc}'
nc = files[-1]
print(f'analyzing {nc} ({model})', flush=True)
t0 = time.time()

# Same data and forecast split as scripts/fit.py --test_type fore
data, n_brands_per_cat = data_processing.process(str(paths.CAT_CSV), n_people=args.n_people)
n_periods = int(data['period'].max()) + 1
n_periods_train = data['period'].max() - (n_hold - 1)
test_mask = data['period'] >= n_periods_train
X_test, y_test = data['X'][test_mask], data['y'][test_mask]
id_test, period_test, cat_test = data['id'][test_mask], data['period'][test_mask], data['cat'][test_mask]
print(f'holdout: periods >= {n_periods_train}, n_obs = {test_mask.sum()}', flush=True)

# Coefficient draws as pred() takes them: (draws, parameters, periods, people)
az_res = load_chain(nc)
jitter = None
precision = 'float32'
if model == 'mcdh_global':
    jitter = args.jitter if args.jitter is not None else HDF_JITTER
    # The kernel is built through jax in float32 unless x64 is on; with long lengthscales the 48x48
    # kernel plus jitter can fail Cholesky at float32. As in compute_full_metrics.py, the reconstruction is then
    # redone in float64 (same kernel, same jitter) and the JSON records the precision used.
    try:
        lf, beta = analysis.infer_deterministics_mcdh_global(
            az_res, kernel=kernel, jitter=jitter, constmf=True, constrain_weights=True)
    except np.linalg.LinAlgError:
        import jax
        print('kernel not positive definite at float32; redoing the reconstruction with jax float64', flush=True)
        jax.config.update('jax_enable_x64', True)
        precision = 'float64'
        lf, beta = analysis.infer_deterministics_mcdh_global(
            az_res, kernel=kernel, jitter=jitter, constmf=True, constrain_weights=True)
    beta = beta.transpose(0, 1, 3, 2)                          # (draws, pars, people, periods) -> pred's order
elif model == 'gpdh':
    jitter = args.jitter if args.jitter is not None else GPDH_JITTER
    mu, beta = analysis.infer_deterministics_gpdh(az_res, kernel=kernel, jitter=jitter)   # already pred's order
elif model == 'mixed_logit':
    kernel = None
    betas = az_res.posterior['betas'].to_numpy()               # (people, pars, draws): static coefficients
    # The same coefficients in every quarter, as scripts/exhibits/_lib_elasticity._load_cml builds them
    # (a broadcast view instead of a copy: pred only indexes it).
    beta = np.broadcast_to(betas.transpose(2, 1, 0)[:, :, np.newaxis, :],
                           (betas.shape[2], betas.shape[1], n_periods, betas.shape[0]))
print(f'beta draws (draws, pars, periods, people): {beta.shape}', flush=True)

y_pred = analysis.pred(X=X_test, beta_draws=beta, n_brands_per_cat=n_brands_per_cat,
                       pd_idx=period_test, id_idx=id_test, cat_idx=cat_test)
acc, prec, rec_ = analysis.get_metrics(y_test, y_pred, verbose=True)
out = {
    'fit': args.fit,
    'model': model,
    'nc': nc,
    'kernel': kernel,
    'jitter': jitter,
    'n_draws': int(beta.shape[0]),
    'kernel_precision': precision if model == 'mcdh_global' else None,
    'n_obs_holdout': int(test_mask.sum()),
    'overall': {'acc': float(acc), 'prec': float(prec), 'rec': float(rec_)},
    'by_cat': {},
}
for c in np.unique(cat_test):
    m = cat_test == c
    a, pr, rc = analysis.get_metrics(y_test[m], y_pred[m], verbose=False)
    out['by_cat'][int(c)] = {'acc': float(a), 'prec': float(pr), 'rec': float(rc)}

if model == 'mcdh_global':
    # Factor persistence phi_l = exp(-kappa_l), as compute_dfa_metrics.py reports it.
    phi = np.exp(-az_res.posterior['inv_ls'].to_numpy())
    out['phi'] = {
        'post_mean': [float(x) for x in phi.mean(axis=1)],
        'q2.5': [float(x) for x in np.percentile(phi, 2.5, axis=1)],
        'q97.5': [float(x) for x in np.percentile(phi, 97.5, axis=1)],
    }
out['runtime_s'] = round(time.time() - t0, 1)

with open(args.out, 'w') as f:
    json.dump(out, f, indent=2)
print(f'wrote {args.out}', flush=True)
