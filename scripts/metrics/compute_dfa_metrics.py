# scripts/metrics/compute_dfa_metrics.py: holdout accuracy, precision and recall (overall and by category)
# and factor persistence phi = exp(-kappa) for an mcdh_global fit. Feeds the HDF-AR(1) and HDF-RW columns of
# Table 2 and Table 9 (fits hdf_m12_dfa, hdf_rw_dfa) and the latent-only accuracy in Web Appendix D
# (hdf_m32_twin). Post-processing only; no GPU needed.
# Output: outputs/metrics/dfa_metrics_{m12,m32,rw}.json for those three fits, dfa_metrics_<fit>.json otherwise.
# Run: python scripts/metrics/compute_dfa_metrics.py --fit hdf_m12_dfa --kernel matern12

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import argparse, glob, json
import numpy as np

from hdf import data_processing
from hdf import analysis
from hdf.util import load_chain

p = argparse.ArgumentParser()
p.add_argument('--nc', default=None, help='path or glob for the .nc result file (newest match used); overrides --fit')
p.add_argument('--fit', default=None,
               help='fit id from scripts/fits/fits.json; the chain is found by hdf.paths.chain_path')
p.add_argument('--kernel', required=True, choices=['matern12', 'matern32', 'rw'])
p.add_argument('--out', default=None,
               help='output json path (default outputs/metrics/dfa_metrics_{m12,m32,rw}.json for hdf_m12_dfa, '
                    'hdf_m32_twin and hdf_rw_dfa, else dfa_metrics_<fit>.json)')
p.add_argument('--n_periods_holdout', type=int, default=4)
args = p.parse_args()
# The file names Table 2, Table 9 and Web Appendix D read (MANIFEST.md)
ORIGINAL_OUT = {'hdf_m12_dfa': 'dfa_metrics_m12.json', 'hdf_m32_twin': 'dfa_metrics_m32.json',
                'hdf_rw_dfa': 'dfa_metrics_rw.json'}
if args.nc is None:
    assert args.fit, 'pass --fit <id> (scripts/fits/fits.json) or --nc <path>'
    args.nc = str(paths.chain_path(args.fit))
if args.out is None:
    assert args.fit, 'pass --out when giving --nc without --fit'
    args.out = str(paths.metrics_path(ORIGINAL_OUT.get(args.fit, f'dfa_metrics_{args.fit}.json')))

files = sorted(glob.glob(args.nc))
assert files, f'no file matches {args.nc}'
nc = files[-1]
print(f'analyzing {nc}', flush=True)

# Same data + forecast split as scripts/fit.py (--test_type fore)
data, n_brands_per_cat = data_processing.process(str(paths.CAT_CSV))
n_periods_train = data['period'].max() - (args.n_periods_holdout - 1)
test_mask = data['period'] >= n_periods_train
X_test = data['X'][test_mask]
y_test = data['y'][test_mask]
id_test = data['id'][test_mask]
period_test = data['period'][test_mask]
cat_test = data['cat'][test_mask]
print(f'holdout: periods >= {n_periods_train}, n_obs = {test_mask.sum()}', flush=True)

az_res = load_chain(nc)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
lf, beta_draws = analysis.infer_deterministics_mcdh_global(
    az_res, kernel=args.kernel, constmf=True, constrain_weights=True)
print(f'beta_draws: {beta_draws.shape}', flush=True)

y_pred = analysis.pred(
    X=X_test,
    beta_draws=beta_draws.transpose(0, 1, 3, 2),
    n_brands_per_cat=n_brands_per_cat,
    pd_idx=period_test,
    id_idx=id_test,
    cat_idx=cat_test,
)
acc, prec, rec = analysis.get_metrics(y_test, y_pred, verbose=True)
out = {
    'nc': nc,
    'kernel': args.kernel,
    'n_obs_holdout': int(test_mask.sum()),
    'overall': {'acc': float(acc), 'prec': float(prec), 'rec': float(rec)},
    'by_cat': {},
}
for c in np.unique(cat_test):
    m = cat_test == c
    a, pr, rc = analysis.get_metrics(y_test[m], y_pred[m], verbose=False)
    out['by_cat'][int(c)] = {'acc': float(a), 'prec': float(pr), 'rec': float(rc)}

# AR(1) persistence phi_l = exp(-kappa_l): exact for matern12 (OU = AR(1));
# reported for other kernels too, as the analogous decay parameter.
inv_ls = az_res.posterior['inv_ls'].to_numpy()   # (n_factors, n_samples)
phi = np.exp(-inv_ls)
out['phi'] = {
    'post_mean': [float(x) for x in phi.mean(axis=1)],
    'q2.5': [float(x) for x in np.percentile(phi, 2.5, axis=1)],
    'q97.5': [float(x) for x in np.percentile(phi, 97.5, axis=1)],
}

with open(args.out, 'w') as f:
    json.dump(out, f, indent=2)
print(f'wrote {args.out}', flush=True)
