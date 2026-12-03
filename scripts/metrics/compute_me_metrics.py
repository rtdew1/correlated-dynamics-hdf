# scripts/metrics/compute_me_metrics.py: holdout metrics, factor persistence and macro-loading summaries
# for an mcdh_me fit (HDF with observed factors). Feeds the predictive-performance numbers of Web Appendix D
# (the six me_* fits; --macro_holdout lastvalue for the naive-forecast variant). CPU only.
# Output: outputs/metrics/metrics_<fit>.json, or metrics_<fit>_lastval.json with --macro_holdout lastvalue.
# Run: python scripts/metrics/compute_me_metrics.py --fit me_cpi_latent_4 --macro_names avg_cpi_urban

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import argparse, glob, json
import numpy as np

from hdf import data_processing
from hdf import analysis
from hdf.util import load_chain

p = argparse.ArgumentParser()
p.add_argument('--nc', default=None, help='path or glob of the chain; overrides --fit')
p.add_argument('--fit', default=None,
               help='fit id from scripts/fits/fits.json; the chain is found by hdf.paths.chain_path')
p.add_argument('--macro_names', nargs='+', required=True)
p.add_argument('--macro_csv', default=str(paths.MACRO_CSV))
p.add_argument('--kernel', default='matern32')
p.add_argument('--out', default=None)
p.add_argument('--n_periods_holdout', type=int, default=4)
p.add_argument('--macro_holdout', choices=['realized', 'lastvalue'], default='realized',
               help="holdout-period macro path: realized values, or held constant at the "
                    "last training-period value (naive forecast). The posterior is "
                    "unchanged either way; this only affects prediction.")
args = p.parse_args()
if args.nc is None:
    assert args.fit, 'pass --fit <id> (scripts/fits/fits.json) or --nc <path>'
    args.nc = str(paths.chain_path(args.fit))
if args.out is None:
    assert args.fit, 'pass --out when giving --nc without --fit'
    args.out = str(paths.metrics_path(f"metrics_{args.fit}{'_lastval' if args.macro_holdout == 'lastvalue' else ''}.json"))

files = sorted(glob.glob(args.nc))
assert files, f'no file matches {args.nc}'
nc = files[-1]
print(f'analyzing {nc}', flush=True)

data, n_brands_per_cat = data_processing.process(str(paths.CAT_CSV))
data = data_processing.attach_macro_series(data, args.macro_csv, args.macro_names, True)
macros_RT = data['macro']
print(f'macro series: {args.macro_names} -> {macros_RT.shape}', flush=True)

n_periods_train = data['period'].max() - (args.n_periods_holdout - 1)

fc_info = None
if args.macro_holdout == 'lastvalue':
    m_fc = macros_RT.copy()
    fc_info = []
    for k in range(macros_RT.shape[0]):
        held = float(macros_RT[k, n_periods_train - 1])
        m_fc[k, n_periods_train:] = held
        fc_info.append({'name': args.macro_names[k], 'held_value': held,
                        'realized_holdout': macros_RT[k, n_periods_train:].tolist()})
        print(f"lastvalue {args.macro_names[k]}: held at {held:.3f}", flush=True)
    macros_RT = m_fc
test_mask = data['period'] >= n_periods_train
X_test, y_test = data['X'][test_mask], data['y'][test_mask]
id_test, period_test, cat_test = data['id'][test_mask], data['period'][test_mask], data['cat'][test_mask]

az_res = load_chain(nc)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
lf, beta_draws = analysis.infer_deterministics_mcdh_me(
    az_res, macros_RT, kernel=args.kernel, constmf=True, constrain_weights=True)
print(f'beta_draws: {beta_draws.shape}', flush=True)

y_pred = analysis.pred(
    X=X_test, beta_draws=beta_draws.transpose(0, 1, 3, 2),
    n_brands_per_cat=n_brands_per_cat,
    pd_idx=period_test, id_idx=id_test, cat_idx=cat_test)
acc, prec, rec = analysis.get_metrics(y_test, y_pred, verbose=True)
out = {
    'nc': nc, 'kernel': args.kernel, 'macro_names': args.macro_names,
    'n_obs_holdout': int(test_mask.sum()),
    'macro_holdout': args.macro_holdout,
    'holdout_forecast': fc_info,
    'overall': {'acc': float(acc), 'prec': float(prec), 'rec': float(rec)},
    'by_cat': {},
}
for c in np.unique(cat_test):
    m = cat_test == c
    a, pr, rc = analysis.get_metrics(y_test[m], y_pred[m], verbose=False)
    out['by_cat'][int(c)] = {'acc': float(a), 'prec': float(pr), 'rec': float(rc)}

# GP-factor persistence phi_l = exp(-kappa_l)
inv_ls = az_res.posterior['inv_ls'].to_numpy()
phi = np.exp(-inv_ls)
out['phi'] = {
    'post_mean': [float(x) for x in phi.mean(axis=1)],
    'q2.5': [float(x) for x in np.percentile(phi, 2.5, axis=1)],
    'q97.5': [float(x) for x in np.percentile(phi, 97.5, axis=1)],
}

# Macro loadings gamma (unconstrained rows after the n_lf GP-factor rows).
# Convention mirrors analysis.infer_deterministics_mcdh_me_constmf:
#   w_all = (n_iters, n_pars, n_people, n_factors_total); macro block = [..., n_lf:]
n_lf = az_res.posterior['z_latent_factor'].values.shape[0]
w_all = az_res.posterior['weights_unconstrained'].values.transpose((3, 2, 1, 0))
w_macro = w_all[..., n_lf:]                      # (iters, pars, people, n_macro)
pop_mean_per_draw = w_macro.mean(axis=2)          # (iters, pars, n_macro)
out['gamma'] = {
    'names': args.macro_names,
    'pop_mean_by_par': pop_mean_per_draw.mean(axis=0).tolist(),          # (pars, n_macro)
    'grand_mean': [float(x) for x in w_macro.mean(axis=(0, 1, 2))],
    'grand_q2.5': [float(x) for x in np.percentile(pop_mean_per_draw.mean(axis=1), 2.5, axis=0)],
    'grand_q97.5': [float(x) for x in np.percentile(pop_mean_per_draw.mean(axis=1), 97.5, axis=0)],
    'share_people_positive': [float(x) for x in (w_macro > 0).mean(axis=(0, 1, 2))],
}

with open(args.out, 'w') as f:
    json.dump(out, f, indent=2)
print(f'wrote {args.out}', flush=True)
