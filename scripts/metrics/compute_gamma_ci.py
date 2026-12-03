# scripts/metrics/compute_gamma_ci.py: full-posterior credible intervals for the macro loadings (gamma) of
# an mcdh_me fit. For each (parameter, macro series): posterior mean, 95% CI, and P(>0) of the
# POPULATION-MEAN loading, plus the posterior mean of the across-people SD
# (loading heterogeneity). Feeds Tables 6 and 7 and the loading values quoted in Section 4 and
# Web Appendix D (fits me_all3_latent_4 and me_e_ir_latent_4). CPU only.
# Output: outputs/metrics/gamma_ci_<fit without the me_ prefix>.json.
# Run: python scripts/metrics/compute_gamma_ci.py --fit me_all3_latent_4 --macro_names avg_cpi_urban avg_employment avg_interest_rate

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import argparse, glob, json
import numpy as np
from hdf.util import load_chain

p = argparse.ArgumentParser()
p.add_argument('--nc', default=None, help='path or glob of the chain; overrides --fit')
p.add_argument('--fit', default=None,
               help='fit id from scripts/fits/fits.json; the chain is found by hdf.paths.chain_path')
p.add_argument('--macro_names', nargs='+', required=True)
p.add_argument('--out', default=None)
args = p.parse_args()
if args.nc is None:
    assert args.fit, 'pass --fit <id> (scripts/fits/fits.json) or --nc <path>'
    args.nc = str(paths.chain_path(args.fit))
if args.out is None:
    assert args.fit, 'pass --out when giving --nc without --fit'
    args.out = str(paths.metrics_path(f"gamma_ci_{args.fit.removeprefix('me_')}.json"))

files = sorted(glob.glob(args.nc)); assert files, args.nc
nc = files[-1]
print(f'analyzing {nc}', flush=True)

az_res = load_chain(nc)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
n_lf = az_res.posterior['z_latent_factor'].values.shape[0]
# (iters, pars, people, factors_total); macro block after the n_lf latent rows
w_all = az_res.posterior['weights_unconstrained'].values.transpose((3, 2, 1, 0))
w_macro = w_all[..., n_lf:]
n_iters, n_pars, n_people, M = w_macro.shape
assert M == len(args.macro_names), (M, args.macro_names)
print(f'w_macro {w_macro.shape}', flush=True)

# For each posterior draw: the POPULATION-MEAN loading (mean over people) and the
# across-people SD (loading heterogeneity). CIs summarize these across draws — so the
# intervals are for the population mean, not for any individual's loading.
pop_mean = w_macro.mean(axis=2)              # (iters, pars, M)
het_sd = w_macro.std(axis=2)                 # (iters, pars, M)

out = {'nc': nc, 'macro_names': args.macro_names, 'n_lf': int(n_lf),
       'n_iters': int(n_iters), 'per_par': {}}
for m, name in enumerate(args.macro_names):
    out['per_par'][name] = {
        'post_mean': pop_mean[:, :, m].mean(0).tolist(),
        'q2.5': np.percentile(pop_mean[:, :, m], 2.5, axis=0).tolist(),
        'q97.5': np.percentile(pop_mean[:, :, m], 97.5, axis=0).tolist(),
        'p_gt0': (pop_mean[:, :, m] > 0).mean(0).tolist(),
        'het_sd_postmean': het_sd[:, :, m].mean(0).tolist(),
    }
with open(args.out, 'w') as f:
    json.dump(out, f, indent=2)
print(f'wrote {args.out}', flush=True)
