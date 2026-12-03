# scripts/metrics/compute_person_loadings.py: person-level posterior-mean loadings from an HDF chain (.nc).
# Two outputs:
#   omega (n_lf x people x pars): posterior-mean softplus factor weights, factor-major,
#       the layout scripts/exhibits/tab16_weight_taxonomy.py reads (Table 16 and Figure 22, Web Appendix K).
#   gamma (pars x people x M): loadings on observed macro series, only for mcdh_me
#       chains, and only when --macro_names is given.
# Output: outputs/metrics/omega_person_means_v1.npz (hdf_v1_f4_m32), person_loadings_e_ir_4.npz
# (me_e_ir_latent_4), person_loadings_<fit>.npz otherwise.
# Run: python scripts/metrics/compute_person_loadings.py --fit hdf_v1_f4_m32
#      python scripts/metrics/compute_person_loadings.py --fit me_e_ir_latent_4 --macro_names avg_employment avg_interest_rate
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import argparse, glob
import numpy as np
from hdf.util import load_chain

p = argparse.ArgumentParser()
p.add_argument('--nc', default=None, help='path or glob of the chain; overrides --fit')
p.add_argument('--fit', default=None,
               help='fit id from scripts/fits/fits.json; the chain is found by hdf.paths.chain_path')
p.add_argument('--macro_names', nargs='+', default=None,
               help='macro column names (mcdh_me chains only); omit for omega-only extraction')
p.add_argument('--out', default=None)
args = p.parse_args()
# The file names tab16_weight_taxonomy.py reads
ORIGINAL_OUT = {'me_e_ir_latent_4': 'person_loadings_e_ir_4.npz', 'hdf_v1_f4_m32': 'omega_person_means_v1.npz'}
if args.nc is None:
    assert args.fit, 'pass --fit <id> (scripts/fits/fits.json) or --nc <path>'
    args.nc = str(paths.chain_path(args.fit))
if args.out is None:
    assert args.fit, 'pass --out when giving --nc without --fit'
    args.out = str(paths.metrics_path(ORIGINAL_OUT.get(args.fit, f'person_loadings_{args.fit}.npz')))
nc = sorted(glob.glob(args.nc))[-1]
print(f'analyzing {nc}', flush=True)
az_res = load_chain(nc)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
n_lf = az_res.posterior['z_latent_factor'].values.shape[0]
w_all = az_res.posterior['weights_unconstrained'].values.transpose((3, 2, 1, 0))  # (sample, pars, people, n_lf+M)
omega_person = np.log1p(np.exp(w_all[..., :n_lf])).mean(axis=0).transpose(2, 1, 0)  # (n_lf, people, pars)
out = {'omega': omega_person, 'n_lf': n_lf}
if args.macro_names:
    assert w_all.shape[-1] == n_lf + len(args.macro_names), \
        f'chain has {w_all.shape[-1]-n_lf} macro loading columns, got {len(args.macro_names)} names'
    out['gamma'] = w_all[..., n_lf:].mean(axis=0)                                    # (pars, people, M)
    out['macro_names'] = np.array(args.macro_names)
elif w_all.shape[-1] != n_lf:
    raise SystemExit(f'chain has {w_all.shape[-1]-n_lf} macro columns; pass --macro_names')
np.savez_compressed(args.out, **out)
print(f'wrote {args.out}: ' + ', '.join(f'{k} {v.shape}' for k, v in out.items()
                                        if isinstance(v, np.ndarray)), flush=True)
