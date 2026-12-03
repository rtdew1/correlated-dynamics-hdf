"""Tables 12, 13, 14 (Web Appendix I, ap:price-promo-corr-submats): the submatrices of Lambda_omega for
the price sensitivities (Table 12, tab:price-correlation), the promotion sensitivities (Table 13,
unlabeled) and the private-label brand intercepts (Table 14, unlabeled), across the seven categories.

Each cell is the point estimate (E[L])(E[L])^T of Lambda_omega, in the sorted parameter order, grey
where the 95% interval of the per-draw L L^T includes zero. The LaTeX has the paper's abbreviated
category labels, resizebox, "1" on the diagonal, and captions.

Inputs: <chains_dir>/<fit_id>.nc (lkj_weights_corr); data/*_brand_table.csv (labels).
Outputs: outputs/tables/tab12_price_correlation.{tex,json}, tab13_promo_correlation.{tex,json},
tab14_private_label_correlation.{tex,json}.
Run: python scripts/exhibits/tab12_correlation_tables.py [--fit-id hdf_v1_f4_m32] [--chains-dir DIR]
"""
import os
import sys
import json
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_lambda as lib

import numpy as np

from hdf import paths

_TAIL = (" Grey values indicate correlations whose 95\\% credible intervals include zero. "
         "``PT'' stands for Paper Towels; ``TP'' stands for Toilet Paper.")
TABLES = [
    dict(stem='tab12_price_correlation', number=12, mask='is_price', label='tab:price-correlation',
         caption="Posterior mean estimate of the submatrix of $\\Lambda_\\omega$ corresponding to price variables." + _TAIL),
    dict(stem='tab13_promo_correlation', number=13, mask='is_promo', label=None,
         caption="Posterior mean estimate of the submatrix of $\\Lambda_\\omega$ corresponding to promotion variables." + _TAIL),
    dict(stem='tab14_private_label_correlation', number=14, mask='is_private_label', label=None,
         caption="Correlated dynamics between private label brand intercepts across categories." + _TAIL),
]


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()
    chol = lib.load_lkj_chol(args.fit_id, args.chains_dir)
    lab = lib.parameter_labels(n_pars=chol.shape[1])
    idx = lab['sorted_indices']

    sorted_corr_mat = lib.sort_matrix(lib.lambda_at_mean_chol(chol), idx)        # (E[L])(E[L])^T
    sorted_signif = lib.sort_matrix(lib.significance_mask(lib.lambda_draws(chol)), idx)   # False = grey

    for t in TABLES:
        pick = lab[t['mask']]
        M = sorted_corr_mat[pick][:, pick]
        S = sorted_signif[pick][:, pick]
        tex = lib.latex_corr_table(M, S, t['caption'], label=t['label'], placement='!h', diag='1')
        tex_out = paths.table_path(t['stem'] + '.tex')
        tex_out.write_text(tex)
        off = M[np.triu_indices_from(M, k=1)]
        rec = {'exhibit': f"Table {t['number']}" + (f" ({t['label']})" if t['label'] else ''),
               'fit_id': args.fit_id, 'n_draws': int(chol.shape[0]),
               'estimate': '(E[L])(E[L])^T; grey = 95% interval of per-draw L L^T includes zero',
               'parameters': lab['sorted_par_names'][pick].tolist(),
               'cells': lib.cells_record(M, S, diag='1'),
               'diagonal_of_estimate': np.diag(M).tolist(),
               'n_offdiag': int(off.size), 'n_grey': int((~S[np.triu_indices_from(S, k=1)]).sum()),
               'n_negative_significant': int(((off < 0) & S[np.triu_indices_from(S, k=1)]).sum()),
               'offdiag_mean': float(off.mean())}
        json_out = paths.table_path(t['stem'] + '.json')
        json_out.write_text(json.dumps(rec, indent=1))
        print('wrote', lib.rel(tex_out), 'and', lib.rel(json_out))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
