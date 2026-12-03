"""Table 3 (tab:avg-brand-cors): average correlation in Lambda_omega between each pair of categories'
brand intercepts, grey where the 95% credible interval of that average includes zero.

Section 4 "Empirical Insights", Correlated Dynamics (also cited from Web Appendix H, The Full
Correlation Matrix).

Definition: for each posterior draw d, Lambda^(d) = L^(d) L^(d)T; the cell (c1, c2) is the mean of
Lambda^(d)[b1, b2] over brand intercepts b1 of c1 and b2 of c2, excluding b1 == b2 on the diagonal
(so the diagonal averages the within-category off-diagonal entries, not the 1s the paper's equation
would include). The printed value is the mean over draws; the grey-out uses the 2.5% and 97.5%
quantiles over draws.

Inputs: <chains_dir>/<fit_id>.nc (lkj_weights_corr); data/*_brand_table.csv (labels).
Outputs: outputs/tables/tab03_avg_brand_correlations.{tex,json}.
Run: python scripts/exhibits/tab03_avg_brand_correlations.py [--fit-id hdf_v1_f4_m32] [--chains-dir DIR]
"""
import os
import sys
import json
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_lambda as lib

import numpy as np

from hdf import paths

CAPTION = ("Average correlations between each category's brand intercept parameters. Grey values "
           "indicate average correlations whose 95\\% credible intervals include zero. ``PT'' stands "
           "for Paper Towels; ``TP'' stands for Toilet Paper.")


def avg_cor_cat_draws(sorted_draws, lab):
    """[draws, cats, cats] per-draw block averages of brand-intercept correlations."""
    n_draws = sorted_draws.shape[0]
    brand_idx = [np.where((lab['sorted_cat_labels'] == lib.CATEGORY_NICE_NAMES[c]) & lab['is_brand_icept'])[0]
                 for c in range(lib.N_CATS)]
    out = np.zeros((n_draws, lib.N_CATS, lib.N_CATS))
    for c1 in range(lib.N_CATS):
        for c2 in range(c1, lib.N_CATS):
            b1, b2 = brand_idx[c1], brand_idx[c2]
            block = sorted_draws[:, b1][:, :, b2]                      # [draws, |B1|, |B2|]
            keep = np.ones(block.shape[1:], bool)
            if c1 == c2:
                keep &= ~np.eye(len(b1), dtype=bool)                    # skip self-correlations
            avg = block[:, keep].mean(axis=1)
            out[:, c1, c2] = avg
            out[:, c2, c1] = avg
    return out


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()
    chol = lib.load_lkj_chol(args.fit_id, args.chains_dir)
    lab = lib.parameter_labels(n_pars=chol.shape[1])

    sorted_draws = lib.sort_matrix(lib.lambda_draws(chol), lab['sorted_indices'])
    draws = avg_cor_cat_draws(sorted_draws, lab)
    mean = draws.mean(axis=0)                                           # printed values
    signif = lib.significance_mask(draws)                               # False = grey

    tex = lib.latex_corr_table(mean, signif, CAPTION, label='tab:avg-brand-cors', placement='htbp',
                               close_resizebox_inline=True)
    tex_out = paths.table_path('tab03_avg_brand_correlations.tex')
    tex_out.write_text(tex)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    rec = {'exhibit': 'Table 3 (tab:avg-brand-cors)', 'fit_id': args.fit_id, 'n_draws': int(chol.shape[0]),
           'estimate': 'posterior mean over draws of per-draw block averages of L L^T; grey = 95% interval includes zero',
           'cells': lib.cells_record(mean, signif),
           'lower_2.5': lo.tolist(), 'upper_97.5': hi.tolist()}
    json_out = paths.table_path('tab03_avg_brand_correlations.json')
    json_out.write_text(json.dumps(rec, indent=1))
    print('wrote', lib.rel(tex_out), 'and', lib.rel(json_out))
    print(np.round(mean, 3))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
