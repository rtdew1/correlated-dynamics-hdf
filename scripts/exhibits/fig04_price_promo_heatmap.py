"""Figure 4 (fig:pt-tp-heatmap): heatmap of the submatrix of Lambda_omega for the paper towels (PT)
and toilet paper (TP) parameters: brand intercepts, price and promotion.

Section 4 "Empirical Insights", Correlated Dynamics, case study.

Estimate: the point estimate (E[L])(E[L])^T from the posterior-mean Cholesky factor, parameters sorted
by category, diagonal blanked. The colour limits are +/- the largest off-diagonal |value| of the full
matrix, so the colours match Figure 16's scale. Seaborn 'white' style.

Inputs: <chains_dir>/<fit_id>.nc (lkj_weights_corr); data/*_brand_table.csv (labels).
Outputs: outputs/figures/pt_tp_heatmap.pdf and outputs/metrics/fig04_price_promo_heatmap.json.
"""
import os
import sys
import json
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_lambda as lib

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from hdf import paths

CATS_TO_CHECK = ['Toilet Paper', 'Paper Towels']


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()
    chol = lib.load_lkj_chol(args.fit_id, args.chains_dir)
    lab = lib.parameter_labels(n_pars=chol.shape[1])

    sorted_corr_mat = lib.sort_matrix(lib.lambda_at_mean_chol(chol), lab['sorted_indices'])
    sorted_corr_mat[np.diag_indices_from(sorted_corr_mat)] = np.nan

    # ---- plot: the PT x TP block ----
    pick_vars = np.isin(lab['sorted_cat_labels'], CATS_TO_CHECK)
    vmax = np.max(np.abs(np.tril(sorted_corr_mat, k=-1)))
    vmin = -vmax
    shorter_labels = np.array([n.replace("Toilet Paper", "TP").replace("Paper Towels", "PT")
                               for n in lab['sorted_brand_par_names']])
    sub = sorted_corr_mat[pick_vars][:, pick_vars]
    sns.set(style="white")
    plt.figure(figsize=(7, 6))
    sns.heatmap(sub, annot=False, cmap='magma', cbar=True,
                xticklabels=shorter_labels[pick_vars], yticklabels=shorter_labels[pick_vars],
                vmin=vmin, vmax=vmax)
    plt.title('Heatmap of Correlated Dynamics: PT and TP')
    plt.xticks(rotation=90)
    fig_out = paths.figure_path('pt_tp_heatmap.pdf')
    plt.savefig(fig_out, bbox_inches='tight')
    plt.close()

    rec = {'exhibit': 'Figure 4 (fig:pt-tp-heatmap)', 'fit_id': args.fit_id,
           'n_draws': int(chol.shape[0]), 'estimate': '(E[L])(E[L])^T, diagonal blanked',
           'labels': shorter_labels[pick_vars].tolist(), 'vmin': float(vmin), 'vmax': float(vmax),
           'matrix': np.where(np.isnan(sub), None, sub).tolist()}
    json_out = paths.metrics_path('fig04_price_promo_heatmap.json')
    json_out.write_text(json.dumps(rec, indent=1))
    print('wrote', lib.rel(fig_out), 'and', lib.rel(json_out))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
