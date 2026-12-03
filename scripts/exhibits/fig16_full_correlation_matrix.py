"""Figure 16 (unlabeled; Web Appendix "The Full Correlation Matrix", ap:full-corr): heatmap of the
estimated weight correlation matrix Lambda_omega over all 38 sensitivities.

Estimate: the point estimate (E[L])(E[L])^T from the posterior-mean Cholesky factor, parameters sorted
by category, diagonal blanked; seaborn 'white' style, magma colour map, colour limits +/- the largest
off-diagonal absolute value. The caption calls this "the posterior mean of Lambda_omega"; the plotted
estimate is the product of posterior-mean Cholesky factors, not E[L L^T].

Inputs: <chains_dir>/<fit_id>.nc (lkj_weights_corr); data/*_brand_table.csv (labels).
Outputs: outputs/figures/full_corr.pdf and outputs/metrics/fig16_full_correlation_matrix.json.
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


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()
    chol = lib.load_lkj_chol(args.fit_id, args.chains_dir)
    lab = lib.parameter_labels(n_pars=chol.shape[1])

    sorted_corr_mat = lib.sort_matrix(lib.lambda_at_mean_chol(chol), lab['sorted_indices'])
    sorted_corr_mat[np.diag_indices_from(sorted_corr_mat)] = np.nan

    # ---- plot ----
    vmax = np.max(np.abs(np.tril(sorted_corr_mat, k=-1)))
    vmin = -vmax
    sns.set(style="white")
    plt.figure(figsize=(17, 14))
    sns.heatmap(sorted_corr_mat, annot=False, cmap='magma', cbar=True,
                xticklabels=lab['sorted_brand_par_names'], yticklabels=lab['sorted_brand_par_names'],
                vmin=vmin, vmax=vmax)
    plt.title('Heatmap of Correlated Dynamics')
    plt.xticks(rotation=90)
    plt.tight_layout()
    fig_out = paths.figure_path('full_corr.pdf')
    plt.savefig(fig_out)
    plt.close()

    rec = {'exhibit': 'Figure 16 (full correlation matrix, ap:full-corr)', 'fit_id': args.fit_id,
           'n_draws': int(chol.shape[0]), 'estimate': '(E[L])(E[L])^T, diagonal blanked',
           'labels': lab['sorted_brand_par_names'].tolist(), 'vmax': float(vmax),
           'matrix': np.where(np.isnan(sorted_corr_mat), None, sorted_corr_mat).tolist()}
    json_out = paths.metrics_path('fig16_full_correlation_matrix.json')
    json_out.write_text(json.dumps(rec, indent=1))
    print('wrote', lib.rel(fig_out), 'and', lib.rel(json_out))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
