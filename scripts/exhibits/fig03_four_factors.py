"""Figure 3 (fig:four_factors): posterior mean of the four global latent factors with 95% credible intervals.

Section 4 "Empirical Insights", Estimated Factors. The grey band marks the Great Recession (quarters
28-34 on the plot's 0-based axis); the starred vertical line at 43.5 marks the end of the
calibration period. The factors are reconstructed by hdf.analysis.infer_deterministics_mcdh_global
(Matern-3/2 kernel, jitter 1e-6, constant mean function). Styling: seaborn whitegrid, font size 14.

Inputs: <chains_dir>/<fit_id>.nc (z_latent_factor, inv_ls, mean_functions; the function also
reconstructs the betas, which this figure does not use).
Outputs: outputs/figures/latent_factors_with_credible_intervals.pdf and
outputs/metrics/fig03_four_factors.json (the plotted mean and interval arrays).
"""
import os
import sys
import json
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_lambda as lib  # also puts the repo root on sys.path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from hdf import analysis, paths

KERNEL = 'matern32'
JITTER = 1e-6
RECESSION = (28, 34)        # shaded quarters (Great Recession), plot axis
CALIBRATION_END = 43.5      # starred line: end of the calibration period


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()

    az_res = lib.load_az(args.fit_id, args.chains_dir)
    lf_draws, _ = analysis.infer_deterministics_mcdh_global(
        az_res=az_res, kernel=KERNEL, jitter=JITTER, constmf=True)   # lf_draws: [draws, factors, periods]

    # ---- plot ----
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 14, 'legend.fontsize': 12})
    mean_lf_draws = pd.DataFrame(lf_draws.mean(axis=0).T)
    lower_lf = pd.DataFrame(np.percentile(lf_draws, 2.5, axis=0).T)
    upper_lf = pd.DataFrame(np.percentile(lf_draws, 97.5, axis=0).T)
    linestyles = ['-', '--', '-.', ':']
    colors = ['b', 'g', 'r', 'c']

    plt.figure(figsize=(6, 3.5))
    for i, col in enumerate(mean_lf_draws.columns):
        plt.plot(mean_lf_draws[col], linestyle=linestyles[i], color=colors[i], label=f'Factor {i+1}')
        plt.fill_between(mean_lf_draws.index, lower_lf[col], upper_lf[col], color=colors[i], alpha=0.1)
        plt.plot(lower_lf[col], linestyle=linestyles[i], color=colors[i], alpha=0.3)
        plt.plot(upper_lf[col], linestyle=linestyles[i], color=colors[i], alpha=0.3)
    plt.fill_betweenx(y=[mean_lf_draws.min().min(), mean_lf_draws.max().max()],
                      x1=RECESSION[0], x2=RECESSION[1], color='lightgrey', alpha=0.5,
                      transform=plt.gca().get_xaxis_transform())
    y_values = np.linspace(0, 1, 30)
    plt.scatter([CALIBRATION_END] * len(y_values), y_values, marker='*', color='black',
                transform=plt.gca().get_xaxis_transform(), s=5)
    plt.xlabel('Quarter')
    plt.ylabel('Latent Factor')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    fig_out = paths.figure_path('latent_factors_with_credible_intervals.pdf')
    plt.savefig(fig_out)
    plt.close()

    rec = {'exhibit': 'Figure 3 (fig:four_factors)', 'fit_id': args.fit_id,
           'n_draws': int(lf_draws.shape[0]),
           'mean': mean_lf_draws.to_numpy().T.tolist(),          # [factor][period]
           'lower_2.5': lower_lf.to_numpy().T.tolist(),
           'upper_97.5': upper_lf.to_numpy().T.tolist()}
    json_out = paths.metrics_path('fig03_four_factors.json')
    json_out.write_text(json.dumps(rec, indent=1))
    print('wrote', lib.rel(fig_out), 'and', lib.rel(json_out))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
