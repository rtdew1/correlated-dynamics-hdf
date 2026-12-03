"""Figure 7 (fig:avg-elas-across-models), "Average Elasticity Dynamics for Pepsi": average own-price
elasticity of Pepsi (soda, brand 2) in each quarter, as estimated by HDF, GPDH and CML.

Section 5 "Implications", Elasticities and Pricing. The figure is a single 6 x 4 inch panel for Pepsi.

Inputs: chains hdf_v1_f4_m32, gpdh_v1_m32 and cml_v1 (or the cache outputs/chains/setup_data.pkl built
from them by _lib_targeting.py) and data/cat.csv.

Computation: for every soda purchase occasion (training and holdout quarters), the posterior-mean
elasticity of each brand, beta_price[i, t] * price * (1 - P(choose brand)), averaged over draws; then
averaged over all occasions in each quarter. The plot shows the Pepsi column for quarters 0-43
(x-axis clipped at 43, as in the paper); the JSON keeps all 48 quarters and all six brands.

Outputs: outputs/figures/compare_avg_elas_across_models.pdf and
outputs/metrics/compare_avg_elas_across_models.json.
Runtime: about 2 minutes on 24 CPU cores from the cache (about 35 s per model).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from hdf import paths
import _lib_elasticity as lib

SODA = 2            # category index of soda
PEPSI_COL = 1       # soda brand 2 (sub_id 2 = PEPSI in data/soda_brand_table.csv; composite brand removed)
MODELS = ('hdf', 'gpdh', 'cml')
LABELS = {'hdf': 'HDF', 'gpdh': 'GPDH', 'cml': 'CML'}
RECESSION = (28, 34)   # shaded quarters (Great Recession)
OUT_NAME = 'compare_avg_elas_across_models'


def main():
    t0 = time.time()
    p = lib.add_common_args(argparse.ArgumentParser(description=__doc__.split('\n')[0]))
    args = p.parse_args()
    inputs, source = lib.load_inputs(args, MODELS)
    data = inputs['data']
    pd_idx = data['period'][data['cat'] == SODA]

    avg = {}
    for m in MODELS:
        t1 = time.time()
        elas_post_mean = lib.category_elasticity_mean(SODA, inputs[f'{m}_beta_draws'], inputs)
        avg[m] = pd.DataFrame(elas_post_mean).groupby(pd_idx).mean().values   # (n_periods, n_brands)
        print(f'{m}: soda elasticities in {time.time() - t1:.0f} s', flush=True)

    # ---- plot ----
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 14, 'legend.fontsize': 12})
    linestyles = ['-', '--', '-.', ':']
    plt.figure(figsize=(6, 4))
    j = PEPSI_COL
    plt.plot(avg['hdf'][:, j], linestyle=linestyles[0], color='C0', label='HDF')
    plt.plot(avg['gpdh'][:, j], linestyle=linestyles[1], color='C1', label='GPDH')
    plt.plot(avg['cml'][:, j], linestyle=linestyles[2], color='C2', label='CML')
    plt.xlim([0, 43])
    y_min, y_max = plt.ylim()
    plt.fill_betweenx(y=[y_min, y_max], x1=RECESSION[0], x2=RECESSION[1], color='lightgrey', alpha=0.5)
    plt.ylim(y_min, y_max)
    plt.xlabel('Quarter')
    plt.ylabel('Average Elasticity')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    fig_path = paths.figure_path(f'{OUT_NAME}.pdf')
    plt.savefig(fig_path)
    plt.close()

    json_path = lib.write_json(f'{OUT_NAME}.json', {
        'exhibit': 'Figure 7 (fig:avg-elas-across-models)',
        'quantity': 'average over soda purchase occasions in each quarter of the posterior-mean own-price elasticity',
        'source': source,
        'category': 'Soda', 'brand_column_plotted': PEPSI_COL, 'brand_plotted': 'Pepsi',
        'quarters': np.arange(avg['hdf'].shape[0]),
        'plotted': {LABELS[m]: avg[m][:, PEPSI_COL] for m in MODELS},
        'all_brands': {LABELS[m]: avg[m] for m in MODELS},
        'n_draws': {m: int(inputs[f'{m}_beta_draws'].shape[0]) for m in MODELS},
    })
    print(f'wrote {lib.rel(fig_path)} and {lib.rel(json_path)}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
