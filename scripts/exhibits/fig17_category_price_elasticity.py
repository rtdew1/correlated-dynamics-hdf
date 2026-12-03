"""Figure 17 (fig:cat-price-elas, Web Appendix): category-level own-price elasticity dynamics under HDF,
averaged over individuals; one panel per category, one line per brand, the Great Recession shaded.

Web Appendix J, Aggregate Elasticities and Recession-Effect Timing, Aggregate Elasticity Dynamics.

Inputs: chain hdf_v1_f4_m32 (or the cache outputs/chains/setup_data.pkl built from it by
_lib_targeting.py) and data/cat.csv.

Computation: for every purchase occasion in a category (training and holdout quarters), the
posterior-mean elasticity of each brand, beta_price[i, t] * price * (1 - P(choose brand)), averaged over
draws, then averaged over the occasions in each period. Panels are clipped at period 43 as in the paper;
the JSON keeps all 48 periods.

Outputs: outputs/figures/avg_elas.pdf and outputs/metrics/avg_elas.json.
Runtime: about 1.5 minutes on 24 CPU cores from the cache.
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
from matplotlib.lines import Line2D
import seaborn as sns

from hdf import paths
import _lib_elasticity as lib

MODELS = ('hdf',)
CATEGORY_NICE_NAMES = {0: "Coffee", 1: "Paper Towels", 2: "Soda", 3: "Toilet Paper", 4: "Cereal", 5: "Mustard", 6: "Ketchup"}
LINE_STYLES = ['-', '--', '-.', ':', (0, (3, 1, 1, 2)), (0, (3, 1, 1, 1, 1, 1))]
RECESSION = (28, 34)
OUT_NAME = 'avg_elas'


def main():
    t0 = time.time()
    p = lib.add_common_args(argparse.ArgumentParser(description=__doc__.split('\n')[0]), models=MODELS)
    args = p.parse_args()
    inputs, source = lib.load_inputs(args, MODELS)
    data = inputs['data']
    n_cats = inputs['n_cats']

    avg = {}
    for cat in range(n_cats):
        t1 = time.time()
        pd_idx = data['period'][data['cat'] == cat]
        elas_post_mean = lib.category_elasticity_mean(cat, inputs['hdf_beta_draws'], inputs)
        avg[cat] = pd.DataFrame(elas_post_mean).groupby(pd_idx).mean()
        print(f'{CATEGORY_NICE_NAMES[cat]}: {time.time() - t1:.0f} s', flush=True)

    # ---- plot ----
    sns.set(style="whitegrid")
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    axs = axs.flatten()
    for cat in range(n_cats):
        a = avg[cat]
        for col in range(a.shape[1]):
            axs[cat].plot(a.iloc[:, col], label=f'Product {col + 1}', linestyle=LINE_STYLES[col])
            axs[cat].set_xlim([0, 43])
        y_min, y_max = axs[cat].get_ylim()
        axs[cat].fill_betweenx(y=[y_min, y_max], x1=RECESSION[0], x2=RECESSION[1], color='lightgrey', alpha=0.5)
        axs[cat].set_ylim(y_min, y_max)
        axs[cat].set_title(f"{CATEGORY_NICE_NAMES[cat]}", fontsize=14)
        axs[cat].set_xlabel("" if cat < 3 else "Period")
        axs[cat].set_ylabel("Price Elasticity" if cat % 4 == 0 else "")
    legend_handles = [Line2D([0], [0], color=f'C{j}', linestyle=LINE_STYLES[j], label=f"Brand {j + 1}") for j in range(6)]
    fig.legend(handles=legend_handles, ncol=1, bbox_to_anchor=(0.93, 0.4), fontsize=14)
    for i in range(n_cats, len(axs)):
        axs[i].set_visible(False)
    plt.tight_layout()
    fig_path = paths.figure_path(f'{OUT_NAME}.pdf')
    plt.savefig(fig_path)
    plt.close()

    json_path = lib.write_json(f'{OUT_NAME}.json', {
        'exhibit': 'Figure 17 (fig:cat-price-elas)',
        'quantity': 'HDF posterior-mean own-price elasticity averaged over purchase occasions in each period; rows = periods, columns = brands',
        'source': source,
        'periods': np.arange(48),
        'categories': {CATEGORY_NICE_NAMES[c]: {'period': avg[c].index.values, 'by_brand': avg[c].values} for c in range(n_cats)},
        'n_draws': int(inputs['hdf_beta_draws'].shape[0]),
    })
    print(f'wrote {lib.rel(fig_path)} and {lib.rel(json_path)}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
