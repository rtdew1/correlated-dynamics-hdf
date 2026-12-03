"""Figure 8 (fig:ind-elas-across-models), "Three Elasticity Trajectory Case Studies": Pepsi own-price
elasticity trajectories of three customers (persons 2793, 1388 and 2677) under HDF, GPDH and CML.

Section 5 "Implications", Elasticities and Pricing.

Inputs: chains hdf_v1_f4_m32, gpdh_v1_m32 and cml_v1 (or the cache outputs/chains/setup_data.pkl built
from them by _lib_targeting.py) and data/cat.csv.

Selection of individuals: the three persons were chosen by hand, not drawn at random, so they are a
fixed constant here (override with --ids).

Computation: posterior-mean elasticity of each brand on every soda purchase occasion, averaged over the
person's occasions within each quarter. Each panel plots the person's quarterly
values in order against 0, 1, 2, ...: the x position is the index of the quarter among the quarters in
which the person bought soda, not the calendar quarter, so quarters without a soda purchase are
skipped. The JSON records the calendar quarter of each plotted point.

Outputs: outputs/figures/compare_ind_elas_across_models.pdf and
outputs/metrics/compare_ind_elas_across_models.json.
Runtime: about 2 minutes on 24 CPU cores from the cache.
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

SODA = 2
PEPSI_COL = 1                         # soda brand 2 = PEPSI
CASE_STUDY_IDS = [2793, 1388, 2677]   # chosen by hand
MODELS = ('hdf', 'gpdh', 'cml')
LABELS = {'hdf': 'HDF', 'gpdh': 'GPDH', 'cml': 'CML'}
RECESSION = (28, 34)
OUT_NAME = 'compare_ind_elas_across_models'


def main():
    t0 = time.time()
    p = lib.add_common_args(argparse.ArgumentParser(description=__doc__.split('\n')[0]))
    p.add_argument('--ids', type=int, nargs='+', default=CASE_STUDY_IDS, help='person ids to plot (default: the paper\'s three)')
    args = p.parse_args()
    inputs, source = lib.load_inputs(args, MODELS)
    data = inputs['data']
    pd_idx = data['period'][data['cat'] == SODA]
    id_idx = data['id'][data['cat'] == SODA]

    person_pd = {}
    for m in MODELS:
        t1 = time.time()
        elas_post_mean = lib.category_elasticity_mean(SODA, inputs[f'{m}_beta_draws'], inputs)
        df = pd.DataFrame(elas_post_mean)
        df['id'] = id_idx
        df['pd'] = pd_idx
        person_pd[m] = df.groupby(['id', 'pd']).mean().reset_index()      # person-quarter averages
        print(f'{m}: soda elasticities in {time.time() - t1:.0f} s', flush=True)

    # ---- plot ----
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 14, 'legend.fontsize': 12})
    linestyles = ['-', '--', '-.', ':']
    fig, axs = plt.subplots(1, len(args.ids), figsize=(4 * len(args.ids), 3.5))
    axs = np.atleast_1d(axs)
    plotted = {}
    for k, i in enumerate(args.ids):
        rows = person_pd['hdf']['id'] == i            # the three frames share row order (same data, same groupby)
        series = {LABELS[m]: person_pd[m].loc[rows, PEPSI_COL].values for m in MODELS}
        for m, ls in zip(MODELS, linestyles):
            axs[k].plot(series[LABELS[m]], linestyle=ls, color=f'C{MODELS.index(m)}', label=LABELS[m])
        axs[k].set_xlim([0, 43])
        y_min, y_max = axs[k].get_ylim()
        axs[k].fill_betweenx(y=[y_min, y_max], x1=RECESSION[0], x2=RECESSION[1], color='lightgrey', alpha=0.5)
        axs[k].set_ylim(y_min, y_max)
        axs[k].set_xlabel('Quarter')
        axs[k].set_ylabel('Average Elasticity')
        axs[k].set_title(f'Person {i}')
        plotted[str(i)] = {'calendar_quarter': person_pd['hdf'].loc[rows, 'pd'].values, **series}
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    fig_path = paths.figure_path(f'{OUT_NAME}.pdf')
    plt.savefig(fig_path)
    plt.close()

    json_path = lib.write_json(f'{OUT_NAME}.json', {
        'exhibit': 'Figure 8 (fig:ind-elas-across-models)',
        'quantity': 'posterior-mean Pepsi own-price elasticity, averaged over the person\'s soda occasions in each quarter',
        'source': source,
        'ids': args.ids,
        'x_axis_note': 'points are plotted at x = 0, 1, 2, ... in order of calendar_quarter; quarters with no soda purchase are skipped',
        'plotted': plotted,
        'n_draws': {m: int(inputs[f'{m}_beta_draws'].shape[0]) for m in MODELS},
    })
    print(f'wrote {lib.rel(fig_path)} and {lib.rel(json_path)}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
