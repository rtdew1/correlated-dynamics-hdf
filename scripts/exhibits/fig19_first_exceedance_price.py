"""Figure 19 (fig:first_exceedance_price), Web Appendix J, Change Probabilities, Onset, and Duration of
Recession Effects: cumulative proportion of customers whose posterior probability of a price-sensitivity
decrease (relative to period 20) first exceeds 0.5, by category, HDF vs GPDH.

The machinery is scripts/exhibits/_lib_recession.py, the same as Figure 6 panel (c).
Inputs: the targeting cache built by _lib_targeting.py from hdf_v1_f4_m32 and gpdh_v1_m32
(hdf_beta_draws, gpdh_beta_draws, price_idx, brand_par_names).
Outputs: outputs/figures/first_exceedance_price.pdf; outputs/metrics/fig19_first_exceedance_price.json
(the plotted cumulative proportions per category and model).
Run: python scripts/exhibits/fig19_first_exceedance_price.py   (about 1 minute after the cache loads)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from hdf import paths
import _lib_targeting as common
import _lib_recession as rec

FIG_NAME = 'first_exceedance_price.pdf'
METRICS_NAME = 'fig19_first_exceedance_price.json'


def main():
    t0 = time.time()
    args = common.add_fit_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    inputs = common.setup_from_args(args)
    price_idx = inputs['price_idx']
    brand_par_names = inputs['brand_par_names']
    n_params = len(price_idx)

    hdf_prob = rec.price_change_probs(inputs['hdf_beta_draws'], price_idx)
    gpdh_prob = rec.price_change_probs(inputs['gpdh_beta_draws'], price_idx)

    # figure settings
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.labelsize'] = 16
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16

    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1])
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]
    fig.delaxes(axes[-1])
    axes = axes[:-1]

    panels = []
    for i in range(n_params):
        ax = axes[i]
        time_range, cum_hdf = rec.cumulative_onset(hdf_prob[i])
        _, cum_gpdh = rec.cumulative_onset(gpdh_prob[i])
        line1, = ax.plot(time_range, cum_hdf, marker='o', linestyle='-', label='HDF', color='blue')
        line2, = ax.plot(time_range, cum_gpdh, marker='x', linestyle='--', label='GPDH', color='red')
        ax.set_title(f'{brand_par_names[price_idx[i]]}', fontsize=12)
        ax.set_xlabel('Time Period', fontsize=10)
        ax.set_ylabel('Cumulative Proportion', fontsize=10)
        ax.grid(True)
        panels.append({'panel': str(brand_par_names[price_idx[i]]), 'category_index': i,
                       'cumulative_hdf': cum_hdf, 'cumulative_gpdh': cum_gpdh,
                       'endpoint_hdf': float(cum_hdf[-1]), 'endpoint_gpdh': float(cum_gpdh[-1])})

    fig.legend([line1, line2], ['HDF', 'GPDH'], loc='upper center', ncol=2, fontsize=12,
               bbox_to_anchor=(0.5, 0.94))
    plt.suptitle('Cumulative Proportion, First Time Exceeding 0.5', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_pdf = paths.figure_path(FIG_NAME)
    plt.savefig(out_pdf, bbox_inches='tight')

    out_json = paths.metrics_path(METRICS_NAME)
    rec.write_json(out_json, {
        'exhibit': 'Figure 19 (fig:first_exceedance_price)',
        'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit},
        'baseline_period': rec.PERIOD_START, 'threshold': rec.ONSET_THRESHOLD,
        'time_range': time_range, 'n_customers': int(hdf_prob.shape[1]), 'panels': panels})
    print(f'wrote {out_pdf}\nwrote {out_json}')
    for p in panels:
        print(f"  {p['panel']:<22s} endpoint HDF {p['endpoint_hdf']:.4f}  GPDH {p['endpoint_gpdh']:.4f}")
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
