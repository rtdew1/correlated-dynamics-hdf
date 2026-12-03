"""Figure 20 (fig:duration_histograms), Web Appendix J, Change Probabilities, Onset, and Duration of
Recession Effects: histograms (density) of the estimated duration of the recession effect on price
sensitivity among affected customers, by category, HDF vs GPDH.

A customer is affected if P >= 0.8 in some period; recovery is the first later period with P < 0.5.
Machinery: _lib_recession.py, the same as Figure 6 panel (d).
Inputs: the targeting cache built by _lib_targeting.py from hdf_v1_f4_m32 and gpdh_v1_m32.
Outputs: outputs/figures/duration_price.pdf; outputs/metrics/fig20_duration_histograms.json (bin edges,
histogram densities, and the summary: share affected, mean/median onset and duration).
Run: python scripts/exhibits/fig20_duration_histograms.py   (about 1 minute after the cache loads)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import math
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from hdf import paths
import _lib_targeting as common
import _lib_recession as rec

FIG_NAME = 'duration_price.pdf'
METRICS_NAME = 'fig20_duration_histograms.json'
N_BIN_EDGES = 10


def main():
    t0 = time.time()
    args = common.add_fit_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    inputs = common.setup_from_args(args)
    price_idx = inputs['price_idx']
    names = inputs['category_nice_names']

    probs = {'HDF': rec.price_change_probs(inputs['hdf_beta_draws'], price_idx),
             'GPDH': rec.price_change_probs(inputs['gpdh_beta_draws'], price_idx)}
    res = {m: [rec.onset_and_duration(p[i]) for i in range(len(price_idx))] for m, p in probs.items()}
    durs = {m: [d[2][d[0]] for d in r] for m, r in res.items()}       # durations of affected customers

    plot_indices = [i for i in range(len(price_idx)) if len(durs['HDF'][i]) or len(durs['GPDH'][i])]

    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.labelsize'] = 16
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16

    n_plots = len(plot_indices)
    n_cols = math.ceil(n_plots / 2)
    fig, axes = plt.subplots(nrows=2, ncols=n_cols, figsize=(4 * n_cols, 8), squeeze=False)
    flat_axes = axes.flatten()
    panels = []
    for idx, p in enumerate(plot_indices):
        ax = flat_axes[idx]
        dh, dg = durs['HDF'][p], durs['GPDH'][p]
        both = np.concatenate([dh, dg])
        x_min, x_max = both.min(), both.max()
        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5
        bins = np.linspace(x_min, x_max, N_BIN_EDGES)
        nh, _, _ = ax.hist(dh, bins=bins, density=True, alpha=0.5, label='HDF')
        ng, _, _ = ax.hist(dg, bins=bins, density=True, alpha=0.5, label='GPDH')
        # Panel idx is titled with category_nice_names[idx]; this is category p because every category
        # has affected customers (asserted below).
        ax.set_title(names[idx])
        ax.set_xlabel('Duration')
        ax.set_ylabel('Density')
        panels.append({'panel': names[idx], 'category_index': int(p), 'bin_edges': bins,
                       'density_hdf': nh, 'density_gpdh': ng,
                       'n_affected_hdf': int(len(dh)), 'n_affected_gpdh': int(len(dg)),
                       'summary_hdf': rec.summarize(*res['HDF'][p]),
                       'summary_gpdh': rec.summarize(*res['GPDH'][p])})
    assert plot_indices == list(range(len(price_idx))), plot_indices
    for j in range(n_plots, len(flat_axes)):
        flat_axes[j].axis('off')

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle('Histograms of Estimated Duration of Recession Effect\n(Price Sensitivity)', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_pdf = paths.figure_path(FIG_NAME)
    plt.savefig(out_pdf, bbox_inches='tight')

    out_json = paths.metrics_path(METRICS_NAME)
    rec.write_json(out_json, {
        'exhibit': 'Figure 20 (fig:duration_histograms)',
        'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit},
        'baseline_period': rec.PERIOD_START, 'affected_threshold': rec.AFFECTED_THRESHOLD,
        'recovery_threshold': rec.RECOVERY_THRESHOLD, 'n_customers': int(probs['HDF'].shape[1]),
        'panels': panels})
    print(f'wrote {out_pdf}\nwrote {out_json}')
    for p in panels:
        sh, sg = p['summary_hdf'], p['summary_gpdh']
        print(f"  {p['panel']:<13s} affected HDF {sh['frac_affected']:.4f} GPDH {sg['frac_affected']:.4f}; "
              f"mean duration HDF {sh['mean_duration']:.3f} GPDH {sg['mean_duration']:.3f}")
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
