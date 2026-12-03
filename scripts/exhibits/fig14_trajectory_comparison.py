"""Figure 14 (fig:trajectory_comparison): posterior median and 95% interval of the sensitivity
trajectories estimated by HDF, GPDH and CML for four randomly chosen consumers (columns) and four
brand-intercept parameters (rows).

Web Appendix G, Full Prediction Statistics and Benchmark Comparisons.
Selection: the consumers shown (1146, 174, 2487, 709) are drawn with NumPy's legacy generator,
np.random.RandomState(4).choice(n_people, 4); np.random.default_rng would pick other consumers. The
parameters are fixed by hand: indices [4, 18, 11, 0] (Paper Towels - Brawny, Cereal - Kashi,
Toilet Paper - Kleenex, Coffee - Maxwell).
Inputs: the targeting cache built by _lib_targeting.py from hdf_v1_f4_m32, gpdh_v1_m32 and cml_v1.
Outputs: outputs/figures/comparison_estimates_random_pars.pdf; outputs/metrics/fig14_trajectory_comparison.json
(median, 2.5% and 97.5% trajectories per model, parameter and consumer).
Run: python scripts/exhibits/fig14_trajectory_comparison.py   (seconds after the cache loads)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from hdf import paths
import _lib_targeting as common
from _lib_recession import write_json

SEED = 4                       # legacy RandomState seed that selects the four consumers
NUM_PEOPLE = 4
PARAMS = [4, 18, 11, 0]        # chosen by hand
FIG_NAME = 'comparison_estimates_random_pars.pdf'
METRICS_NAME = 'fig14_trajectory_comparison.json'
MODELS = [('HDF', 'hdf_beta_draws', 'blue', '-'),
          ('GPDH', 'gpdh_beta_draws', 'red', '--'),
          ('CML', 'cml_beta_draws', 'green', '-.')]


def main():
    t0 = time.time()
    args = common.add_fit_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    inputs = common.setup_from_args(args)
    n_draws, n_params, n_people, n_time = inputs['hdf_beta_draws'].shape
    people = np.random.RandomState(SEED).choice(n_people, NUM_PEOPLE)
    names = inputs['brand_par_names']

    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.labelsize'] = 16
    plt.rcParams['xtick.labelsize'] = 16
    plt.rcParams['ytick.labelsize'] = 16

    time_points = np.arange(1, n_time + 1)
    fig, axes = plt.subplots(len(PARAMS), NUM_PEOPLE, figsize=(7 * NUM_PEOPLE, 4 * len(PARAMS)),
                             sharex=True, sharey=False)
    curves = []
    handles = labels = None
    for i, param in enumerate(PARAMS):
        for j, person in enumerate(people):
            ax = axes[i, j]
            rec = {'parameter_index': int(param), 'parameter': str(names[param]), 'person': int(person)}
            for label, key, color, ls in MODELS:
                med, lo, hi = common.compute_summary_stats(inputs[key][:, param, person, :])
                ax.plot(time_points, med, color=color, linestyle=ls, label=label)
                ax.fill_between(time_points, lo, hi, color=color, alpha=0.2, label='_nolegend_')
                rec[label] = {'median': med, 'lower': lo, 'upper': hi}
            curves.append(rec)
            if i == 0:
                ax.set_title(f'Person {person}', fontsize=20)
            if j == 0:
                ax.set_ylabel(names[param], fontsize=20)
            if i == len(PARAMS) - 1:
                ax.set_xlabel('Time', fontsize=20)
            if i == 0 and j == 0:
                handles, labels = ax.get_legend_handles_labels()

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.85, 0.5), borderaxespad=0, fontsize=20)
    out_pdf = paths.figure_path(FIG_NAME)
    plt.savefig(out_pdf, bbox_inches='tight')

    out_json = paths.metrics_path(METRICS_NAME)
    write_json(out_json, {'exhibit': 'Figure 14 (fig:trajectory_comparison)',
                          'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit, 'cml': args.cml_fit},
                          'seed': SEED, 'generator': 'numpy.random.RandomState',
                          'people': people, 'parameters': PARAMS,
                          'parameter_names': [str(names[p]) for p in PARAMS],
                          'time_points': time_points, 'curves': curves})
    print(f'people {people.tolist()}; parameters {[str(names[p]) for p in PARAMS]}')
    print(f'wrote {out_pdf}\nwrote {out_json}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
