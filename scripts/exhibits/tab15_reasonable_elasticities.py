"""Table 15 (tab:reasonable_elas), Web Appendix J, Aggregate Elasticity Dynamics: Difference in Rates of
Reasonable Elasticities, HDF minus GPDH, by category.

A customer's price-sensitivity trajectory is "reasonable" when it never goes above zero over the 44
training quarters (periods 0-43). Row 1 judges the posterior-mean trajectory; row 2 judges the upper end
of the 95% interval (97.5% quantile over draws), i.e. the whole interval stays below zero. Entries are
the share of all 3,292 customers with a reasonable trajectory under HDF minus the same share under GPDH,
in percentage points.

Only the training periods are used ([..., :44]); the holdout quarters 44-47 are left out.
Inputs: the targeting cache built by _lib_targeting.py from hdf_v1_f4_m32 and gpdh_v1_m32.
Outputs: outputs/tables/tab15_reasonable_elasticities.tex (the tabular the paper prints);
outputs/metrics/tab15_reasonable_elasticities.json (unrounded values and both models' shares).
Run: python scripts/exhibits/tab15_reasonable_elasticities.py   (about 1 minute after the cache loads)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import time

import numpy as np

from hdf import paths
import _lib_targeting as common
from _lib_recession import write_json

TRAIN_PERIODS = 44
UPPER_Q = 0.975
# column order and labels of the printed table
COLUMNS = [('Cereal', 'Cereal'), ('Coffee', 'Coffee'), ('Ketchup', 'Ketchup'), ('Mustard', 'Mustard'),
           ('Paper Towels', 'PT'), ('Soda', 'Soda'), ('Toilet Paper', 'TP')]


def fmt(pct):
    s = f'{pct:.1f}'
    return ('0.0' if s == '-0.0' else s) + r'\%'


def main():
    t0 = time.time()
    args = common.add_fit_args(argparse.ArgumentParser(description=__doc__.splitlines()[0])).parse_args()
    inputs = common.setup_from_args(args)
    price_idx = inputs['price_idx']
    cats = inputs['category_nice_names']

    shares = {}
    for m, key in (('HDF', 'hdf_beta_draws'), ('GPDH', 'gpdh_beta_draws')):
        b = inputs[key][:, price_idx, :, :TRAIN_PERIODS]                      # draws, 7, people, 44
        mean_gt0 = (b.mean(axis=0) > 0).sum(axis=2) / TRAIN_PERIODS          # share of periods above zero
        upper_gt0 = (np.quantile(b, UPPER_Q, axis=0) > 0).sum(axis=2) / TRAIN_PERIODS
        shares[m] = {'mean_never_above_zero': (mean_gt0 == 0).mean(axis=1),
                     'upper_never_above_zero': (upper_gt0 == 0).mean(axis=1)}
    row_mean = 100 * (shares['HDF']['mean_never_above_zero'] - shares['GPDH']['mean_never_above_zero'])
    row_upper = 100 * (shares['HDF']['upper_never_above_zero'] - shares['GPDH']['upper_never_above_zero'])

    by_name = {cats[i]: i for i in range(len(cats))}
    order = [by_name[c] for c, _ in COLUMNS]
    tex = '\n'.join([
        r'\begin{tabular}{@{}lclccccc@{}}',
        r'\toprule',
        r' HDF \% - GPDH \%& ' + ' & '.join(lab for _, lab in COLUMNS) + r' \\',
        r'\midrule',
        r'{Posterior Mean $< 0$}& ' + ' & '.join(fmt(row_mean[i]) for i in order) + r' \\',
        r'{95\% Interval $ < 0$}& ' + ' & '.join(fmt(row_upper[i]) for i in order) + r' \\',
        r'\bottomrule',
        r'\end{tabular}%', ''])
    out_tex = paths.table_path('tab15_reasonable_elasticities.tex')
    out_tex.write_text(tex)

    out_json = paths.metrics_path('tab15_reasonable_elasticities.json')
    write_json(out_json, {
        'exhibit': 'Table 15 (tab:reasonable_elas)',
        'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit},
        'periods': f'0-{TRAIN_PERIODS - 1} (training)', 'upper_quantile': UPPER_Q,
        'units': 'percentage points, HDF share minus GPDH share',
        'rows': {'posterior_mean_below_zero': {cats[i]: float(row_mean[i]) for i in order},
                 'interval_below_zero': {cats[i]: float(row_upper[i]) for i in order}},
        'shares': {m: {k: {cats[i]: float(v[i]) for i in order} for k, v in s.items()}
                   for m, s in shares.items()}})
    print(tex)
    print(f'wrote {out_tex}\nwrote {out_json}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
