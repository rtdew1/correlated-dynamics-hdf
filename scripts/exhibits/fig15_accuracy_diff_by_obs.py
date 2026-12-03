"""Figure 15 (fig:accuracy-diff-by-obs, Web Appendix): average holdout-accuracy difference HDF minus GPDH
across person-category pairs, binned by the person's number of training observations (bins of 50),
with standard-error bars and points sized by the number of pairs in each bin.

Web Appendix G, Full Prediction Statistics and Benchmark Comparisons.

Inputs: chains hdf_v1_f4_m32 and gpdh_v1_m32 (or the cache outputs/chains/setup_data.pkl built from them
by _lib_targeting.py) and data/cat.csv.

Definitions used for the figure:
  * prediction = argmax over brands of the posterior-mean choice probability, holdout quarters 44-47;
  * accuracy is computed per (person, category) pair with holdout purchases; pairs with no training
    purchase in that category are dropped (inner merge with the training counts);
  * "total observations" of a person = the sum of their training purchase counts over the categories
    that survive that merge, i.e. over categories in which they also purchase in the holdout. It is
    not the person's training count over all seven categories;
  * bins [0, 50), [50, 100), ..., [700, 750), closed on the left; pairs with 750 or more are not plotted;
  * error bar = standard deviation within the bin (n - 1 denominator) / sqrt(number of pairs).

Outputs: outputs/figures/accuracy_diff_by_total_obs_with_err.pdf and
outputs/metrics/accuracy_diff_by_total_obs_with_err.json.
Runtime: about 20 seconds from the cache.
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
from hdf import analysis
import _lib_elasticity as lib

MODELS = ('hdf', 'gpdh')
BIN_WIDTH = 50
BIN_EDGES = np.arange(0, 800, BIN_WIDTH)      # 15 bins of width 50, up to 750
OUT_NAME = 'accuracy_diff_by_total_obs_with_err'


def main():
    t0 = time.time()
    p = lib.add_common_args(argparse.ArgumentParser(description=__doc__.split('\n')[0]), models=MODELS)
    args = p.parse_args()
    inputs, source = lib.load_inputs(args, MODELS)
    nb = inputs['n_brands_per_cat']

    # ---- holdout predictions (pred() wants (draws, pars, periods, people)) ----
    fore = {}
    for m in MODELS:
        fore[m] = analysis.pred(X=inputs['X_test'], beta_draws=inputs[f'{m}_beta_draws'].transpose(0, 1, 3, 2),
                                n_brands_per_cat=nb, pd_idx=inputs['period_test'], id_idx=inputs['id_test'],
                                cat_idx=inputs['cat_test'], out='pred')
    fore_df = pd.DataFrame({'id': inputs['id_test'], 'cat': inputs['cat_test'], 'true_y': inputs['y_test'],
                            'hdf_pred': fore['hdf'], 'gpdh_pred': fore['gpdh']})

    # ---- person-category accuracies and counts ----
    fore_df['hdf_correct'] = (fore_df['hdf_pred'] == fore_df['true_y']).astype(float)
    fore_df['gpdh_correct'] = (fore_df['gpdh_pred'] == fore_df['true_y']).astype(float)
    accuracy_df = (fore_df.groupby(['id', 'cat'])[['hdf_correct', 'gpdh_correct']].mean()
                   .rename(columns={'hdf_correct': 'hdf_accuracy', 'gpdh_correct': 'gpdh_accuracy'}).reset_index())
    accuracy_df['accuracy_difference'] = accuracy_df['hdf_accuracy'] - accuracy_df['gpdh_accuracy']
    train_df = pd.DataFrame({'id': inputs['id_train'], 'cat': inputs['cat_train']})
    train_counts = train_df.groupby(['id', 'cat']).size().reset_index(name='train_counts')
    test_counts = fore_df.groupby(['id', 'cat']).size().reset_index(name='test_counts')
    result_df = accuracy_df.merge(train_counts, on=['id', 'cat']).merge(test_counts, on=['id', 'cat'])
    result_df = result_df.merge(result_df.groupby('id')['train_counts'].sum().rename('total_obs'), on='id')

    # ---- bins ----
    result_df['total_obs_bucket'] = pd.cut(result_df['total_obs'], bins=BIN_EDGES, right=False)
    g = result_df.groupby('total_obs_bucket', observed=False)['accuracy_difference']
    binned = pd.DataFrame({'bucket': g.mean().index.astype(str), 'accuracy_difference': g.mean().values,
                           'counts': g.size().values, 'std_dev': g.std().values})
    binned['std_err'] = binned['std_dev'] / np.sqrt(binned['counts'])

    # ---- plot ----
    sns.set(style="whitegrid")
    plt.figure(figsize=(12, 6))
    for i, row in binned.iterrows():
        plt.errorbar(i, row['accuracy_difference'], yerr=row['std_err'], fmt='o', markersize=row['counts'] / 50,
                     capsize=5, color='C0')
    plt.plot(binned['accuracy_difference'], '-o', label='Average Accuracy Difference', color='C0')
    plt.xticks(range(len(binned)), binned['bucket'], rotation=45, ha='right')
    plt.gca().tick_params(axis='x', which='major', pad=-5)
    plt.xlabel('Total Observations')
    plt.ylabel('Avg. Accuracy Difference (HDF - GPDH)')
    plt.title('')
    plt.tight_layout()
    fig_path = paths.figure_path(f'{OUT_NAME}.pdf')
    plt.savefig(fig_path)
    plt.close()

    # Not plotted: the same bins when "total observations" counts training purchases in all seven
    # categories (the wording of the paper's text), recorded so the two definitions can be compared.
    all_cat_total = train_df.groupby('id').size().rename('total_obs_all_categories')
    sens = result_df.merge(all_cat_total, on='id')
    sens['bucket_all'] = pd.cut(sens['total_obs_all_categories'], bins=BIN_EDGES, right=False)
    gs = sens.groupby('bucket_all', observed=False)['accuracy_difference']
    sensitivity = {'bucket': gs.mean().index.astype(str).tolist(), 'accuracy_difference': gs.mean().values,
                   'counts': gs.size().values,
                   'n_pairs_changing_bin': int((sens['bucket_all'].astype(str) != sens['total_obs_bucket'].astype(str)).sum())}

    beyond100 = binned['accuracy_difference'].values[2:]
    json_path = lib.write_json(f'{OUT_NAME}.json', {
        'exhibit': 'Figure 15 (fig:accuracy-diff-by-obs)',
        'quantity': 'mean over person-category pairs of holdout accuracy (HDF) minus holdout accuracy (GPDH), by bin of total training observations',
        'source': source,
        'n_pairs': int(len(result_df)), 'n_pairs_plotted': int(binned['counts'].sum()),
        'bins': binned.to_dict(orient='list'),
        'text_claims': {
            'below_50_bin_mean': float(binned['accuracy_difference'].iloc[0]),
            'bins_from_100_min': float(beyond100.min()), 'bins_from_100_max': float(beyond100.max()),
            'bins_from_100_n_outside_0_to_0.02': int(((beyond100 < 0) | (beyond100 > 0.02)).sum()),
        },
        'sensitivity_total_obs_all_categories': sensitivity,
        'n_draws': {m: int(inputs[f'{m}_beta_draws'].shape[0]) for m in MODELS},
    })
    print(binned.to_string())
    print(f'wrote {lib.rel(fig_path)} and {lib.rel(json_path)}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
