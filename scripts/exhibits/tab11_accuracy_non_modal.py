"""Table 11: holdout accuracy on non-modal choices, HDF versus CML.

Exhibit
  Table 11 (label tab:acc_non_modal, Web Appendix G): for each category (columns in the paper's alphabetical
  order: Cereal, Coffee, Ketchup, Mustard, PT = paper towels, Soda, TP = toilet paper), the share of non-modal
  holdout purchases that HDF and CML predict correctly. Written to outputs/tables/tab11_accuracy_non_modal.tex
  (the table environment, with the regenerated values); the values of every variant and the cell-by-cell comparison
  with the printed table to outputs/metrics/tab11_accuracy_non_modal.json. The printed cells are transcribed in
  reference/paper_metrics/table11_printed.json, which this script only reads.

Definition (primary, 'factual_excl_no_train')
  Within a category, a person's modal brand is the brand they bought most often over the training quarters 1-44
  (ties go to the lowest brand index, np.bincount(...).argmax()). A holdout purchase (quarters 45-48) is non-modal
  when the chosen brand differs from the person's modal brand; persons with no training purchase in the category
  have no modal brand and their holdout purchases are left out. The prediction for a purchase is the argmax of the
  posterior-mean choice probability at the observed prices and promotions
  (hdf.analysis.counterfactual_choice_probs with price_change=1 and promo_idx=None, i.e. no counterfactual change).
  Accuracy = share of non-modal holdout purchases predicted correctly.
Variant also reported
  'factual_incl_no_train': as above, but purchases by persons with no training purchase in the category count as
      non-modal.

Inputs: outputs/chains/setup_data.pkl, the cache of the posterior coefficient draws of fits hdf_v1_f4_m32 and
cml_v1 (200 draws each) and the processed data, loaded with scripts/exhibits/_lib_targeting.py;
reference/paper_metrics/table11_printed.json for the comparison.

Run: PYTHONPATH=. python scripts/exhibits/tab11_accuracy_non_modal.py [--fits hdf_v1_f4_m32 cml_v1] [--metrics-dir DIR]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse

import numpy as np

from hdf import paths, analysis
import _lib_tables as L
import _lib_targeting as targeting

N_TRAIN_PERIODS = 44
FIT_TO_DRAWS = {'hdf_v1_f4_m32': ('HDF', 'hdf_beta_draws'), 'cml_v1': ('CML', 'cml_beta_draws')}
COLUMNS = [('Cereal', 'Cereal'), ('Coffee', 'Coffee'), ('Ketchup', 'Ketchup'), ('Mustard', 'Mustard'),
           ('PT', 'Paper Towels'), ('Soda', 'Soda'), ('TP', 'Toilet Paper')]
PRIMARY = 'factual_excl_no_train'


def main():
    ap = L.add_metrics_dir_arg(argparse.ArgumentParser(description=__doc__.split('\n')[0]))
    ap.add_argument('--fits', nargs='+', default=['hdf_v1_f4_m32', 'cml_v1'],
                    help='fits whose cached draws are scored (rows of the table, in order)')
    args = ap.parse_args()
    timer = L.Timer()
    inputs = [{'name': 'setup_data.pkl', 'path': L.rel(paths.CHAINS_DIR / 'setup_data.pkl'), 'source': 'cache'}]
    print('input setup_data.pkl: cache of the v1 chains', flush=True)
    sv = targeting.setup(use_pickle=True)
    data, nbpc = sv['data'], sv['n_brands_per_cat']
    n_cats = len(nbpc)
    y_all, cat_all = np.asarray(data['y']), np.asarray(data['cat'])
    n_people = sv['hdf_beta_draws'].shape[2]

    variants = ['factual_excl_no_train', 'factual_incl_no_train']
    res = {v: {} for v in variants}
    counts = {}
    for fit in args.fits:
        model, key = FIT_TO_DRAWS[fit]
        draws = sv[key]
        for v in variants:
            res[v][model] = {}
        for c in range(n_cats):
            cname = L.CATEGORIES[c]
            _, pd_idx, id_idx, _ = analysis.extract_cat_data(c, n_cats, nbpc, data, draws)
            y = y_all[cat_all == c]
            test = pd_idx >= N_TRAIN_PERIODS
            modal = np.full(n_people, -1)
            for pid in np.unique(id_idx[~test]):
                modal[pid] = np.bincount(y[(~test) & (id_idx == pid)]).argmax()
            nm_incl = test & (y != modal[id_idx])
            nm_excl = nm_incl & (modal[id_idx] >= 0)
            pred = np.argmax(analysis.counterfactual_choice_probs(c, 0, 1, 0, n_cats, nbpc, data, draws), axis=1)
            res['factual_excl_no_train'][model][cname] = float((pred[nm_excl] == y[nm_excl]).mean())
            res['factual_incl_no_train'][model][cname] = float((pred[nm_incl] == y[nm_incl]).mean())
            counts[cname] = {'holdout': int(test.sum()), 'non_modal_excl_no_train': int(nm_excl.sum()),
                             'non_modal_incl_no_train': int(nm_incl.sum())}
            print(f'{model} {cname:13s} n_nonmodal={int(nm_excl.sum()):6d} '
                  + ' '.join(f'{v}={res[v][model][cname]:.3f}' for v in variants)
                  + f' [{timer.elapsed():.0f}s]', flush=True)

    printed_path = L.resolve_input('table11_printed.json', args.metrics_dir, inputs)
    printed = L.load_json(printed_path)['rows'] if printed_path else {}
    comparison = []
    for model in [FIT_TO_DRAWS[f][0] for f in args.fits]:
        for col, cname in COLUMNS:
            pr = printed.get(model, {}).get(col)
            row = {'cell': f'{model} {col}', 'printed': pr}
            for v in variants:
                row[v] = '%.3f' % res[v][model][cname]
            row['regenerated'] = row[PRIMARY]
            row['match'] = (pr == row[PRIMARY]) if pr is not None else None
            row['diff_points'] = round(100 * (res[PRIMARY][model][cname] - float(pr)), 2) if pr is not None else None
            comparison.append(row)

    body = []
    for model in [FIT_TO_DRAWS[f][0] for f in args.fits]:
        body.append(f'    {model:<5} & ' + ' & '.join('%.3f' % res[PRIMARY][model][cname] for _, cname in COLUMNS)
                    + ' \\\\')
    tex = '\n'.join([
        '\\begin{table}[htbp]',
        '    \\centering',
        '    \\resizebox{0.65\\textwidth}{!}{',
        '    \\begin{tabular}{lccccccc}',
        '    \\hline',
        '     & ' + ' & '.join(col for col, _ in COLUMNS) + ' \\\\',
        '    \\hline',
        *body,
        '    \\hline',
        '    \\end{tabular}}',
        '    \\tcaption{Predictive accuracy for predicting non-modal choice.}{We compare the accuracy of HDF, a dynamic '
        'heterogeneity specification, versus CML, a static heterogeneity specification in predicting brand choice in '
        'the holdout period for individuals who chose a brand that is different than their modal training choice.}',
        '    \\label{tab:acc_non_modal}',
        '\\end{table}',
    ]) + '\n'
    L.write_text(paths.table_path('tab11_accuracy_non_modal.tex'), tex)
    runtime = timer.elapsed()
    L.write_json(paths.metrics_path('tab11_accuracy_non_modal.json'), {
        'exhibit': 'Table 11 (tab:acc_non_modal)',
        'script': 'scripts/exhibits/tab11_accuracy_non_modal.py',
        'inputs': inputs,
        'fits': args.fits,
        'primary_variant': PRIMARY,
        'definition': ('modal brand = most frequent brand over training quarters 1-44 within the category (ties to '
                       'the lowest brand index); non-modal holdout purchase = chosen brand differs from it; persons '
                       'without a training purchase in the category excluded; prediction = argmax of the posterior-'
                       'mean choice probability at observed prices and promotions; accuracy = share correct'),
        'values': res,
        'counts': counts,
        'comparison': comparison,
        'hdf_above_cml_every_category': {v: all(res[v]['HDF'][c] > res[v]['CML'][c] for c in L.CATEGORIES)
                                         for v in variants} if {'HDF', 'CML'} <= set(res[PRIMARY]) else None,
        'runtime_s': runtime,
    })
    timer.report()


if __name__ == '__main__':
    main()
