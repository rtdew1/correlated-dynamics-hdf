"""Table 8: summary of each category's purchasing data (Web Appendix F, Data Summary).

Exhibit
  Table 8 (label tab:data-summary): # purchases, # customers, # brands, and the mean and SD of price and of
  promotion, by category. Written to outputs/tables/tab08_data_summary.tex (the table environment); values and
  the candidate count definitions to outputs/metrics/tab08_data_summary.json.

Sources and definitions (input: data/cat.csv only)
  # Brands: n_brands_per_cat from hdf.data_processing.process().
  Price and Promo, mean and SD: over the TRAINING quarters (1-44; 0-indexed period < 44) of process() output,
      pooling every row of the category and every brand column of that category in X
      (X_train[cat == c, brands of c, feature].mean() / .std(), numpy population SD).
  # Purchases and # Customers: the table prints PURCHASES_DEF and CUSTOMERS_DEF (rows after process(), and
      distinct panelists with any such row, over all quarters). The script also computes the alternative count
      definitions below and records all of them in the JSON:
        rows_raw_all / rows_raw_train       rows of cat.csv in the category (composite brand sub_id 0 included)
        rows_all / rows_train               rows after process() (composite brand dropped), all / training quarters
        trips_all / trips_train             distinct (PANID, WEEK) among process() rows
        cust_raw_all                        distinct panelists with any cat.csv row in the category
        cust_all / cust_train               distinct panelists with any process() row in the category, all / training
        cust_rule_all                       cust_all restricted to panelists meeting the paper's sample rule
                                            (active, in any category, in quarters 1-6 and in quarters 43-48)

Run: PYTHONPATH=. python scripts/exhibits/tab08_data_summary.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse

import numpy as np
import pandas as pd

from hdf import paths, data_processing
import _lib_tables as L

N_TRAIN_PERIODS = 44
PURCHASES_DEF = 'rows_all'
CUSTOMERS_DEF = 'cust_all'

# Layout of the printed table: column widths of the header, label column width; shaded rows wrap each cell
# in \cellcolor{gray!6}{...} (20 extra characters). WIDTH_FIX and TRAILING reproduce two spacing
# irregularities of the printed table, so the .tex matches it character for character.
HEADER = ('                        & Coffee    & Paper Towels & Soda      & Toilet Tissue & Cereal    '
          '& Mustard  & Ketchup \\\\')
COL_W = [10, 13, 10, 14, 10, 9, 8]
LABEL_W = 15
WIDTH_FIX = {('# Brands', 2): -1}          # Soda's # Brands cell is one space short in the paper
TRAILING = {'# Purchases': ' '}           # the # Purchases row ends with '\\ '
ROWS = [('# Purchases', True), ('# Customers', False), ('# Brands', True),
        ('Price: Mean', False), ('Price: SD', True), ('Promo: Mean', False), ('Promo: SD', True)]


def tex_row(label, cells, shaded):
    lab = label.replace('#', '\\#')
    if shaded:
        lab = '\\cellcolor{gray!6}{' + lab + '}'
    out = '  ' + lab.ljust(LABEL_W + (20 if shaded else 0))
    for j, c in enumerate(cells):
        w = COL_W[j] + (20 if shaded else 0) + WIDTH_FIX.get((label, j), 0)
        c = ('\\cellcolor{gray!6}{' + c + '}') if shaded else c
        out += '& ' + c.ljust(w)
    return out + '\\\\' + TRAILING.get(label, '')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.parse_args()
    timer = L.Timer()
    print('input data/cat.csv', flush=True)
    data, n_brands = data_processing.process(str(paths.CAT_CSV))
    n_cats = len(n_brands)
    X, cat, period, pid = data['X'], data['cat'], data['period'], data['id']
    train = period < N_TRAIN_PERIODS
    starts = np.concatenate([[0], np.cumsum(n_brands)[:-1]])

    price_mean, price_sd, promo_mean, promo_sd = [], [], [], []
    for c in range(n_cats):
        Xc = X[train & (cat == c), starts[c]:starts[c] + n_brands[c]]
        price_mean.append(float(Xc[:, :, 0].mean())); price_sd.append(float(Xc[:, :, 0].std()))
        promo_mean.append(float(Xc[:, :, 1].mean())); promo_sd.append(float(Xc[:, :, 1].std()))

    # Candidate count definitions, from the raw file (cat.csv columns: PANID, WEEK, sub_id, Quarter, category_id, id)
    raw = pd.read_csv(paths.CAT_CSV, usecols=['PANID', 'WEEK', 'sub_id', 'Quarter', 'category_id', 'id'])
    raw['category_id'] -= 1
    proc = raw[raw['sub_id'] != 0]
    active_start = set(raw.loc[raw['Quarter'] <= 6, 'id']); active_end = set(raw.loc[raw['Quarter'] >= 43, 'id'])
    rule_ids = active_start & active_end
    cand = {k: [] for k in ['rows_raw_all', 'rows_raw_train', 'rows_all', 'rows_train', 'trips_all', 'trips_train',
                            'cust_raw_all', 'cust_all', 'cust_train', 'cust_rule_all']}
    for c in range(n_cats):
        r, p = raw[raw['category_id'] == c], proc[proc['category_id'] == c]
        rt, pt = r[r['Quarter'] <= N_TRAIN_PERIODS], p[p['Quarter'] <= N_TRAIN_PERIODS]
        cand['rows_raw_all'].append(len(r)); cand['rows_raw_train'].append(len(rt))
        cand['rows_all'].append(len(p)); cand['rows_train'].append(len(pt))
        cand['trips_all'].append(int(p[['PANID', 'WEEK']].drop_duplicates().shape[0]))
        cand['trips_train'].append(int(pt[['PANID', 'WEEK']].drop_duplicates().shape[0]))
        cand['cust_raw_all'].append(int(r['id'].nunique())); cand['cust_all'].append(int(p['id'].nunique()))
        cand['cust_train'].append(int(pt['id'].nunique()))
        cand['cust_rule_all'].append(int(len(set(p['id']) & rule_ids)))
    # consistency: process() rows equal the raw rows without the composite brand
    assert cand['rows_all'] == [int((cat == c).sum()) for c in range(n_cats)]
    print('candidate counts by category (Coffee, Paper Towels, Soda, Toilet Paper, Cereal, Mustard, Ketchup):')
    for k, v in cand.items():
        print(f'  {k:15s} {v}')
    print(f'  panelists in cat.csv: {raw["id"].nunique()}; meeting the sample rule: {len(rule_ids)}')

    cells = {
        '# Purchases': [f'{v:,}' for v in cand[PURCHASES_DEF]],
        '# Customers': [f'{v:,}' for v in cand[CUSTOMERS_DEF]],
        '# Brands': [str(int(b)) for b in n_brands],
        'Price: Mean': ['%.2f' % v for v in price_mean], 'Price: SD': ['%.2f' % v for v in price_sd],
        'Promo: Mean': ['%.2f' % v for v in promo_mean], 'Promo: SD': ['%.2f' % v for v in promo_sd],
    }
    body = [tex_row(label, cells[label], shaded) for label, shaded in ROWS]
    tex = '\n'.join([
        '\\begin{table}[!ht]',
        "  \\caption{\\label{tab:data-summary} Summary of each category's purchasing data.}",
        '  \\centering',
        '  \\begin{adjustbox}{center}',
        '  \\begin{tabular}{lrrrrrrr}',
        '  \\toprule',
        HEADER,
        '  \\midrule',
        *body,
        '  \\bottomrule',
        '  \\end{tabular}',
        '  \\end{adjustbox}',
        '\\end{table}',
    ]) + '\n'
    L.write_text(paths.table_path('tab08_data_summary.tex'), tex)
    runtime = timer.elapsed()
    L.write_json(paths.metrics_path('tab08_data_summary.json'), {
        'exhibit': 'Table 8 (tab:data-summary)',
        'script': 'scripts/exhibits/tab08_data_summary.py',
        'inputs': [{'name': 'cat.csv', 'path': 'data/cat.csv', 'source': 'data'}],
        'categories': L.CATEGORIES,
        'n_brands': [int(b) for b in n_brands],
        'price_mean': price_mean, 'price_sd': price_sd, 'promo_mean': promo_mean, 'promo_sd': promo_sd,
        'price_promo_sample': 'training quarters 1-44, all brand columns of the category pooled; numpy population SD',
        'count_candidates': cand,
        'purchases_definition': PURCHASES_DEF,
        'customers_definition': CUSTOMERS_DEF,
        'n_panelists': int(raw['id'].nunique()),
        'n_panelists_meeting_sample_rule': len(rule_ids),
        'cells': cells,
        'runtime_s': runtime,
    })
    timer.report()


if __name__ == '__main__':
    main()
