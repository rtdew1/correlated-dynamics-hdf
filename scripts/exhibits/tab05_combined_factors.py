"""Table 5: holdout performance of HDF with global, category and individual factors.

Exhibit
  Table 5 (label tab:combined_factors_performance, Web Appendix B > Predictive Results): overall holdout
  accuracy, precision and recall (all seven categories pooled) for 4 global factors plus 0-3 category and
  0-3 individual factors. Written to outputs/tables/tab05_combined_factors.tex (the table environment);
  values to outputs/metrics/tab05_combined_factors.json.

Rows and sources
  Top row (4, 0, 0): the main-text HDF, fit hdf_v1_f4_m32, overall metrics from metrics_hdf_v1_f4_m32.json,
      rounded to four decimals.
  Lower panel, first row (4, 0, 0): the same metrics, rounded the same way; the two rows are one estimation run.
  Lower panel, the four rows with category factors (4/1/0, 4/2/0, 4/3/0, 4/1/1): fits
      mcdh3_g4_{c1_i0,c2_i0,c3_i0,c1_i1}_bycat, overall metrics from outputs/metrics/full_metrics_<fit>.json
      (scripts/metrics/compute_full_metrics.py --fit <fit>), rounded to four decimals. If a fit's metrics file is
      missing, its row is typeset from the printed transcription and recorded with source 'printed'.
  Lower panel, the three rows with individual factors only (4/0/1, 4/0/2, 4/0/3): fits mcdh3_g4_c0_i{1,2,3},
      overall metrics from outputs/metrics/full_metrics_<fit>.json, rounded to four decimals.
      --individual-rows printed instead typesets them from the printed transcription
      reference/paper_metrics/table05_printed.json (source 'printed').
  Bold: the largest value in each column within the lower panel.
  The JSON lists which rows were regenerated from metrics and which were typeset (regenerated_rows, typeset_rows).

  The (4, 0, 0) rows read holdout_metrics_hdf_v1_f4_m32.json (compute_holdout_metrics.py) from --metrics-dir when
  present, else metrics_hdf_v1_f4_m32.json.

Run: PYTHONPATH=. python scripts/exhibits/tab05_combined_factors.py [--metrics-dir DIR] [--individual-rows refit|printed]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
from pathlib import Path
import json

from hdf import paths
import _lib_tables as L

HDF_V1_FILE = 'metrics_hdf_v1_f4_m32.json'
# Lower panel after the (4,0,0) row, in table order: the fits the final paper prints
DEFAULT_FITS = ['mcdh3_g4_c1_i0_bycat', 'mcdh3_g4_c2_i0_bycat', 'mcdh3_g4_c3_i0_bycat',
                'mcdh3_g4_c0_i1', 'mcdh3_g4_c0_i2', 'mcdh3_g4_c0_i3', 'mcdh3_g4_c1_i1_bycat']
INDIVIDUAL = {'mcdh3_g4_c0_i1', 'mcdh3_g4_c0_i2', 'mcdh3_g4_c0_i3'}   # no category factors
STATS = [('acc', 'accuracy'), ('prec', 'precision'), ('rec', 'recall')]
FITS_JSON = paths.REPO_ROOT / 'scripts' / 'fits' / 'fits.json'


def round4(x):
    return '%.4f' % x


def main():
    ap = L.add_metrics_dir_arg(argparse.ArgumentParser(description=__doc__.split('\n')[0]))
    ap.add_argument('--fits', nargs='+', default=DEFAULT_FITS,
                    help='mcdh_full fit ids for the lower panel after the (4,0,0) row, in table order')
    ap.add_argument('--individual-rows', choices=['refit', 'printed'], default='refit',
                    help='rows 4/0/1-4/0/3: from the metrics of fits mcdh3_g4_c0_i1-i3 (default) or '
                         'typeset from the printed transcription')
    args = ap.parse_args()
    fits = args.fits
    timer = L.Timer()
    inputs = []
    registry = {e['id']: e for e in L.load_json(FITS_JSON)['fits']}
    printed_path = L.REFERENCE_METRICS_DIR / 'table05_printed.json'
    printed = L.load_json(printed_path)['rows'] if printed_path.exists() else []

    v1_name = 'holdout_metrics_hdf_v1_f4_m32.json'
    if not (Path(args.metrics_dir) / v1_name).exists():
        v1_name = HDF_V1_FILE
    v1 = L.load_json(L.resolve_input(v1_name, args.metrics_dir, inputs))['overall']
    rows = [
        {'panel': 'top', 'fit': 'hdf_v1_f4_m32', 'g': 4, 'c': 0, 'i': 0, 'source': 'metrics',
         'values': v1, 'cells': {k: round4(v1[k]) for k, _ in STATS}, 'format': 'rounded'},
        {'panel': 'lower', 'fit': 'hdf_v1_f4_m32', 'g': 4, 'c': 0, 'i': 0, 'source': 'metrics',
         'values': v1, 'cells': {k: round4(v1[k]) for k, _ in STATS}, 'format': 'rounded'},
    ]

    def printed_row(fit, g, c, i, why):
        pr = [r for r in printed if r['panel'] == 'lower' and (r['global_f'], r['cat_f'], r['ind_f']) == (g, c, i)]
        if not pr:
            raise FileNotFoundError(f'{fit}: {why}, and no printed row to fall back on')
        cells = {k: pr[0][name] for k, name in STATS}
        print(f'  {fit}: {why}; row typeset from table05_printed.json', flush=True)
        return {'panel': 'lower', 'fit': fit, 'g': g, 'c': c, 'i': i, 'source': 'printed',
                'values': {k: float(v) for k, v in cells.items()}, 'cells': cells, 'format': 'printed'}

    for fit in fits:
        e = registry[fit]
        g, c, i = e['n_global_f'], e['n_cat_f'], e['n_ind_f']
        if fit in INDIVIDUAL and args.individual_rows == 'printed':
            rows.append(printed_row(fit, g, c, i, '--individual-rows printed'))
            continue
        path = L.resolve_input(f'full_metrics_{fit}.json', args.metrics_dir, inputs)
        if path is not None:
            m = L.load_json(path)
            vals = m['overall']
            rows.append({'panel': 'lower', 'fit': fit, 'g': g, 'c': c, 'i': i, 'source': 'metrics',
                         'values': vals, 'cells': {k: round4(vals[k]) for k, _ in STATS}, 'format': 'rounded'})
        elif fit in INDIVIDUAL:
            raise FileNotFoundError(f'no metrics for {fit} (run scripts/metrics/compute_full_metrics.py --fit {fit})')
        else:
            rows.append(printed_row(fit, g, c, i, 'no metrics file (chain not placed here)'))

    lower = [r for r in rows if r['panel'] == 'lower']
    best = {k: max(range(len(lower)), key=lambda j: lower[j]['values'][k]) for k, _ in STATS}

    def line(r, bold_keys):
        cells = [('\\textbf{%s}' % r['cells'][k]) if k in bold_keys else r['cells'][k] for k, _ in STATS]
        return f"{r['g']} & {r['c']} & {r['i']} & " + ' & '.join(cells) + ' \\\\'

    body = ['  ' + line(rows[0], ()), '  \\midrule']
    for j, r in enumerate(lower):
        shade = '\\rowcolor{gray!6}' if j % 2 == 0 else ''
        body.append('  ' + shade + line(r, [k for k, _ in STATS if best[k] == j]))
    tex = '\n'.join([
        '\\begin{table}[htbp]',
        '  \\centering',
        '  \\begin{tabular}{cccccc}',
        '  \\toprule',
        '  Global & Category & Indiv. & \\multicolumn{3}{c}{Performance Metrics} \\\\',
        '  Factors & Factors  & Factors  & Accuracy & Precision & Recall \\\\',
        '  \\midrule',
        *body,
        '  \\bottomrule',
        '  \\end{tabular}',
        '  \\caption{Combined table showing the average performance of the HDF model with differing numbers of '
        'global, category, and individual-level factors. Bold numbers are the best performing specifications for '
        'each statistic within the lower panel. The top row is the four-factor model of the main text; the first '
        'row of the lower panel repeats that specification within this experiment. The two rows report the same '
        'estimation run.}',
        '  \\label{tab:combined_factors_performance}',
        '\\end{table}',
    ]) + '\n'
    L.write_text(paths.table_path('tab05_combined_factors.tex'), tex)
    runtime = timer.elapsed()
    L.write_json(paths.metrics_path('tab05_combined_factors.json'), {
        'exhibit': 'Table 5 (tab:combined_factors_performance)',
        'individual_rows': args.individual_rows,
        'regenerated_rows': [f"{r['panel']} {r['g']}/{r['c']}/{r['i']} ({r['fit']})" for r in rows if r['source'] == 'metrics'],
        'typeset_rows': [f"{r['panel']} {r['g']}/{r['c']}/{r['i']} ({r['fit']})" for r in rows if r['source'] == 'printed'],
        'script': 'scripts/exhibits/tab05_combined_factors.py',
        'inputs': inputs,
        'rows': rows,
        'n_rows_regenerated': sum(r['source'] == 'metrics' for r in rows),
        'n_rows_printed_fallback': sum(r['source'] == 'printed' for r in rows),
        'note': 'top row and lower-panel first row: the same hdf_v1_f4_m32 metrics, both rounded to four decimals; '
                'the other rows from their refits (scripts/fits/fits.json); bold = column maximum within the lower '
                'panel',
        'runtime_s': runtime,
    })
    timer.report()


if __name__ == '__main__':
    main()
