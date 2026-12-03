"""Tables 2 and 9: holdout predictive performance by category, for HDF, HDF-AR(1), HDF-RW, CML, GPDH and NF.

Exhibits
  Table 2  (label table:performance_metrics_by_category_acc_only, main text, 3 Predictive Validity >
           Category-level Predictive Performance): holdout accuracy by model and category.
           Written to outputs/tables/tab02_performance_by_category.tex (the table environment).
  Table 9 (label table:performance_metrics_by_category, Web Appendix G, the paper's
           \\input{full_prediction_results}): accuracy, precision and recall by model and category.
           Written to outputs/tables/full_prediction_results.tex (the whole \\input file).
  Values for both: outputs/metrics/tab02_performance_by_category.json.

Metric definitions (as in scripts/metrics/compute_dfa_metrics.py and hdf.analysis.get_metrics): for each
holdout purchase (quarters 45-48, 0-indexed periods 44-47), the predicted brand is the argmax of the
posterior-mean choice probability; accuracy is the share predicted correctly within a category;
precision and recall are macro averages over the category's brands (sklearn, average='macro').
Values are printed to four decimals (Python round-half-even on the binary value). Bold marks the
largest unrounded value in each row across all six models.

Inputs (each read from --metrics-dir, default outputs/metrics, else reference/paper_metrics). For the five
chain-based columns, holdout_metrics_<fit id>.json (scripts/metrics/compute_holdout_metrics.py) in --metrics-dir is
used when present, else the file named below, so a tree of regenerated metrics never falls back to the paper's:
  HDF        metrics_hdf_v1_f4_m32.json   (fit hdf_v1_f4_m32; compute_dfa_metrics.py --fit hdf_v1_f4_m32 --kernel matern32
                                             writes the same quantities as dfa_metrics_hdf_v1_f4_m32.json)
  HDF-AR(1)  dfa_metrics_m12.json           (fit hdf_m12_dfa)
  HDF-RW     dfa_metrics_rw.json            (fit hdf_rw_dfa)
  CML        metrics_cml_v1.json      (fit cml_v1)
  GPDH       metrics_gpdh_v1_m32.json     (fit gpdh_v1_m32)
  NF         donnelly_results.txt           (fit nf1_donnelly: Donnelly et al. 2021 nested-factorization code, run
                                             by a coauthor; only this results file exists; categories numbered 1-7)
The layout reproduces the paper's typeset Table 2 and full_prediction_results.tex.

--models LABEL=FIT_ID ... tabulates other fits instead, in the order given, under the column labels given:
each fit's holdout_metrics_<FIT_ID>.json (scripts/metrics/compute_holdout_metrics.py) is read from
--metrics-dir, with no fallback; the first column is highlighted and set off by a rule, and the captions say
only what the table shows. The simulated example uses it for its three fits.

Run: PYTHONPATH=. python scripts/exhibits/tab02_performance_by_category.py [--metrics-dir DIR]
     [--models HDF=sim_hdf_f4 CML=sim_cml GPDH=sim_gpdh]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
from pathlib import Path

from hdf import paths
import _lib_tables as L

MODELS = ['HDF', 'HDF-AR(1)', 'HDF-RW', 'CML', 'GPDH', 'NF']
METRIC_FILES = {
    'HDF': 'metrics_hdf_v1_f4_m32.json',
    'HDF-AR(1)': 'dfa_metrics_m12.json',
    'HDF-RW': 'dfa_metrics_rw.json',
    'CML': 'metrics_cml_v1.json',
    'GPDH': 'metrics_gpdh_v1_m32.json',
}
FIT_IDS = {'HDF': 'hdf_v1_f4_m32', 'HDF-AR(1)': 'hdf_m12_dfa', 'HDF-RW': 'hdf_rw_dfa',
           'CML': 'cml_v1', 'GPDH': 'gpdh_v1_m32'}
NF_FILE = 'donnelly_results.txt'
STATS = [('acc', 'Accuracy'), ('prec', 'Precision'), ('rec', 'Recall')]

# Row prefixes of full_prediction_results.tex, as typeset in the paper (shaded rows alternate).
T10_FIRST_PREFIX = {
    'Coffee': '  \\rowcolor{gray!6} Coffee',
    'Paper Towels': '          Paper Towels',
    'Soda': '  \\rowcolor{gray!6} Soda  ',
    'Toilet Paper': '       Toilet Paper ',
    'Cereal': '  \\rowcolor{gray!6} Cereal',
    'Mustard': '                 Mustard',
    'Ketchup': '  \\rowcolor{gray!6} Ketchup',
}


def t10_cont_prefix(cat):
    """Continuation rows (Precision, Recall) blank the category name but keep its width and shading."""
    first = T10_FIRST_PREFIX[cat]
    tag = '\\rowcolor{gray!6}'
    if tag in first:
        head, tail = first.split(tag)
        return head + tag + ' ' * len(tail)
    return ' ' * len(first)


def read_nf(path):
    """donnelly_results.txt: header line, then 'k  acc  prec  rec' for categories k = 1..7."""
    out = {}
    with open(path) as f:
        lines = [l.split() for l in f.read().splitlines()[1:] if l.strip()]
    for parts in lines:
        k = int(parts[0]) - 1
        out[k] = {'acc': float(parts[1]), 'prec': float(parts[2]), 'rec': float(parts[3])}
    return out


def cells(values):
    """Four-decimal cells with the row maximum in bold."""
    best = max(range(len(values)), key=lambda i: values[i])
    return [('\\textbf{%.4f}' % v) if i == best else ('%.4f' % v) for i, v in enumerate(values)]


def custom_colspec(models):
    """Column specification for a --models table: the first model highlighted and set off by a rule."""
    return '>{\\columncolor{green!10}}c|' + 'c' * (len(models) - 1)


def table2_tex(vals, models=None):
    """Table 2; models=None is the paper's six columns and caption, a list is a --models table."""
    custom = models is not None
    models = models if custom else MODELS
    rows = []
    for c, cat in enumerate(L.CATEGORIES):
        rows.append(f'  {cat:<14}& ' + ' & '.join(cells([vals[m][c]['acc'] for m in models])) + ' \\\\')
    colspec = ('l' + custom_colspec(models)) if custom else 'l>{\\columncolor{green!10}}ccc|ccc'
    caption = ('  \\caption{Holdout accuracy by model and category. The first column is highlighted. Bold marks '
               'the best model in each category.}') if custom else (
        "  \\caption{Holdout accuracy by model and category. The three HDF columns differ only in the factor "
        "kernel: \\textbf{HDF} (highlighted) is our focal Mat\\'ern-3/2 specification; HDF-AR(1) corresponds "
        "exactly to an AR(1) dynamic factor process with estimated, non-trivial persistence; HDF-RW to "
        "random-walk factors. Bold marks the best model in each category.}")
    return '\n'.join([
        '\\begin{table}[htbp]',
        '  \\centering',
        '  \\resizebox{0.75\\textwidth}{!}{%',
        '  \\begin{tabular}{' + colspec + '}',
        '  \\hline',
        '  Category & ' + ' & '.join(models) + ' \\\\',
        '  \\hline',
        *rows,
        '  \\hline',
        '  \\end{tabular}}',
        caption,
        '  \\label{table:performance_metrics_by_category_acc_only}',
        '\\end{table}',
    ]) + '\n'


def table10_tex(vals, models=None):
    """Table 9 (full_prediction_results.tex); models as in table2_tex."""
    custom = models is not None
    models = models if custom else MODELS
    rows = []
    for c, cat in enumerate(L.CATEGORIES):
        for s, (key, label) in enumerate(STATS):
            prefix = T10_FIRST_PREFIX[cat] if s == 0 else t10_cont_prefix(cat)
            rows.append(f'{prefix} & {label:<9} & ' + ' & '.join(cells([vals[m][c][key] for m in models])) + ' \\\\')
    colspec = ('ll' + custom_colspec(models).replace('>{\\columncolor{green!10}}', '')) if custom else 'llccc|ccc'
    caption = ('  \\caption{Holdout accuracy, precision and recall by model and category. Bold marks the best '
               'model in each row.}') if custom else (
        "  \\caption{Comparing the HDF, GPDH, NF1, and CML models, together with the kernel variants of HDF "
        "(HDF: our focal Mat\\'ern-3/2 specification; HDF-AR(1): Mat\\'ern-1/2 factors, an exact AR(1) dynamic "
        "factor process; HDF-RW: random-walk factors), category-by-category.}")
    return '\n'.join([
        '\\begin{table}[h]',
        '  \\centering',
        '  \\begin{tabular}{' + colspec + '}',
        '  \\hline',
        '  Category & Metric & ' + ' & '.join(models) + ' \\\\',
        '  \\hline ',
        *rows,
        '  \\hline',
        '  \\end{tabular}',
        caption,
        '  \\label{table:performance_metrics_by_category}',
        '\\end{table}',
    ]) + '\n\n\n\n'


def read_listed_models(specs, metrics_dir, inputs):
    """--models LABEL=FIT_ID ...: the by-category metrics of each listed fit, from --metrics-dir only."""
    fits = {}
    for spec in specs:
        label, sep, fit_id = spec.partition('=')
        if not sep or not label or not fit_id:
            raise SystemExit(f'--models takes LABEL=FIT_ID entries, got {spec!r}')
        fits[label] = fit_id
    vals = {}
    for label, fit_id in fits.items():
        path = Path(metrics_dir) / f'holdout_metrics_{fit_id}.json'
        if not path.exists():
            raise SystemExit(f'{path} not found: run scripts/metrics/compute_holdout_metrics.py for {fit_id}')
        inputs.append({'name': path.name, 'path': L.rel(path), 'source': 'regenerated'})
        vals[label] = {int(k): v for k, v in L.load_json(path)['by_cat'].items()}
    return list(fits), vals


def main():
    p = L.add_metrics_dir_arg(argparse.ArgumentParser(description=__doc__.split('\n')[0]))
    p.add_argument('--models', nargs='+', default=None, metavar='LABEL=FIT_ID',
                   help='tabulate these fits, in this order and under these column labels, from their '
                        'holdout_metrics_<FIT_ID>.json in --metrics-dir (no fallback), instead of the paper\'s six models')
    args = p.parse_args()
    timer = L.Timer()
    inputs = []
    vals = {}
    if args.models:
        models, vals = read_listed_models(args.models, args.metrics_dir, inputs)
        exhibits = [f'Table 2 layout ({", ".join(models)})', f'Table 9 layout ({", ".join(models)})']
        bold_rule = f'row maximum of the unrounded value across the {len(models)} models'
        t2 = table2_tex(vals, models)
        t10 = table10_tex(vals, models)
    else:
        models = MODELS
        for m in [m for m in MODELS if m != 'NF']:
            name = f'holdout_metrics_{FIT_IDS[m]}.json'
            if not (Path(args.metrics_dir) / name).exists():
                name = METRIC_FILES[m]
            path = L.resolve_input(name, args.metrics_dir, inputs)
            by_cat = L.load_json(path)['by_cat']
            vals[m] = {int(k): v for k, v in by_cat.items()}
        vals['NF'] = read_nf(L.resolve_input(NF_FILE, args.metrics_dir, inputs))
        exhibits = ['Table 2 (table:performance_metrics_by_category_acc_only)',
                    'Table 9 (table:performance_metrics_by_category, full_prediction_results.tex)']
        bold_rule = 'row maximum of the unrounded value across the six models'
        t2 = table2_tex(vals)
        t10 = table10_tex(vals)

    L.write_text(paths.table_path('tab02_performance_by_category.tex'), t2)
    L.write_text(paths.table_path('full_prediction_results.tex'), t10)
    runtime = timer.elapsed()
    L.write_json(paths.metrics_path('tab02_performance_by_category.json'), {
        'exhibits': exhibits,
        'script': 'scripts/exhibits/tab02_performance_by_category.py',
        'inputs': inputs,
        'categories': L.CATEGORIES,
        'models': models,
        'bold_rule': bold_rule,
        'values': {m: {L.CATEGORIES[c]: vals[m][c] for c in range(len(L.CATEGORIES))} for m in models},
        'runtime_s': runtime,
    })
    timer.report()

if __name__ == '__main__':
    main()
