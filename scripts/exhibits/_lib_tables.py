"""Shared helpers for the table generators (tab02, tab05, tab08, tab11).

Input resolution: every metrics input is looked for first in --metrics-dir (default outputs/metrics,
where the scripts in scripts/metrics write regenerated files) and, when absent there, in
reference/paper_metrics (the files the paper was built from). Each lookup prints which one was used,
and the table's values JSON records it, so a reader can tell a regenerated table from a re-typeset one.
"""
import json
import os
import time
from pathlib import Path

from hdf import paths

REFERENCE_METRICS_DIR = paths.REPO_ROOT / 'reference' / 'paper_metrics'

# Category order of data_processing.process() (category_id 1..7 in cat.csv), which is also the
# row order of every by-category table in the paper.
CATEGORIES = ['Coffee', 'Paper Towels', 'Soda', 'Toilet Paper', 'Cereal', 'Mustard', 'Ketchup']


def rel(path):
    """Repo-relative path string for JSON records (no machine paths in outputs)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(paths.REPO_ROOT.resolve()))
    except ValueError:
        return p.name


def add_metrics_dir_arg(parser):
    parser.add_argument('--metrics-dir', default=str(paths.METRICS_DIR),
                        help='where regenerated metrics files are read from (default outputs/metrics); '
                             'a file absent there is read from reference/paper_metrics')
    return parser


def resolve_input(name, metrics_dir, record):
    """Find metrics file `name`: --metrics-dir first, then reference/paper_metrics.

    Appends {name, path, source} to `record` and prints the choice. Returns the Path, or None when
    the file exists in neither place (recorded with source 'missing').
    """
    regen = Path(metrics_dir) / name
    ref = REFERENCE_METRICS_DIR / name
    if regen.exists():
        path, source = regen, 'regenerated'
    elif ref.exists():
        path, source = ref, 'reference'
    else:
        path, source = None, 'missing'
    record.append({'name': name, 'path': rel(path) if path else None, 'source': source})
    print(f'input {name}: {source}' + (f' ({rel(path)})' if path else ''), flush=True)
    return path


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_text(path, text):
    with open(path, 'w') as f:
        f.write(text)
    print(f'wrote {rel(path)}', flush=True)


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
    print(f'wrote {rel(path)}', flush=True)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self):
        return round(time.time() - self.t0, 2)

    def report(self):
        s = self.elapsed()
        print(f'elapsed {s:.1f}s', flush=True)
        return s
