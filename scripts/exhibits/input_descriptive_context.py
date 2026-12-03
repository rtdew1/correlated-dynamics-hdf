# Accuracy context per category, from data/cat.csv: number of brands, modal-brand share and choice
# entropy in the training quarters, beside HDF holdout accuracy. The modal shares give the inline
# numbers num:033-034 (36% and 63%; Section 3, Category-level Predictive Performance). The only model
# input is the HDF accuracy column, read from the package's holdout metrics for hdf_v1_f4_m32.
# Output: outputs/metrics/accuracy_context.json
# Run: python scripts/exhibits/input_descriptive_context.py

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json
import numpy as np
from hdf import data_processing

CATS = ["Coffee", "PaperTowels", "Soda", "ToiletPaper", "Cereal", "Mustard", "Ketchup"]

data, nbpc = data_processing.process(str(paths.CAT_CSV))
n_cats = len(nbpc)
T = data['period'].max() + 1

# ---- accuracy context: brand counts, modal shares and entropy vs HDF accuracy ----
# The HDF accuracy column comes from the package's own metrics for the chain being described (under
# HDF_OUTPUTS_DIR when set); the file computed for the paper (reference/paper_metrics) is the fallback only.
_acc_candidates = [paths.METRICS_DIR / 'dfa_metrics_hdf_v1_f4_m32.json',
                   paths.METRICS_DIR / 'holdout_metrics_hdf_v1_f4_m32.json',
                   paths.REPO_ROOT / 'reference' / 'paper_metrics' / 'metrics_hdf_v1_f4_m32.json']
_acc_path = next(p for p in _acc_candidates if p.exists())
hdf = json.load(open(_acc_path))
try:
    _acc_source = str(_acc_path.resolve().relative_to(paths.REPO_ROOT.resolve()))
except ValueError:
    _acc_source = str(_acc_path)
print(f'HDF accuracy column read from {_acc_source}', flush=True)
test_mask = data['period'] >= T - 4
ctx = {}
for c in range(n_cats):
    m_tr = (data['cat'] == c) & ~test_mask
    counts = np.bincount(data['y'][m_tr], minlength=nbpc[c]).astype(float)
    p = counts / counts.sum()
    modal = p.max()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    acc = hdf['by_cat'][str(c)]['acc']
    ctx[CATS[c]] = {'n_brands': int(nbpc[c]), 'modal': float(modal), 'entropy_bits': ent, 'hdf_acc': acc}
    print(f"{CATS[c]:12s} brands {nbpc[c]:2d}  modal share {modal:.3f}  entropy {ent:.2f} bits  HDF acc {acc:.4f}")
ctx['hdf_accuracy_source'] = _acc_source
paths.ensure_output_dirs()
json.dump(ctx, open(f'{paths.METRICS_DIR}/accuracy_context.json', 'w'), indent=2)
