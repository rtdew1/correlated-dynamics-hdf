"""Shared helpers for the factor and weight-correlation exhibits (Figures 3, 4, 16; Tables 3, 12-14; the
inline Lambda_omega block means of Section 4, Correlated Dynamics).

Inputs: the HDF chain <chains_dir>/<fit_id>.nc (variable lkj_weights_corr, the Cholesky factor
L_omega of the weight correlation matrix, Lambda_omega = L_omega L_omega^T) and the brand tables
data/category_table.csv and data/<category>_brand_table.csv (brand names only).

Two point estimates of Lambda_omega appear in the paper, and both are provided here:
  * lambda_at_mean_chol: (E[L]) (E[L])^T, the posterior mean of the Cholesky factor multiplied out.
    Figures 4 and 16 and Tables 12-14 print this.
  * lambda_posterior_mean: E[L L^T], the posterior mean of the correlation matrix itself. The block
    means quoted in Section 4 (input_lambda_block_means.py) use this. Table 3 also averages per-draw
    L L^T.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hdf import paths

DEFAULT_FIT_ID = 'hdf_v1_f4_m32'

# category index (0-based category_id of cat.csv) -> display name
CATEGORY_NICE_NAMES = {0: "Coffee", 1: "Paper Towels", 2: "Soda", 3: "Toilet Paper",
                       4: "Cereal", 5: "Mustard", 6: "Ketchup"}
N_CATS = len(CATEGORY_NICE_NAMES)
N_FEATS = 2  # price, promotion
# The paper's table labels (Tables 3, 12-14): abbreviated column headers, fuller row labels.
TABLE_COL_LABELS = ["Coffee", "PT", "Soda", "TP", "Cereal", "Must.", "Ket."]
TABLE_ROW_LABELS = ["Coffee", "PT", "Soda", "TP", "Cereal", "Mustard", "Ketchup"]


def base_parser(description):
    """argparse with the two options every exhibit script takes."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--fit-id', default=DEFAULT_FIT_ID,
                   help=f'fit id of the HDF chain (default {DEFAULT_FIT_ID})')
    p.add_argument('--chains-dir', default=None,
                   help='folder holding <fit-id>.nc (default: hdf.paths.CHAINS_DIR)')
    return p


def load_az(fit_id, chains_dir=None):
    """The chain with (chain, draw) stacked into a trailing 'samples' dim, via hdf.util.load_chain
    (an InferenceData under arviz 0.x, the same stacked groups under arviz 1.x)."""
    from hdf.util import load_chain
    return load_chain(paths.chain_path(fit_id, chains_dir), sample_dim='samples')


def load_lkj_chol(fit_id, chains_dir=None):
    """Cholesky draws of Lambda_omega as an array [draws, P, P] (the stacked chain, draws moved first)."""
    az_res = load_az(fit_id, chains_dir)
    L = az_res.posterior['lkj_weights_corr'].to_numpy()        # [P, P, draws] after stacking
    return np.ascontiguousarray(L.transpose((2, 0, 1)))


def lambda_draws(chol):
    """Per-draw Lambda_omega = L L^T, [draws, P, P]."""
    return chol @ chol.transpose((0, 2, 1))


def lambda_at_mean_chol(chol):
    """(E[L]) (E[L])^T, the point estimate the figures and Tables 12-14 show."""
    Lbar = chol.mean(axis=0)
    return Lbar @ Lbar.T


def lambda_posterior_mean(chol):
    """E[L L^T], the posterior mean of Lambda_omega."""
    return lambda_draws(chol).mean(axis=0)


def significance_mask(draws, level=0.95):
    """True where the central `level` interval of the draws excludes zero."""
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a], axis=0)
    return ~((lo < 0) & (hi > 0))


def parameter_labels(n_pars=None):
    """Parameter names, the within-category sort, and the category / type label vectors.

    n_brands_per_cat is read from the brand tables (rows other than the composite);
    data_processing.process(cat.csv) instead counts the brands chosen at least once. The two agree
    whenever the implied parameter count matches the chain, which is checked here.
    """
    raw_cat_names = pd.read_csv(paths.DATA_DIR / "category_table.csv")
    cat_brands = {}
    for c in raw_cat_names.category:
        # The model's brand index is sub_id - 1 (hdf.data_processing.process_iri drops the composite
        # sub_id 0 and sorts the codes), so names must follow sub_id, not the table's row order:
        # data/soda_brand_table.csv lists PRIVATE LABEL (sub_id 6) third. Sort by sub_id first.
        cat_c = (pd.read_csv(paths.DATA_DIR / f"{c}_brand_table.csv")
                 .sort_values('sub_id', kind='stable').reset_index(drop=True)
                 .drop(0))                                                        # drop the composite
        cat_brands[c] = list(cat_c.sub_brand)
    n_brands_per_cat = np.array([len(cat_brands[c]) for c in raw_cat_names.category])

    cat_pars_idx = np.concatenate([np.repeat(np.arange(N_CATS), n_brands_per_cat - 1),
                                   np.repeat(np.arange(N_CATS), N_FEATS)])
    if n_pars is not None and len(cat_pars_idx) != n_pars:
        raise ValueError(f'brand tables imply {len(cat_pars_idx)} parameters; the chain has {n_pars}')

    par_names, brand_par_names = [], []
    for c in range(N_CATS):
        brands = cat_brands[raw_cat_names.category[c]]
        for b in range(1, n_brands_per_cat[c]):
            par_names.append(f"{CATEGORY_NICE_NAMES[c]} - Brand {b + 1}")
            pretty = ' '.join(w.capitalize() for w in brands[b].split())
            brand_par_names.append(f"{CATEGORY_NICE_NAMES[c]} - {pretty}")
    for c in range(N_CATS):
        for lab in ("Price", "Promo"):
            par_names.append(f"{CATEGORY_NICE_NAMES[c]} - {lab}")
            brand_par_names.append(f"{CATEGORY_NICE_NAMES[c]} - {lab}")
    par_names = np.array(par_names)
    brand_par_names = np.array(brand_par_names)

    # group by category, sort names alphabetically within category
    sorted_par_names = np.concatenate([np.sort(par_names[cat_pars_idx == c]) for c in range(N_CATS)])
    sorted_indices = np.array([np.where(par_names == n)[0][0] for n in sorted_par_names])
    sorted_brand_par_names = brand_par_names[sorted_indices]
    sorted_cat_labels = np.array([n.split("-")[0][:-1] for n in sorted_par_names])     # e.g. "Coffee"
    sorted_type_labels = np.array([n.split("-")[1][1:] for n in sorted_par_names])     # e.g. "Price", "Brand 2"
    private_label_names = [f"{CATEGORY_NICE_NAMES[c]} - Brand {n_brands_per_cat[c]}" for c in range(N_CATS)]
    return dict(n_brands_per_cat=n_brands_per_cat, cat_pars_idx=cat_pars_idx,
                par_names=par_names, brand_par_names=brand_par_names,
                sorted_indices=sorted_indices, sorted_par_names=sorted_par_names,
                sorted_brand_par_names=sorted_brand_par_names,
                sorted_cat_labels=sorted_cat_labels, sorted_type_labels=sorted_type_labels,
                is_price=sorted_type_labels == "Price", is_promo=sorted_type_labels == "Promo",
                is_private_label=np.isin(sorted_par_names, private_label_names),
                is_brand_icept=np.array(["Brand" in n for n in sorted_par_names]))


def sort_matrix(M, sorted_indices):
    """Reorder the last two axes of M into the sorted parameter order of parameter_labels()."""
    return M[..., sorted_indices, :][..., :, sorted_indices]


def rel(path):
    """A path relative to the repo root, for printing and for JSON records; the file name alone for a path
    outside the repo (outputs redirected with HDF_OUTPUTS_DIR)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(paths.REPO_ROOT.resolve()))
    except ValueError:
        return p.name


def latex_corr_table(M, significant, caption, label=None, placement='!h', diag=None,
                     close_resizebox_inline=False):
    """The paper's 7x7 category table: abbreviated headers, values to 3 decimals, values whose 95%
    interval includes zero wrapped in \\textcolor{gray!50}{...}, inside a resizebox. `diag` replaces
    the diagonal text (the paper prints 1 there in Tables 12-14)."""
    n = M.shape[0]
    rows = []
    for i in range(n):
        items = [TABLE_ROW_LABELS[i]]
        for j in range(n):
            if i == j and diag is not None:
                items.append(diag)
                continue
            v = f"{M[i, j]:.3f}"
            if not significant[i, j]:
                v = "\\textcolor{gray!50}{" + v + "}"
            items.append(v)
        rows.append("  " + " & ".join(items) + " \\\\")
    lines = [f"\\begin{{table}}[{placement}]", "  \\centering", "  \\resizebox{0.65\\textwidth}{!}{",
             "  \\begin{tabular}{l" + "c" * n + "}", "  \\toprule",
             "   & " + " & ".join(TABLE_COL_LABELS) + " \\\\", "  \\midrule", *rows, "  \\bottomrule"]
    if close_resizebox_inline:
        lines += ["  \\end{tabular}}"]
    else:
        lines += ["  \\end{tabular}", "  }"]
    lines += [f"  \\caption{{{caption}}}"]
    if label:
        lines += [f"  \\label{{{label}}}"]
    lines += ["\\end{table}"]
    return "\n".join(lines) + "\n"


def cells_record(M, significant, diag=None):
    """Table cells as a list of {row, col, value, printed, grey} for the .json companion of a .tex table."""
    out = []
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            printed = diag if (i == j and diag is not None) else f"{M[i, j]:.3f}"
            out.append({'row': TABLE_ROW_LABELS[i], 'col': TABLE_COL_LABELS[j], 'value': float(M[i, j]),
                        'printed': printed, 'grey': bool(not significant[i, j]) if not (i == j and diag) else False})
    return out
