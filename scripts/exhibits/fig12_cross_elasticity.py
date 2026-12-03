# Figure 12 (fig:cross-elas-matrices) and Table 4 (tab:cross-elas-summary), Web Appendix A, Own- and
#   Cross-Price Elasticities: the own- and cross-price elasticity matrices of aggregate choice shares,
#   one heatmap per category (posterior means), and the companion summary table. Reads the elasticity
#   JSON written by input_cross_elasticity.py; no chain access is needed here.
# Input: outputs/metrics/cross_elasticity.json
# Outputs: outputs/figures/cross_elasticity_heatmaps.pdf (Figure 12) and
#   outputs/tables/elasticity_table.tex (Table 4).
# Also prints the rounded values quoted in the text of Web Appendix A.
# Run: python scripts/exhibits/fig12_cross_elasticity.py   (seconds)

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json
import numpy as np

ce = json.load(open(f'{paths.METRICS_DIR}/cross_elasticity.json'))
CATS = ["Coffee", "PaperTowels", "Soda", "ToiletPaper", "Cereal", "Mustard", "Ketchup"]
NICE = {"PaperTowels": "Paper Towels", "ToiletPaper": "Toilet Paper"}

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- 7-panel heatmap grid (posterior means; diagonal = own, off-diagonal = cross) ----
fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8))
for ci, cat in enumerate(CATS):
    ax = axes.flat[ci]
    E = np.array(ce['categories'][cat]['E_mean'])
    vmax = np.abs(E).max()
    im = ax.imshow(E, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    for k in range(E.shape[0]):
        for j in range(E.shape[1]):
            ax.text(j, k, f"{E[k, j]:.2f}", ha='center', va='center', fontsize=6)
    ax.set_title(NICE.get(cat, cat), fontsize=10)
    ax.set_xticks(range(E.shape[0]), [str(b + 1) for b in range(E.shape[0])], fontsize=7)
    ax.set_yticks(range(E.shape[0]), [str(b + 1) for b in range(E.shape[0])], fontsize=7)
    if ci >= 3:
        ax.set_xlabel('price of brand $j$', fontsize=8)
    if ci % 4 == 0:
        ax.set_ylabel('share of brand $k$', fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
axes.flat[7].axis('off')
fig.tight_layout()
fig.savefig(f'{paths.FIGURES_DIR}/cross_elasticity_heatmaps.pdf', bbox_inches='tight')
print('wrote figures/cross_elasticity_heatmaps.pdf', flush=True)

# ---- companion summary table --------------------------------------------------------
rows = []
own_all = []
for cat in CATS:
    E = np.array(ce['categories'][cat]['E_mean'])
    J = E.shape[0]
    own = np.diag(E)
    off = E[~np.eye(J, dtype=bool)]
    own_all.append(own)
    rows.append(rf"{NICE.get(cat, cat)} & {J} & $[{own.min():.2f},\, {own.max():.2f}]$ & "
                rf"{off.mean():.2f} & {100 * (off > 0).mean():.0f}\% \\")
own_all = np.concatenate(own_all)

table = "\n".join([
    r"\begin{table}[ht]",
    r"\centering",
    r"\caption{Own- and cross-price elasticities of aggregate choice shares, by category:",
    r"posterior means from the closed-form map in \Cref{eq:elasticity_map}, evaluated at",
    r"brand-average prices and promotion exposure and averaged over the training quarters.",
    r"`Own range' spans the diagonal of each category's elasticity matrix; the final two",
    r"columns summarize the off-diagonal (cross) entries.",
    r"\coderef{Credible intervals for every entry are in the replication package.}}",
    r"\label{tab:cross-elas-summary}",
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Category & Brands & Own range & Mean cross & Cross $> 0$ \\",
    r"\midrule"] + rows + [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table}"])
open(f'{paths.TABLES_DIR}/elasticity_table.tex', 'w').write(table + "\n")
print('wrote elasticity_table.tex', flush=True)

# ---- rounded values quoted in the text of Web Appendix A ----
print(f"TEXT STRINGS: own least negative = {own_all.max():.1f}; "
      f"own most negative = {own_all.min():.1f}; "
      f"share of positive cross = "
      f"{100 * np.mean(np.concatenate([np.array(ce['categories'][c]['E_mean'])[~np.eye(len(ce['categories'][c]['avg_price']), dtype=bool)] > 0 for c in CATS])):.0f}%",
      flush=True)
print('ALL DONE', flush=True)
