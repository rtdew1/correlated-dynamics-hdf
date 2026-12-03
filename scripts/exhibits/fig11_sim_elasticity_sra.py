# Figure 11 (fig:sim-elas-sra), Web Appendix A, The Positivity Constraint is a Normalization: posterior
#   means (left) and posterior SDs (right) of every own- and cross-price elasticity in the
#   identification simulation, constrained fit against unconstrained fit, with the 45-degree line.
# Input: iden_sims/constraint_sim/figures_big/sra_points_big.json, written by
#   iden_sims/constraint_sim/analyze_big.py from the fits sim_big_constrained and sim_big_unconstrained.
# Output: outputs/figures/sim_elasticity_sra_big.pdf
# Run: python scripts/exhibits/fig11_sim_elasticity_sra.py   (seconds)

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = str(paths.REPO_ROOT)

import argparse
_ap = argparse.ArgumentParser(description="Figure 11 from an analyze_big.py extraction.")
_ap.add_argument("--points", default=os.path.join(
    _ROOT, "iden_sims", "constraint_sim", "figures_big", "sra_points_big.json"),
    help="sra_points_big.json written by analyze_big.py (default: the committed one from the paper's chains)")
_ap.add_argument("--out", default=None,
    help="output PDF (default <outputs>/figures/sim_elasticity_sra_big.pdf)")
_args = _ap.parse_args()
pts = json.load(open(_args.points))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, stat, title in ((axes[0], "mean", "Posterior Means"),
                        (axes[1], "sd", "Posterior SDs")):
    x = np.array(pts["unconstrained"][stat]).ravel()
    y = np.array(pts["constrained"][stat]).ravel()
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    pad = 0.08 * (lim[1] - lim[0])
    lim = [lim[0] - pad, lim[1] + pad]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.scatter(x, y, s=42, alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Unconstrained fit")
    ax.set_ylabel("Constrained fit")
    ax.set_title(title)
    r = float(np.corrcoef(x, y)[0, 1])
    ax.text(0.04, 0.93, f"corr = {r:.2f}", transform=ax.transAxes, fontsize=14)
plt.tight_layout()
out = _args.out or os.path.join(paths.FIGURES_DIR, "sim_elasticity_sra_big.pdf")
plt.savefig(out, bbox_inches="tight")
print("wrote", out, "| mean_corr", round(pts["mean_corr"], 4),
      "| sd_corr", round(pts["sd_corr"], 4))
