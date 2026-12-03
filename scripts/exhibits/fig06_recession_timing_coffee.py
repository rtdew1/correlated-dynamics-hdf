# Figure 6 (fig:recession-timing-coffee), Section 4, Nonparametric Analysis of Recession Effects.
# One row, four panels, all for the coffee category's price sensitivity:
#   (a) every customer's posterior probability of a price-sensitivity decrease vs the
#       t0=20 baseline, under HDF; (b) same under GPDH; (c) cumulative share of customers
#       whose change probability first exceeds 0.5 (onset), HDF vs GPDH; (d) distribution
#       of estimated effect durations (onset at P>=0.8, recovery when P<0.5), HDF vs GPDH.
# The seven-category versions of these panels are Figures 18-20 (Web Appendix J), drawn in the same style.
# Inputs: the targeting cache outputs/chains/setup_data.pkl (hdf_v1_f4_m32, gpdh_v1_m32).
# Output: outputs/figures/recession_timing_coffee.pdf
# Run: python scripts/exhibits/fig06_recession_timing_coffee.py   (about 2 minutes)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import os
import sys

FIGS = str(paths.FIGURES_DIR)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Helvetica, larger axis fonts
plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
                     'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_targeting as common

inputs = common.setup(use_pickle=True)
price_idx = inputs['price_idx']
CAT = 0  # Coffee (category_nice_names[0])
cat_name = inputs['category_nice_names'][CAT]
assert cat_name == 'Coffee', cat_name

period_start, period_end = 20, 44
time_slice = slice(period_start, period_end)
time_points = np.arange(period_start, period_end)

# ---- change probabilities vs the period-20 baseline, coffee price only ----
hdf_w = inputs['hdf_beta_draws'][:, price_idx[CAT], :, time_slice]   # [draws, people, T]
gpdh_w = inputs['gpdh_beta_draws'][:, price_idx[CAT], :, time_slice]
hdf_prob = np.mean((hdf_w - hdf_w[..., 0:1]) < 0, axis=0)            # [people, T]
gpdh_prob = np.mean((gpdh_w - gpdh_w[..., 0:1]) < 0, axis=0)
n_users = hdf_prob.shape[0]

# ---- onset: first exceedance of 0.5 + cumulative proportions ----
def first_exceed(prob, thresh=0.5):
    idx = np.where(prob >= thresh)[0]
    return idx[0] if len(idx) > 0 else np.nan

def cumulative(probs, thresh, time_range):
    firsts = np.array([first_exceed(probs[u], thresh) for u in range(probs.shape[0])])
    times = np.where(np.isnan(firsts), np.nan, period_start + firsts)
    return np.array([np.sum(~np.isnan(times) & (times <= T)) / probs.shape[0]
                     for T in time_range])

time_range = np.arange(period_start, period_end + 1)
cum_hdf = cumulative(hdf_prob, 0.5, time_range)
cum_gpdh = cumulative(gpdh_prob, 0.5, time_range)

# ---- durations: affected once P >= 0.8, recovered at the first later P < 0.5 ----
def durations(probs, p_threshold=0.8, recovery_threshold=0.5):
    out = []
    for u in range(probs.shape[0]):
        series = probs[u]
        if np.any(series >= p_threshold):
            onset_idx = np.where(series >= p_threshold)[0][0]
            post = series[onset_idx:]
            below = np.where(post < recovery_threshold)[0]
            if len(below) > 0:
                dur = time_points[onset_idx + below[0]] - time_points[onset_idx]
            else:
                dur = time_points[-1] - time_points[onset_idx]
            out.append(dur)
    return np.array(out)

dur_hdf = durations(hdf_prob)
dur_gpdh = durations(gpdh_prob)

# ---- assemble ----
fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.3))
alpha = 0.005

ax = axes[0]
for u in range(n_users):
    ax.plot(time_points, hdf_prob[u], color='blue', alpha=alpha)
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
ax.set_title('Change probabilities: HDF')
ax.set_xlabel('Time Period'); ax.set_ylabel('P(decrease)')
ax.set_xlim(period_start + 1, period_end); ax.set_ylim(0, 1)

ax = axes[1]
for u in range(n_users):
    ax.plot(time_points, gpdh_prob[u], color='red', alpha=alpha)
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
ax.set_title('Change probabilities: GPDH')
ax.set_xlabel('Time Period'); ax.set_ylabel('P(decrease)')
ax.set_xlim(period_start + 1, period_end); ax.set_ylim(0, 1)

ax = axes[2]
ax.plot(time_range, cum_hdf, marker='o', linestyle='-', label='HDF', color='blue', markersize=4)
ax.plot(time_range, cum_gpdh, marker='x', linestyle='--', label='GPDH', color='red', markersize=4)
ax.set_title('Cumulative onset')
ax.set_xlabel('Time Period'); ax.set_ylabel('Cumulative Proportion')
ax.grid(True); ax.legend(frameon=False, fontsize=12)

ax = axes[3]
lo = min(dur_hdf.min(), dur_gpdh.min()); hi = max(dur_hdf.max(), dur_gpdh.max())
bins = np.linspace(lo, hi, 10)
ax.hist(dur_hdf, bins=bins, density=True, alpha=0.5, label='HDF')
ax.hist(dur_gpdh, bins=bins, density=True, alpha=0.5, label='GPDH')
ax.set_title('Effect durations')
ax.set_xlabel('Duration'); ax.set_ylabel('Density')
ax.legend(frameon=False, fontsize=12)

fig.tight_layout()
out = os.path.join(FIGS, 'recession_timing_coffee.pdf')
fig.savefig(out, bbox_inches='tight')
print(f"wrote {out}")
print(f"coffee onset cumulative endpoints: HDF {cum_hdf[-1]:.3f}, GPDH {cum_gpdh[-1]:.3f}")
print(f"affected shares (P>=0.8): HDF {len(dur_hdf)/n_users:.3f}, GPDH {len(dur_gpdh)/n_users:.3f}")
