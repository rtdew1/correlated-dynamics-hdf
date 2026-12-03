# Figure 18 (fig:prob_change_price_all), Web Appendix J, Change Probabilities, Onset, and Duration of
#   Recession Effects: for each category, every customer's posterior probability that price
#   sensitivity has decreased relative to the period-20 baseline (window 20-44), under HDF (top row)
#   and GPDH (bottom row). Both rows plot P(diff < 0).
# Inputs: the targeting cache outputs/chains/setup_data.pkl (hdf_v1_f4_m32, gpdh_v1_m32).
# Output: outputs/figures/prob_change_price_all.png (dpi 150)
# Run: python scripts/exhibits/fig18_prob_change_price.py   (about 3 minutes)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_targeting as common

inputs = common.setup(use_pickle=True)
price_idx = inputs['price_idx']
cat_names = inputs['category_nice_names']

period_start, period_end = 20, 44
time_slice = slice(period_start, period_end)
time_points = np.arange(period_start, period_end)

hdf_w = inputs['hdf_beta_draws'][:, price_idx, :, time_slice]
gpdh_w = inputs['gpdh_beta_draws'][:, price_idx, :, time_slice]
hdf_price_prob = np.mean((hdf_w - hdf_w[..., 0:1]) < 0, axis=0)    # [7, people, T]
gpdh_price_prob = np.mean((gpdh_w - gpdh_w[..., 0:1]) < 0, axis=0)

alpha = 0.005
num_params = len(price_idx)
n_users = hdf_price_prob.shape[1]

fig, axes = plt.subplots(2, num_params, figsize=(3*num_params, 8), sharex=True, sharey='row')
for i in range(num_params):
    ax_hdf = axes[0, i]
    for cust in range(n_users):
        ax_hdf.plot(time_points, hdf_price_prob[i, cust, :], color='blue', alpha=alpha)
    ax_hdf.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax_hdf.set_title('Price: ' + str(cat_names[i]))
    ax_hdf.set_xlabel('Time Period')
    ax_hdf.set_xlim(period_start + 1, period_end)
    if i == 0:
        ax_hdf.set_ylabel('HDF: P(diff < 0)')

    ax_gpdh = axes[1, i]
    for cust in range(n_users):
        ax_gpdh.plot(time_points, gpdh_price_prob[i, cust, :], color='red', alpha=alpha)
    ax_gpdh.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax_gpdh.set_title('Price: ' + str(cat_names[i]))
    ax_gpdh.set_xlabel('Time Period')
    ax_gpdh.set_xlim(period_start + 1, period_end)
    if i == 0:
        ax_gpdh.set_ylabel('GPDH: P(diff < 0)')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(FIGS, 'prob_change_price_all.png'), dpi=150)
print('wrote prob_change_price_all.png')
