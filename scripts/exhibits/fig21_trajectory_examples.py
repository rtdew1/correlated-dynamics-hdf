# Figure 21 (fig:trajectory_examples), Web Appendix K, Segmentation by Dynamics: coffee
#   price-sensitivity posterior-mean paths (periods 20-43) for customers selected on their
#   posterior-mean unconstrained factor weights: recession dip (w1 high, w3 and w4 low) and
#   post-recession decline (w4 high, w1 low), with thresholds at +/- 0.5 SD of each weight.
# Inputs: the targeting cache outputs/chains/setup_data.pkl (betas) and the chain hdf_v1_f4_m32
#   (weights_unconstrained).
# Output: outputs/figures/combined_trajectory_plots.pdf
# Run: python scripts/exhibits/fig21_trajectory_examples.py   (about 2 minutes)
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
import h5py

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
                     'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_targeting as common

inputs = common.setup(use_pickle=True)
price_idx = inputs['price_idx']
period_start, period_end = 20, 44
time_points = np.arange(period_start, period_end)
hdf_price_window = inputs['hdf_beta_draws'][:, price_idx, :, slice(period_start, period_end)]

# posterior-mean unconstrained weights from the chain hdf_v1_f4_m32: (people, 4, 38)
NC = str(paths.chain_path('hdf_v1_f4_m32'))
with h5py.File(NC, 'r') as h:
    wu = h['posterior']['weights_unconstrained'][0]      # (draws, 4, people, 38)
    post_mean_weights = wu.mean(axis=0).transpose(1, 0, 2)  # (people, 4, 38)
pmw_price = post_mean_weights[:, :, price_idx]            # (people, 4, 7)

# selection masks (factor 1 = index 0, ...; coffee price = column 0)
w = pmw_price
recession_dip = (w[:, 0, 0] > 0.5*w[:, 0, 0].std()) \
    & (w[:, 2, 0] < -0.5*w[:, 2, 0].std()) \
    & (w[:, 3, 0] < -0.5*w[:, 3, 0].std())
post_decline = (w[:, 0, 0] < -0.5*w[:, 0, 0].std()) \
    & (w[:, 3, 0] > 0.5*w[:, 3, 0].std())
print(f"selected: {recession_dip.sum()} dip, {post_decline.sum()} decline customers")

fig, (ax1, ax2) = plt.subplots(ncols=2, sharey=True, figsize=(12, 4.8))
for i in np.where(recession_dip)[0]:
    ax1.plot(time_points, hdf_price_window[:, 0, i, :].mean(0), color='blue', alpha=0.2)
ax1.set_xlabel('Time Period'); ax1.set_ylabel('Price Sensitivity (Coffee)')
ax1.set_title('Recession Dip')
for i in np.where(post_decline)[0]:
    ax2.plot(time_points, hdf_price_window[:, 0, i, :].mean(0), color='blue', alpha=0.2)
ax2.set_xlabel('Time Period'); ax2.set_title('Post-Recession Decline')
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'combined_trajectory_plots.pdf'), bbox_inches='tight')
print('wrote combined_trajectory_plots.pdf')
