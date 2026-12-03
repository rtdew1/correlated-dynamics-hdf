# Figure 5 (fig:ind_price_trajectories), Section 4, Correlated Dynamics: posterior-mean sensitivity
#   trajectories for a random sample of 10 customers in the coffee category; left panel = Eight
#   O'Clock (brand 2) intercept, right panel = price sensitivity. The sample is drawn with a fixed
#   seed (42); the figure is illustrative.
# Inputs: the targeting cache outputs/chains/setup_data.pkl, built by _lib_targeting.py from
#   hdf_v1_f4_m32, gpdh_v1_m32 and cml_v1.
# Output: outputs/figures/ind_trajectories_coffee.pdf
# Run: python scripts/exhibits/fig05_individual_trajectories.py   (about 1 minute)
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

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
                     'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_targeting as common

inputs = common.setup(use_pickle=True)
names = list(inputs['brand_par_names'])
idx_icpt = names.index('Coffee - Eight O Clock')
idx_price = names.index('Coffee - Price')

betas = inputs['hdf_beta_draws']            # [draws, params, people, T]
n_people = betas.shape[2]
T = betas.shape[3]
t = np.arange(1, T + 1)

rng = np.random.default_rng(42)
sample = rng.choice(n_people, 10, replace=False)

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 4.2))
colors = plt.get_cmap('tab10').colors
for k, i in enumerate(sample):
    ax1.plot(t, betas[:, idx_icpt, i, :].mean(0), color=colors[k % 10], lw=1.8)
    ax2.plot(t, betas[:, idx_price, i, :].mean(0), color=colors[k % 10], lw=1.8)
ax1.set_title('Brand Intercept (Eight O\'Clock)')
ax1.set_xlabel('Quarter'); ax1.set_ylabel('Sensitivity')
ax2.set_title('Price Sensitivity')
ax2.set_xlabel('Quarter')
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'ind_trajectories_coffee.pdf'), bbox_inches='tight')
print('wrote ind_trajectories_coffee.pdf; sample:', sorted(sample.tolist()))
