# Figure 1 (fig:het_illus), Section 1, Extant Approaches: simulated sensitivity trajectories of ten
#   customers under three forms of heterogeneity: fixed offsets around a common trend, GPDH (each
#   customer's trajectory a Matern-3/2 Gaussian-process draw around the trend) and HDF (customer-specific
#   weights on four shared Matern-3/2 factors). Illustrative: no data or chains are read, and one
#   seed (42) fixes every draw.
# Output: outputs/figures/illustration_fo_dynhet.pdf
# Run: python scripts/exhibits/fig01_heterogeneity_illustration.py   (seconds)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

FIGS = str(paths.FIGURES_DIR)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'lines.linewidth': 2,
})

np.random.seed(42)
n_customers, T = 10, 100
t = np.linspace(0, 10, T)
mu_t = 4 * np.sin(t)

def matern32_kernel(x, y, rho, sigma=1.0):
    d = cdist(x[:, None], y[:, None], metric='euclidean')
    return sigma**2 * (1 + rho * d) * np.exp(-rho * d)

# 1. Fixed offsets: the common trend plus a customer-specific constant
sigma_delta = 3.0
deltas = np.random.normal(0, sigma_delta, size=(n_customers, 1))
betas_fixed = mu_t[None, :] + (deltas - deltas.mean())

# 2. GPDH: each trajectory is a GP draw around the common trend (rho_gp = inverse lengthscale)
rho_gp, sigma_gp = 1.5, 2.0
K_gp = matern32_kernel(t, t, rho_gp, sigma=sigma_gp)
betas_gp = np.random.multivariate_normal(mu_t, K_gp, size=n_customers)

# 3. HDF: lognormal weights on four shared factors plus a customer intercept, centered across customers
L = 4
rhos = [0.5, 0.6, 0.7, 0.8]
factors = [np.random.multivariate_normal(np.zeros(T), matern32_kernel(t, t, r, sigma=0.5))
           for r in rhos]
weights = np.random.lognormal(mean=0, sigma=1.0, size=(n_customers, L))
alphas = np.random.normal(0, 0.5, size=n_customers)
betas_hdf = np.zeros((n_customers, T))
for i in range(n_customers):
    for l in range(L):
        betas_hdf[i] += weights[i, l] * factors[l]
    betas_hdf[i] += alphas[i]
betas_hdf_centered = betas_hdf - betas_hdf.mean(axis=0)

all_vals = np.concatenate([betas_fixed.flatten(), betas_gp.flatten(), betas_hdf_centered.flatten()])
y_min, y_max = all_vals.min(), all_vals.max()
margin = 0.1 * (y_max - y_min)
y_limits = (y_min - margin, y_max + margin)
colors = plt.get_cmap('tab10').colors

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for i in range(n_customers):
    axs[0].plot(t, betas_fixed[i], color=colors[i % len(colors)])
axs[0].set_title('Fixed Offsets'); axs[0].set_xlabel('Time'); axs[0].set_ylabel('Sensitivity'); axs[0].set_ylim(y_limits)
for i in range(n_customers):
    axs[1].plot(t, betas_gp[i], color=colors[i % len(colors)])
axs[1].set_title('GPDH'); axs[1].set_xlabel('Time'); axs[1].set_ylim(y_limits)
for i in range(n_customers):
    axs[2].plot(t, betas_hdf_centered[i], color=colors[i % len(colors)])
axs[2].set_title('Proposed: HDF'); axs[2].set_xlabel('Time'); axs[2].set_ylim(y_limits)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, 'illustration_fo_dynhet.pdf'), bbox_inches='tight')
print('wrote illustration_fo_dynhet.pdf (rho_gp = 1.5)')
