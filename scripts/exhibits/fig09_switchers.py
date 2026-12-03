# Figures 9 (fig:hdf_not_cml_switchers) and 10 (fig:hdf_not_gpdh_switchers), Section 5, Targeting:
#   coffee parameter trajectories of two customers each, HDF against CML (Figure 9; persons 1630, 694)
#   and HDF against GPDH (Figure 10; persons 498, 2010), drawn by plot_switchers_parameters() from
#   _lib_switchers.py with seed=1, which fixes the order in which the listed persons are plotted.
# Inputs: the targeting cache outputs/chains/setup_data.pkl (hdf_v1_f4_m32, gpdh_v1_m32, cml_v1).
# Outputs: outputs/figures/switchers_parameters_2cust.pdf (Figure 9) and
#   outputs/figures/hdf_not_gpdh_switchers_brand1_2cust.pdf (Figure 10).
# Run: python scripts/exhibits/fig09_switchers.py   (about 2 minutes)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import os
import sys

FIGS = str(paths.FIGURES_DIR)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Helvetica
plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans']})

# ---------- two-customer switcher figures ----------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_targeting as common
from _lib_targeting import compute_summary_stats  # used by plot_switchers_parameters, exec'd below

inputs = common.setup(use_pickle=True)
brand_par_names = inputs['brand_par_names']
hdf = inputs['hdf_beta_draws']
cml = inputs['cml_beta_draws']
gpdh = inputs['gpdh_beta_draws']

# _lib_switchers.py defines plot_switchers_parameters; it is exec'd here so that its base font
# size can be raised from 16 to 22 for these two-customer figures.
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib_switchers.py')).read()
_src = _src.replace('base_font_size = 16', 'base_font_size = 22')
exec(_src)  # defines plot_switchers_parameters

plot_switchers_parameters(2, [1630, 694], brand_par_names, "Coffee", hdf, cml,
                          seed=1, filename='switchers_parameters_2cust.pdf')
plot_switchers_parameters(2, [498, 2010], brand_par_names, "Coffee", hdf, gpdh,
                          seed=1, color1='red', name1='GPDH',
                          filename='hdf_not_gpdh_switchers_brand1_2cust.pdf')
# plot_switchers_parameters saves to the working directory; move the files to the figures folder
for f in ('switchers_parameters_2cust.pdf', 'hdf_not_gpdh_switchers_brand1_2cust.pdf'):
    os.replace(f, os.path.join(FIGS, f))
print('wrote 2-customer switcher figures')

