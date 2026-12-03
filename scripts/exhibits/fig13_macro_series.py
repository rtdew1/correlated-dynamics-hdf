# Figure 13 (fig:macro-series), Web Appendix D, Macroeconomic Data: the three macroeconomic series used
#   as observed factors (CPI, employment, federal funds rate), standardized, over the 48 sample
#   quarters, with the Great Recession shaded. It shows employment's fall and slow recovery, the
#   funds rate falling to zero, and the CPI's near-linear trend (the reason for the identification
#   caution in Web Appendix D).
# Input: data/macro/macro_combined.csv (quarterly means of FRED CPIAUCSL, CE16OV and DFF; quarters
#   1-48 = 2001Q1..2012Q4). Each series is z-scored over the sample, as in the model.
# Output: outputs/figures/macro_series.pdf
# Run: python scripts/exhibits/fig13_macro_series.py   (seconds)

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import numpy as np
import pandas as pd

df = pd.read_csv(str(paths.MACRO_CSV)).set_index('quarter')
# Legend labels are the series' plain names (FRED mnemonics are listed in the header above).
SERIES = [('avg_cpi_urban', 'CPI', '-', '#1a5276'),
          ('avg_employment', 'Employment', '--', '#b03a2e'),
          ('avg_interest_rate', 'Federal funds rate', ':', '#1e8449')]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Legend outside the axes on the right, so the curves do not cover it.
fig, ax = plt.subplots(figsize=(10, 3.8))
for col, label, ls, color in SERIES:
    z = (df[col] - df[col].mean()) / df[col].std()
    ax.plot(df.index, z, ls, lw=2.4, color=color, label=label)
# Great Recession: 2007Q4-2009Q2 = quarters 28-34 in the 1-indexed sample numbering.
ax.axvspan(28, 34, color='gray', alpha=0.25, lw=0)
ax.axhline(0, color='black', lw=0.7)
ax.set_xlabel('quarter (1 = 2001Q1)', fontsize=13)
ax.set_ylabel('standardized value', fontsize=13)
ax.set_xlim(1, 48)
ax.tick_params(labelsize=11)
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=12, frameon=False)
fig.savefig(f'{paths.FIGURES_DIR}/macro_series.pdf', bbox_inches='tight')
print('wrote figures/macro_series.pdf', flush=True)
