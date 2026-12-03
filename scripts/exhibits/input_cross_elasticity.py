# Own- and cross-price elasticity matrices of aggregate choice shares, per category, from the HDF chain
#   hdf_v1_f4_m32. Closed-form logit aggregate-share elasticities, computed per posterior draw and
#   summarized as mean and 95% credible interval, averaged over the training quarters. The
#   elasticities are evaluated at brand-average price and brand-average observed promotion exposure.
# Output: outputs/metrics/cross_elasticity.json, read by fig12_cross_elasticity.py (Figure 12,
#   Table 4) and, for brand counts only, by tab06_macro_loadings.py; its diagonals give the own-price
#   range quoted in Web Appendix A (num:041).
# Run: python scripts/exhibits/input_cross_elasticity.py

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json
import numpy as np
from hdf import data_processing, analysis
from hdf.util import load_chain

NC = str(paths.chain_path('hdf_v1_f4_m32'))
CATS = ["Coffee", "PaperTowels", "Soda", "ToiletPaper", "Cereal", "Mustard", "Ketchup"]
N_TRAIN = 44   # periods 0..43; matches the paper's forecast split

print(f'chain: {NC}', flush=True)
data, nbpc = data_processing.process(str(paths.CAT_CSV))
n_cats = len(nbpc)
n_nz = int(nbpc.sum() - n_cats)

az_res = load_chain(NC)   # reads the chain, draws stacked into sample, under arviz 0.x and 1.x
lf, beta_draws = analysis.infer_deterministics_mcdh_global(az_res, kernel='matern32', constmf=True)
del lf
n_iters = beta_draws.shape[0]
print(f'beta_draws {beta_draws.shape}', flush=True)

# brand-average prices and promo exposures per category (features 0 and 1), from
# category observations -- both covariates evaluated at data-typical levels
cat_brand_idx, i = [], 0
for c in range(n_cats):
    cat_brand_idx.append(list(range(i, i + nbpc[c]))); i += nbpc[c]
avg_price = {c: np.array([data['X'][data['cat'] == c][:, b, 0].mean() for b in cat_brand_idx[c]])
             for c in range(n_cats)}
avg_promo = {c: np.array([data['X'][data['cat'] == c][:, b, 1].mean() for b in cat_brand_idx[c]])
             for c in range(n_cats)}

# per-category nonzero-intercept rows in beta
nz_rows, i = {}, 0
for c in range(n_cats):
    nz_rows[c] = list(range(i, i + nbpc[c] - 1)); i += nbpc[c] - 1

# ======================================================================================
# ELASTICITY COMPUTATION. For each category, draw, and training quarter:
#   1. build each person's utilities at brand-average prices and brand-average promo
#      exposure;
#   2. softmax -> person-level choice probabilities p_i, aggregate share S = mean_i(p_i);
#   3. closed-form aggregate-share elasticity of brand k w.r.t. price of brand j:
#        E_kj = (p_j / S_k) * mean_i[ p_ik * beta_i^price * (1{k=j} - p_ij) ]
#      (the mixed-logit aggregate elasticity: individual logit elasticities weighted by
#      each person's choice probability; heterogeneity is why cross effects are
#      asymmetric and IIA fails at the aggregate level). Promo does not enter the
#      derivative (it is a price elasticity holding promo fixed); it moves the
#      probabilities, i.e. WHERE the elasticity is evaluated.
# Average over quarters within a draw, then summarize over draws (mean + 95% CI).
# ======================================================================================
out = {'nc': NC,
       'scenario': 'brand-average prices and brand-average promo exposure, averaged over training periods',
       'categories': {}}
for c in range(n_cats):
    J = int(nbpc[c])
    pv, pm = avg_price[c], avg_promo[c]                   # (J,), (J,)
    price_row = n_nz + 2 * c                              # price coef row
    promo_row = price_row + 1                             # promo coef row
    E_draws = np.zeros((n_iters, J, J))

    def accumulate(E, it, p, pcoef_t, S):
        for k in range(J):
            for j in range(J):
                d = 1.0 if k == j else 0.0
                E[it, k, j] += pv[j] / S[k] * np.mean(p[:, k] * pcoef_t * (d - p[:, j]))

    for it in range(n_iters):
        icept = beta_draws[it][nz_rows[c]]                # (J-1, people, periods)
        pcoef = beta_draws[it][price_row]                 # (people, periods)
        mcoef = beta_draws[it][promo_row]                 # (people, periods)
        for t in range(N_TRAIN):
            util = np.zeros((icept.shape[1], J))
            util[:, 0] = pcoef[:, t] * pv[0]
            for b in range(1, J):
                util[:, b] = icept[b - 1, :, t] + pcoef[:, t] * pv[b]
            util = util + mcoef[:, t][:, None] * pm[None, :]   # promo at brand average
            e = np.exp(util - util.max(1, keepdims=True))
            p = e / e.sum(1, keepdims=True)               # (people, J)
            accumulate(E_draws, it, p, pcoef[:, t], p.mean(0))
    E_draws /= N_TRAIN
    Em = E_draws.mean(0)
    out['categories'][CATS[c]] = {
        'avg_price': pv.tolist(),
        'avg_promo': pm.tolist(),
        'E_mean': Em.tolist(),
        'E_q2.5': np.percentile(E_draws, 2.5, axis=0).tolist(),
        'E_q97.5': np.percentile(E_draws, 97.5, axis=0).tolist(),
    }
    print(f'{CATS[c]}: own diag = {np.round(np.diag(Em), 2)}', flush=True)

with open(f'{paths.METRICS_DIR}/cross_elasticity.json', 'w') as f:
    json.dump(out, f, indent=2)

print('done', flush=True)
