# Figure 23 (fig:profit-gain-density), Web Appendix L, Full Targeting Results, and the gain and 95%
#   interval columns of Table 17 (read from this script's JSON by tab17_coupon_profits.py).
#
# Design (the coupon-targeting exercise of Section 5, Targeting, vectorized):
#   * Policies: for each brand, each model (HDF, GPDH) picks the per-occasion coupon depth
#     (0-25%, 5pp steps) that maximizes its own expected profit (margin 50%, $0.20 issuance
#     cost, promotion flag on when couponed), over the holdout quarters.
#   * Both policies are then evaluated under HDF for each posterior draw. Per-draw totals give a
#     paired posterior distribution of the percent gain -> mean and 95% credible interval, per
#     brand, category and overall. The interval reflects evaluation uncertainty with the
#     policies held fixed.
#   * point_gain, from draw-mean profits, is the point improvement; it agrees closely, not
#     exactly, with the profit columns of Table 17 because it is computed on the thinned draws.
#
# Inputs: the targeting cache outputs/chains/setup_data.pkl (hdf_v1_f4_m32, gpdh_v1_m32).
# Outputs:
#   outputs/metrics/profit_gain_ci.json            (per-brand, per-category and overall gains)
#   outputs/metrics/profit_perdraw.npz           (per-draw profit totals by brand and model)
#   outputs/figures/fig_profit_gain_density.pdf  (Figure 23: distribution of the per-brand gains)
# Run: python scripts/exhibits/fig23_profit_gain.py

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import _lib_targeting as common
from hdf import analysis

paths.ensure_output_dirs()

MARGIN, COST = 0.5, 0.2
DISCOUNTS = np.arange(0, .26, 0.05)
PRICE_IDX, PROMO_IDX = 0, 1
CHUNK = 4000          # observation chunk for draw-level pred_cat calls

print("loading pickle ...", flush=True)
sv = common.setup(use_pickle=True)
data = sv["data"]
n_brands_per_cat = sv["n_brands_per_cat"]
cats = [sv["category_nice_names"][i] for i in range(len(sv["category_nice_names"]))]
n_cats = len(cats)
hdf_draws, gpdh_draws = sv["hdf_beta_draws"], sv["gpdh_beta_draws"]
print("draw shapes:", hdf_draws.shape, gpdh_draws.shape, flush=True)


def policy_for_brand(brand, X, pd_i, id_i, beta_cat):
    """Paper's policy rule, vectorized over observations: per-occasion depth maximizing
    the model's own expected (draw-mean) profit."""
    n_obs, n_brands = X.shape[0], X.shape[1]
    nD = len(DISCOUNTS)
    best_profit = np.full(n_obs, -np.inf)
    best_disc = np.zeros(n_obs)
    for d_i, d in enumerate(DISCOUNTS):
        cf = X.copy()
        prices = cf[:, brand, PRICE_IDX] * (1 - d)
        cf[:, brand, PRICE_IDX] = prices
        if d > 0:
            cf[:, brand, PROMO_IDX] = np.maximum(cf[:, brand, PROMO_IDX], 1.0)
        probs = np.concatenate([
            analysis.pred_cat(cf[a:b], beta_cat.transpose(0, 1, 3, 2),
                              pd_i[a:b], id_i[a:b], out="prob_draws").mean(axis=0)[:, brand]
            for a, b in chunks(n_obs)])
        issued = 1.0 * (d > 0)
        ep = (MARGIN * prices - COST * issued) * probs - COST * issued * (1 - probs)
        upd = ep > best_profit
        best_profit[upd] = ep[upd]
        best_disc[upd] = d
    return best_disc


def chunks(n):
    return [(a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]


def perdraw_profit(brand, X, pd_i, id_i, eval_beta, disc):
    """Per-draw total profit of a fixed per-occasion coupon policy, evaluated under
    eval_beta (HDF): returns vector over draws."""
    cf = X.copy()
    prices = cf[:, brand, PRICE_IDX] * (1 - disc)
    cf[:, brand, PRICE_IDX] = prices
    cf[:, brand, PROMO_IDX] = np.maximum(cf[:, brand, PROMO_IDX], 1.0 * (disc > 0))
    issued = 1.0 * (disc > 0)
    n_obs = X.shape[0]
    tot = None
    for a, b in chunks(n_obs):
        probs = analysis.pred_cat(cf[a:b], eval_beta.transpose(0, 1, 3, 2),
                                  pd_i[a:b], id_i[a:b], out="prob_draws")[:, :, brand]
        contrib = ((MARGIN * prices[a:b] - COST * issued[a:b]) * probs
                   - COST * issued[a:b] * (1 - probs)).sum(axis=1)
        tot = contrib if tot is None else tot + contrib
    return tot   # (n_draws,)


results = []
t0 = time.time()
for cat in range(n_cats):
    cat_X, pd_idx, id_idx, hdf_cat = analysis.extract_cat_data(cat, n_cats, n_brands_per_cat, data, hdf_draws)
    gpdh_cat = analysis.extract_cat_data(cat, n_cats, n_brands_per_cat, data, gpdh_draws)[3]
    test = pd_idx >= 44
    Xt, pdt, idt = cat_X[test], pd_idx[test], id_idx[test]
    n_brands = cat_X.shape[1]
    for brand in range(n_brands):
        hdf_disc = policy_for_brand(brand, Xt, pdt, idt, hdf_cat)
        gpdh_disc = policy_for_brand(brand, Xt, pdt, idt, gpdh_cat)
        pi_h = perdraw_profit(brand, Xt, pdt, idt, hdf_cat, hdf_disc)
        pi_g = perdraw_profit(brand, Xt, pdt, idt, hdf_cat, gpdh_disc)
        gain_draws = 100.0 * (pi_h - pi_g) / pi_g
        results.append(dict(
            category=cats[cat], cat_idx=cat, brand=brand,
            point_gain=float(100.0 * (pi_h.mean() - pi_g.mean()) / pi_g.mean()),
            gain_mean=float(gain_draws.mean()),
            gain_lo=float(np.percentile(gain_draws, 2.5)),
            gain_hi=float(np.percentile(gain_draws, 97.5)),
            pi_h_draws_sum=pi_h.tolist(), pi_g_draws_sum=pi_g.tolist(),
        ))
        r = results[-1]
        print(f"{cats[cat]:>13s} brand {brand}: gain {r['gain_mean']:6.2f}% "
              f"[{r['gain_lo']:6.2f}, {r['gain_hi']:6.2f}]  ({time.time()-t0:5.0f}s)", flush=True)

# category + overall aggregation (per draw, paired)
agg = {}
for cat in range(n_cats):
    rs = [r for r in results if r['cat_idx'] == cat]
    H = np.sum([np.array(r['pi_h_draws_sum']) for r in rs], axis=0)
    G = np.sum([np.array(r['pi_g_draws_sum']) for r in rs], axis=0)
    g = 100.0 * (H - G) / G
    mean_of_brand_gains = float(np.mean([r['gain_mean'] for r in rs]))
    agg[cats[cat]] = dict(pooled_gain_mean=float(g.mean()),
                          pooled_gain_lo=float(np.percentile(g, 2.5)),
                          pooled_gain_hi=float(np.percentile(g, 97.5)),
                          avg_brand_gain=mean_of_brand_gains)
H = np.sum([np.array(r['pi_h_draws_sum']) for r in results], axis=0)
G = np.sum([np.array(r['pi_g_draws_sum']) for r in results], axis=0)
g = 100.0 * (H - G) / G
overall = dict(pooled_gain_mean=float(g.mean()), pooled_gain_lo=float(np.percentile(g, 2.5)),
               pooled_gain_hi=float(np.percentile(g, 97.5)))

slim = [{k: v for k, v in r.items() if not k.endswith('_draws_sum')} for r in results]
out = dict(design="policies fixed as in paper; both evaluated under HDF per posterior draw; "
                  "paired per-draw percent gains -> mean + 95% CI",
           margin=MARGIN, coupon_cost=COST, discounts=DISCOUNTS.tolist(),
           brands=slim, categories=agg, overall=overall)
with open(os.path.join(paths.METRICS_DIR, 'profit_gain_ci.json'), 'w') as f:
    json.dump(out, f, indent=1)
np.savez_compressed(os.path.join(paths.METRICS_DIR, 'profit_perdraw.npz'),
                    **{f"c{r['cat_idx']}b{r['brand']}_h": np.array(r['pi_h_draws_sum']) for r in results},
                    **{f"c{r['cat_idx']}b{r['brand']}_g": np.array(r['pi_g_draws_sum']) for r in results})
print("json + npz written", flush=True)

# ---------------- figures (Helvetica) ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 12,
                     "ytick.labelsize": 12})

gains = [r['gain_mean'] for r in results]

# Figure 23: distribution of the per-brand gains, with the mean marked
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.hist(gains, bins=14, color="#4C72B0", alpha=0.85, edgecolor="white")
ax.axvline(np.mean(gains), color="black", linestyle="--", linewidth=1.4)
ax.text(np.mean(gains), ax.get_ylim()[1]*0.95, f"  mean = {np.mean(gains):.1f}%", va="top", fontsize=13)
ax.set_xlabel("Percent gain in expected profit, HDF- vs.\nGPDH-based coupon targeting (per brand)")
ax.set_ylabel("Number of brands")
plt.tight_layout()
plt.savefig(os.path.join(paths.FIGURES_DIR, 'fig_profit_gain_density.pdf'), bbox_inches='tight')

print("Figure 23 written; total", f"{time.time()-t0:.0f}s", flush=True)
