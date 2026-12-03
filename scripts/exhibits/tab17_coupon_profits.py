"""Table 17 (tab:coupon_profits), Web Appendix L, Full Targeting Results: Optimal brand profits under
targeted coupons, by brand; plus the seven category-level average profit improvements of HDF-based over
GPDH-based targeting quoted in the main text (Section 5, Targeting).

Design (the paper's, unchanged). For each brand of each category, over the 4 holdout quarters (periods
44-47), each model picks for every purchase occasion the coupon depth d in {0, 5, ..., 25%} that
maximizes that model's posterior-mean expected profit
    E[profit | d] = (m * p * (1 - d) - c * 1[d > 0]) * P(choose brand | d) - c * 1[d > 0] * (1 - P),
with margin m = 50%, issuance cost c = $0.20, and the promotion flag switched on whenever d > 0. Both
policies are then evaluated under HDF (posterior mean over draws): "HDF Profit" is the HDF policy's
expected profit summed over occasions, "GPDH Profit" the GPDH policy's, both under HDF. Percent gain =
100 * (HDF - GPDH) / GPDH. The inline numbers are the unweighted means of the brand gains by category.

The script evaluates every occasion at once for each depth (ties go to the smallest depth, as np.argmax
does). The 95% interval column is not recomputed here: it is read from profit_gain_ci.json, written by
scripts/exhibits/fig23_profit_gain.py (default outputs/metrics/profit_gain_ci.json; when that has not been
run, the copy reference/paper_metrics/profit_gain_ci.json the paper was built from).
Inputs: the targeting cache built by _lib_targeting.py from hdf_v1_f4_m32 and gpdh_v1_m32; profit_gain_ci.json.
Outputs: outputs/tables/tab17_coupon_profits.tex (the tabular the paper prints);
outputs/metrics/tab17_coupon_profits.json (per-brand profits, gains, and the policies' coupon shares);
outputs/metrics/targeting_inline_numbers.json (the seven category averages).
Run: python scripts/exhibits/tab17_coupon_profits.py   (a few minutes after the cache loads)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import json
import time
from pathlib import Path

import numpy as np

from hdf import paths, analysis
import _lib_targeting as common
from _lib_recession import write_json

MARGIN, COST = 0.5, 0.2
DISCOUNTS = np.arange(0, .26, 0.05)
PRICE_F, PROMO_F = 0, 1             # feature positions in X
HOLDOUT_START = 44
CHUNK = 4000
# order in which the main text quotes the category averages
INLINE_ORDER = ['Soda', 'Coffee', 'Mustard', 'Cereal', 'Paper Towels', 'Ketchup', 'Toilet Paper']


def expected_profit_by_depth(brand, X, pd_i, id_i, beta_cat):
    """(n_depths, n_obs) posterior-mean expected profit of couponing `brand` at each depth."""
    bt = beta_cat.transpose(0, 1, 3, 2)
    out = np.empty((len(DISCOUNTS), X.shape[0]))
    for k, d in enumerate(DISCOUNTS):
        cf = X.copy()
        prices = cf[:, brand, PRICE_F] * (1 - d)
        cf[:, brand, PRICE_F] = prices
        cf[:, brand, PROMO_F] = np.maximum(cf[:, brand, PROMO_F], 1 * (d > 0))
        issued = COST * (d > 0)
        for a in range(0, X.shape[0], CHUNK):
            b = min(a + CHUNK, X.shape[0])
            p = analysis.pred_cat(cf[a:b], bt, pd_i[a:b], id_i[a:b], out='prob_draws')[:, :, brand]
            out[k, a:b] = ((MARGIN * prices[a:b] - issued) * p - issued * (1 - p)).mean(axis=0)
    return out


def money(x):
    return r'\$' + f'{x:,.2f}'


def pct2(x):
    s = f'{x:.2f}'
    return '0.00' if s == '-0.00' else s


def main():
    t0 = time.time()
    ap = common.add_fit_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument('--profit-ci', default=None,
                    help='profit_gain_ci.json from fig23_profit_gain.py (default outputs/metrics, '
                         'else reference/paper_metrics)')
    args = ap.parse_args()
    ci_path = Path(args.profit_ci).expanduser().resolve() if args.profit_ci else None
    if ci_path is None:
        ci_path = paths.METRICS_DIR / 'profit_gain_ci.json'
        if not ci_path.exists():
            ci_path = paths.REPO_ROOT / 'reference' / 'paper_metrics' / 'profit_gain_ci.json'
            print(f'note: {paths.METRICS_DIR.name}/profit_gain_ci.json not found (run fig23_profit_gain.py); '
                  f'using the paper-vintage reference copy for the interval column')
    with open(ci_path) as f:
        ci = {(r['cat_idx'], r['brand']): r for r in json.load(f)['brands']}

    inputs = common.setup_from_args(args)
    data, nbpc = inputs['data'], inputs['n_brands_per_cat']
    cats = inputs['category_nice_names']
    n_cats = len(cats)

    rows = []
    for cat in range(n_cats):
        cat_X, pd_idx, id_idx, hdf_cat = analysis.extract_cat_data(cat, n_cats, nbpc, data, inputs['hdf_beta_draws'])
        gpdh_cat = analysis.extract_cat_data(cat, n_cats, nbpc, data, inputs['gpdh_beta_draws'])[3]
        test = pd_idx >= HOLDOUT_START
        Xt, pdt, idt = cat_X[test], pd_idx[test], id_idx[test]
        for brand in range(cat_X.shape[1]):
            ep_h = expected_profit_by_depth(brand, Xt, pdt, idt, hdf_cat)
            ep_g = expected_profit_by_depth(brand, Xt, pdt, idt, gpdh_cat)
            pol_h, pol_g = np.argmax(ep_h, axis=0), np.argmax(ep_g, axis=0)
            obs = np.arange(Xt.shape[0])
            hdf_profit = float(ep_h[pol_h, obs].sum())
            gpdh_profit = float(ep_h[pol_g, obs].sum())          # GPDH policy evaluated under HDF
            gain = 100 * (hdf_profit - gpdh_profit) / gpdh_profit
            r = ci[(cat, brand)]
            rows.append({'category': cats[cat], 'cat_idx': cat, 'brand': brand, 'n_occasions': int(len(obs)),
                         'hdf_profit': hdf_profit, 'gpdh_profit': gpdh_profit, 'percent_gain': gain,
                         'interval_lo': r['gain_lo'], 'interval_hi': r['gain_hi'],
                         'hdf_share_couponed': float(np.mean(pol_h > 0)),
                         'gpdh_share_couponed': float(np.mean(pol_g > 0))})
            print(f"{cats[cat]:>13s} brand {brand}: HDF {hdf_profit:10.2f}  GPDH {gpdh_profit:10.2f}  "
                  f"gain {gain:6.2f}%  ({time.time() - t0:5.0f} s)", flush=True)

    inline = {c: float(np.mean([r['percent_gain'] for r in rows if r['category'] == c])) for c in INLINE_ORDER}

    body = [r'{\setstretch{1.0}\small\renewcommand{\arraystretch}{1.05}%', r'\begin{tabular}{llrrrc}', r'\hline',
            r'Category & Brand & HDF Profit & GPDH Profit & Percent Gain (\%) & 95\% Interval \\', r'\hline']
    for r in rows:
        body.append(f"{r['category']} & {r['brand']} & {money(r['hdf_profit'])} & {money(r['gpdh_profit'])} & "
                    f"{pct2(r['percent_gain'])} & $[{pct2(r['interval_lo'])},\\, {pct2(r['interval_hi'])}]$ \\\\")
    body += [r'\hline', r'\end{tabular}}', '']
    out_tex = paths.table_path('tab17_coupon_profits.tex')
    out_tex.write_text('\n'.join(body))

    try:
        ci_rel = str(ci_path.relative_to(paths.REPO_ROOT))
    except (AttributeError, ValueError):
        ci_rel = _os.path.basename(str(ci_path))
    design = {'margin': MARGIN, 'coupon_cost': COST, 'discounts': DISCOUNTS, 'holdout_periods': '44-47',
              'evaluation_model': 'HDF (posterior mean over draws)'}
    out_json = paths.metrics_path('tab17_coupon_profits.json')
    write_json(out_json, {'exhibit': 'Table 17 (tab:coupon_profits)',
                          'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit}, 'design': design,
                          'interval_source': ci_rel, 'brands': rows})
    out_inline = paths.metrics_path('targeting_inline_numbers.json')
    write_json(out_inline, {'exhibit': 'Section 5 Implications > Targeting, inline: average profit improvement '
                                       'of HDF- over GPDH-based targeting, by category (mean of brand gains, %)',
                            'fits': {'hdf': args.hdf_fit, 'gpdh': args.gpdh_fit}, 'design': design,
                            'category_average_percent_gain': inline,
                            'max_brand_gain': max(rows, key=lambda r: r['percent_gain'])})
    print('category averages: ' + ', '.join(f'{c} {v:.2f}%' for c, v in inline.items()))
    print(f'wrote {out_tex}\nwrote {out_json}\nwrote {out_inline}')
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
