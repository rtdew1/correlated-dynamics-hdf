"""Simulate the synthetic brand-choice panel in the layout of data/cat.csv: generated prices and promotions,
choices from the HDF model with generating parameters taken from the paper's HDF chain.

Inputs (both in simulated_example/data/, both committed):
  category_calibration.json   category-level aggregates of the IRI panel (calibrate_categories.py): brands per
                              category, purchases per household per quarter, mean and SD of log price pooled over
                              the category, promotion frequency. Nothing below category level.
  generating_params.npz       the paper chain's posterior-mean factor paths and a pool of synthetic households'
                              coefficients (extract_generating_params.py): real households' posterior means
                              resampled with replacement, noised at 0.25 of each parameter's cross-household SD,
                              shuffled.

No IRI row, resampled IRI row or brand-level statistic of the panel enters any file this script writes.

Purchase occasions. Household i's count in category c and quarter t is Poisson with mean
    m_c * A_i * g_ic * s_it / mu * trend_t,
m_c the category's purchases per household per quarter; A_i ~ Gamma(shape a, mean 1), the household's shopping
level, shared by all categories; g_ic ~ Gamma(shape k_c, mean 1), its taste for the
category; s_it in {0, 1} whether it shops at all in quarter t, a two-state Markov chain with stationary
probability pi_i ~ Beta(mean mu, concentration kappa) and lag-1 autocorrelation rho, so that idle quarters come
in runs and some households are idle far more often than others; trend_t proportional to exp(tau t), scaled to
average one over the quarters. Every factor averages one, so the expected count still matches m_c. The week is
uniform within the quarter. a, k_c, mu, kappa and rho are fitted (calibrate_categories.py) so that the
panel-level summaries of activity_moments() match those of the IRI panel, and tau is the slope of the log of
the IRI panel's purchases per household over quarters (category_calibration.json, household_activity).

Prices and promotions, per category, generated rather than taken from the data. Each (occasion, brand) cell is
on promotion with the category's promotion frequency, the promoted volume share then Beta(PROMO_BETA). The
latent log price of brand b at an occasion in quarter q is
    x = sqrt(s_B) a_b + sqrt(s_C) c_q + sqrt(s_Q) u_bq + sqrt(s_W) e + log(1 - PROMO_PRICE_CUT promo) / sd_c,
a_b ~ N(0, 1) drawn once per synthetic brand; c_q, the quarter movement common to the category's brands, and
u_bq, a brand's own quarter movement, stationary AR(1) paths over quarters with unit variance; e ~ N(0, 1). The
shares s_B, s_C, s_Q, s_W and the two AR(1) persistences are the category's calibrated values
(price_variance_shares, price_quarter_persistence); each part (the promotion term counted in the within part)
is standardized over the category's cells before it is weighted, so the realized shares match the
calibration; x is then shifted and scaled over all of the category's cells to the category's pooled log-price
mean and SD. The promotion depth and the promoted-share distribution
are fixed constants below, not estimated from the panel.

Choices. beta_it = alpha_i + sum_l softplus(w_il) f_l(t) (hdf/model.py, mcdh_global, 4 factors) with alpha_i
and w_il the first --n-households rows of the pool and f the four factor paths; choices are Gumbel-max logit
draws through hdf.sim.get_choices (sim=True).

Outputs (--out-dir, default simulated_example/data/: a data folder the scripts read through HDF_DATA_DIR):
  cat.csv                     the panel, in the schema of data/README.md, synthetic PANIDs from 9000001
  truth.npz                   the generating parameters, the coefficients beta and the seeds
  sim_provenance.json         seed, sizes, occasions per household, input hashes, parameter source, achieved
                              aggregates next to the calibration, choice shares
  category_table.csv, <category>_brand_table.csv   lookup tables with synthetic brand names

The repository's own data/ folder is refused as --out-dir, so its lookup tables are never overwritten.

Run: python simulated_example/simulate_panel.py --seed 20261103 --n-households 200
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root, so `import hdf` works from any cwd
from hdf import sim  # noqa: E402

N_FEATS = 2
FIRST_WEEK = 1114                     # IRI week of 2001-01-01, as in cat.csv

# Fixed design constants (not estimated from the panel)
PROMO_PRICE_CUT = 0.3                 # price falls by 30% of the promoted volume share
PROMO_BETA = (2.0, 2.5)               # promoted volume share when on promotion
NO_IRI_ROW = ('No IRI row, no resampled IRI row, no brand-, household-, store- or week-level statistic of the IRI '
              'panel and no real household\'s parameters enter any file under simulated_example/: prices and '
              'promotions are generated from category-level aggregates, and the households\' coefficients are '
              'noised resamples of posterior means.')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_layout(n_brands):
    """Type ('icept', 'price', 'promo') and category of each coefficient, in the model's order: the
    non-baseline brand intercepts category by category, then (price, promotion) for each category."""
    types, cats = [], []
    for c, nb in enumerate(n_brands):
        types += ['icept'] * (nb - 1); cats += [c] * (nb - 1)
    for c in range(len(n_brands)):
        types += ['price', 'promo']; cats += [c, c]
    return np.array(types), np.array(cats)


def price_structure(d, nb):
    """Category-level structure of log price over (row, brand) cells: variance shares of the brand means, the
    quarter movement common to the brands, the brand-specific quarter movement and the within-brand-quarter rest,
    and the lag-1 autocorrelations of the two quarter parts. Only these scalars leave the function."""
    long = pd.concat([pd.DataFrame({'b': b, 'q': d['Quarter'].to_numpy(), 'p': d[f'price{b + 1}'].to_numpy(float)})
                      for b in range(nb)])
    long = long[np.isfinite(long['p']) & (long['p'] > 0)]
    lp = np.log(long['p'].to_numpy())
    bm = long.assign(lp=lp).groupby('b')['lp'].transform('mean').to_numpy()
    bqm = long.assign(lp=lp).groupby(['b', 'q'])['lp'].transform('mean').to_numpy()
    dev = bqm - bm
    common_q = pd.Series(dev).groupby(long['q'].to_numpy()).mean()
    common = common_q.reindex(long['q'].to_numpy()).to_numpy()
    ss = {'between_brands': np.sum((bm - lp.mean()) ** 2), 'common_quarter': np.sum(common ** 2),
          'brand_quarter': np.sum((dev - common) ** 2), 'within_brand_quarter': np.sum((lp - bqm) ** 2)}
    tot = sum(ss.values())
    shares = {k: float(v / tot) for k, v in ss.items()}
    cq = common_q.sort_index().to_numpy()
    idio = pd.DataFrame({'b': long['b'].to_numpy(), 'q': long['q'].to_numpy(), 'x': dev - common}) \
        .groupby(['b', 'q'])['x'].mean().unstack(0).sort_index()
    rho_b = [np.corrcoef(idio[b].to_numpy()[:-1], idio[b].to_numpy()[1:])[0, 1] for b in idio
             if np.isfinite(idio[b]).sum() > 5]
    persistence = {'common_quarter': float(np.corrcoef(cq[:-1], cq[1:])[0, 1]),
                   'brand_quarter': float(np.nanmean(rho_b))}
    return shares, persistence


def ar1_paths(rng, n_quarters, n_paths, rho):
    """Stationary AR(1) paths over quarters with unit variance, (quarters, paths)."""
    rho = float(np.clip(rho, -0.99, 0.99))
    u = np.empty((n_quarters, n_paths))
    u[0] = rng.normal(size=n_paths)
    for t in range(1, n_quarters):
        u[t] = rho * u[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=n_paths)
    return u


def activity_moments(C):
    """Panel-level summaries of purchase activity from counts C (households, categories, quarters): the spread of
    households' total purchases (SD of log(1 + total)), the mean correlation across categories of log(1 + a
    household's total in the category), the coefficient of variation of the household totals in each category,
    and the mean, the SD across households and the within-household lag-1 autocorrelation of the share of
    quarters in which a household buys anything. No single household's value leaves the function."""
    return activity_summaries(C.sum(2), C.sum(1) > 0)


def activity_summaries(hc, a):
    """activity_moments() from the household-category totals hc (households, categories) and the indicators a
    (households, quarters) of a quarter with any purchase."""
    tot = hc.sum(1)
    act = a.mean(1)
    dem = a - act[:, None]
    cc = np.corrcoef(np.log1p(hc).T)
    k = hc.shape[1]
    return {'sd_log_household_total': float(np.log1p(tot).std()),
            'cross_category_correlation': float(cc[~np.eye(k, dtype=bool)].mean()),
            'cv_household_category_total': [float(hc[:, c].std() / hc[:, c].mean()) for c in range(k)],
            'active_share_mean': float(act.mean()),
            'active_share_sd': float(act.std()),
            'active_lag1_autocorrelation': float((dem[:, 1:] * dem[:, :-1]).sum() / (dem ** 2).sum())}


def activity_uniforms(rng, n_households, n_categories, n_quarters):
    """The household-level draws of the occasion model, in a fixed order (same seed, same draws)."""
    return {'level': rng.random(n_households), 'taste': rng.random((n_households, n_categories)),
            'pi': rng.random(n_households), 'present': rng.random((n_households, n_quarters))}


def presence(u, act):
    """(households, quarters) indicators s_it of the Markov chain, by inverse CDF from the uniforms u"""
    mu, kap, rho = act['presence_mean'], act['presence_concentration'], act['presence_persistence']
    pi = stats.beta.ppf(u['pi'], mu * kap, (1 - mu) * kap)
    s = np.empty(u['present'].shape, bool)
    s[:, 0] = u['present'][:, 0] < pi
    for t in range(1, s.shape[1]):
        p = np.where(s[:, t - 1], pi + rho * (1 - pi), pi * (1 - rho))
        s[:, t] = u['present'][:, t] < p
    return s


def volume_trend(act, n_quarters):
    tr = np.exp(act['volume_trend_per_quarter'] * np.arange(n_quarters))
    return tr / tr.mean()


def activity_rates(u, m, act):
    """Expected counts (households, categories, quarters) under the occasion model of the module docstring, with
    the parameters act (category_calibration.json, household_activity/parameters), from the uniforms u."""
    k = np.asarray(act['category_taste_shape'], float)
    a, mu = act['shopping_level_shape'], act['presence_mean']
    level = stats.gamma.ppf(u['level'], a) / a
    taste = stats.gamma.ppf(u['taste'], k[None, :]) / k[None, :]
    s = presence(u, act)
    return (np.asarray(m)[None, :, None] * level[:, None, None] * taste[:, :, None]
            * (s[:, None, :] / mu) * volume_trend(act, s.shape[1])[None, None, :])


def simulate_counts(rng, m, act, n_households, n_quarters):
    """Purchase counts (households, categories, quarters): Poisson draws at activity_rates()."""
    u = activity_uniforms(rng, n_households, len(m), n_quarters)
    return rng.poisson(activity_rates(u, m, act))


def simulate_occasions(rng, calib, n_households, n_quarters):
    cats = list(calib['categories'].values())
    n_brands = np.array([c['n_brands'] for c in cats])
    m = np.array([c['purchases_per_household_quarter'] for c in cats])
    counts = simulate_counts(rng, m, calib['household_activity']['parameters'], n_households, n_quarters)
    hh, cat, q = np.nonzero(counts)
    reps = counts[hh, cat, q]
    hh, cat, q = np.repeat(hh, reps), np.repeat(cat, reps), np.repeat(q, reps)
    n = len(hh)
    week = FIRST_WEEK + 13 * q + rng.integers(0, 13, size=n)

    price = np.full((n, n_brands.max()), np.nan)
    promo = np.full((n, n_brands.max()), np.nan)
    for c, cc in enumerate(cats):
        sel = cat == c
        k, nb = sel.sum(), n_brands[c]
        on = rng.random((k, nb)) < cc['promotion_frequency']
        pr = np.where(on, rng.beta(*PROMO_BETA, size=(k, nb)), 0.0)
        sh, rho = cc['price_variance_shares'], cc['price_quarter_persistence']
        a = rng.normal(size=nb)                                                 # brand offsets, once per brand
        common = ar1_paths(rng, n_quarters, 1, rho['common_quarter'])[:, 0]     # shared by the category's brands
        own = ar1_paths(rng, n_quarters, nb, rho['brand_quarter'])              # each brand's own movement
        within = rng.normal(size=(k, nb)) + np.log1p(-PROMO_PRICE_CUT * pr) / cc['log_price_sd']   # incl. promotions
        parts = {'between_brands': np.broadcast_to(a[None, :], (k, nb)),
                 'common_quarter': np.broadcast_to(common[q[sel]][:, None], (k, nb)),
                 'brand_quarter': own[q[sel]], 'within_brand_quarter': within}
        # each part scaled to its calibrated share of the variance over the category's cells
        x = sum(np.sqrt(sh[n]) * (v - v.mean()) / v.std() for n, v in parts.items())
        logp = cc['log_price_mean'] + cc['log_price_sd'] * (x - x.mean()) / x.std()
        price[sel, :nb] = np.exp(logp)
        promo[sel, :nb] = pr
    return dict(hh=hh, cat=cat, quarter=q, week=week, price=price, promo=promo, n_brands=n_brands, counts=counts)


def write_lookup_tables(out_dir, calib):
    names = list(calib['categories'])
    pd.DataFrame({'category': names, 'category_id': [str(i + 1) for i in range(len(names))]}) \
        .to_csv(out_dir / 'category_table.csv', index=False)
    for name, cc in calib['categories'].items():
        nb = cc['n_brands']
        brands = ['composite'] + [f'SIM BRAND {b}' for b in range(1, nb)] + ['SIM PRIVATE LABEL']
        pd.DataFrame({'sub_brand': brands, 'sub_id': range(nb + 1)}).to_csv(out_dir / f'{name}_brand_table.csv', index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, required=True, help='generating seed (run_example.sh sets it)')
    ap.add_argument('--n-households', type=int, required=True)
    ap.add_argument('--calibration', default=str(HERE / 'data' / 'category_calibration.json'))
    ap.add_argument('--params', default=str(HERE / 'data' / 'generating_params.npz'))
    ap.add_argument('--out-dir', default=str(HERE / 'data'),
                    help='data folder to write (default simulated_example/data); not the repository\'s data/')
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == (HERE.parent / 'data').resolve():
        sys.exit(f'{out_dir} holds the real panel\'s lookup tables; write the synthetic panel elsewhere')
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(args.calibration).read_text())
    gp = dict(np.load(args.params))
    gp_meta_path = Path(args.params).with_suffix('.json')
    gp_meta = json.loads(gp_meta_path.read_text()) if gp_meta_path.exists() else {}
    n_quarters = int(calib['n_quarters'])
    if args.n_households > gp['pool_alpha'].shape[0]:
        sys.exit(f'--n-households {args.n_households} exceeds the pool of {gp["pool_alpha"].shape[0]} synthetic households')

    # Coefficients
    N = args.n_households
    alpha = gp['pool_alpha'][:N]                                     # (households, pars)
    w_unc = gp['pool_weights_unconstrained'][:N].transpose(1, 0, 2)  # (factors, households, pars)
    weights = np.log1p(np.exp(w_unc))                                # softplus, as in the model
    factors = gp['factors']                                          # (factors, quarters)
    betas = alpha[:, :, None] + np.einsum('lip,lt->ipt', weights, factors)
    # Realised loading correlation of the generating households: the second-moment correlation of w (the model
    # has w ~ N(0, D Lambda_omega D), mean zero), pooled over factors
    W = w_unc.reshape(-1, w_unc.shape[2])
    S = W.T @ W / W.shape[0]
    weight_corr = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))

    rng_occ = np.random.default_rng([args.seed, 2])
    occ = simulate_occasions(rng_occ, calib, N, n_quarters)
    n_brands = occ['n_brands']
    par_type, par_cat = parameter_layout(n_brands)
    assert len(par_type) == alpha.shape[1]

    # Design matrix in the layout data_processing.process_iri builds: (occasions, 31 brands, 2 features)
    n = len(occ['hh'])
    starts = np.concatenate([[0], np.cumsum(n_brands)[:-1]])
    X = np.zeros((n, n_brands.sum(), N_FEATS))
    for c in range(len(n_brands)):
        sel = occ['cat'] == c
        sl = slice(starts[c], starts[c] + n_brands[c])
        X[sel, sl, 0] = occ['price'][sel, :n_brands[c]]
        X[sel, sl, 1] = occ['promo'][sel, :n_brands[c]]
    rng_choice = np.random.default_rng([args.seed, 3])
    y = sim.get_choices(betas, X, occ['hh'], occ['cat'], occ['quarter'], n_brands, sim=True, rng=rng_choice)
    for c in range(len(n_brands)):
        chosen = np.unique(y[occ['cat'] == c])
        if len(chosen) != n_brands[c]:
            raise RuntimeError(f'category {c}: only brands {chosen} chosen; process_iri would drop the others')

    df = pd.DataFrame({'PANID': 9_000_000 + occ['hh'] + 1, 'WEEK': occ['week'], 'sub_id': y + 1})
    for b in range(n_brands.max()):
        df[f'price{b + 1}'] = occ['price'][:, b]
    for b in range(n_brands.max()):
        df[f'promotion{b + 1}'] = occ['promo'][:, b]
    df['Quarter'] = occ['quarter'] + 1
    df['category_id'] = occ['cat'] + 1
    df['id'] = occ['hh'] + 1
    df = df.sort_values(['id', 'category_id', 'WEEK'], kind='stable').reset_index(drop=True)
    df['obs_quarter'] = df.groupby(['id', 'category_id', 'Quarter']).cumcount() + 1
    csv = out_dir / 'cat.csv'
    df.to_csv(csv, index=False, na_rep='NA', float_format='%.4g')
    write_lookup_tables(out_dir, calib)

    np.savez_compressed(
        out_dir / 'truth.npz', seed=args.seed, n_households=N, kernel=str(gp['kernel']),
        n_brands_per_cat=n_brands, n_quarters=n_quarters, factors=factors, inv_ls=gp['inv_ls'],
        alpha=alpha, weights_unconstrained=w_unc, weights=weights, weight_corr=weight_corr,
        lambda_paper=gp['lambda_paper'], betas=betas.astype(np.float32), par_type=par_type, par_cat=par_cat,
        noise_fraction=gp['noise_fraction'], params_seed=gp['seed'])

    # Provenance, with the achieved aggregates next to the calibration
    per_hh = df.groupby('id').size().reindex(range(1, N + 1), fill_value=0)
    achieved = {}
    for name, cc in calib['categories'].items():
        d = df[df['category_id'] == cc['category_id']]
        nb = cc['n_brands']
        p = d[[f'price{b + 1}' for b in range(nb)]].to_numpy(float).ravel()
        pr = d[[f'promotion{b + 1}' for b in range(nb)]].to_numpy(float).ravel()
        achieved[name] = {
            'purchases_per_household_quarter': {'calibration': cc['purchases_per_household_quarter'],
                                                'synthetic': float(len(d) / (N * n_quarters))},
            'log_price_mean': {'calibration': cc['log_price_mean'], 'synthetic': float(np.log(p).mean())},
            'log_price_sd': {'calibration': cc['log_price_sd'], 'synthetic': float(np.log(p).std())},
            'promotion_frequency': {'calibration': cc['promotion_frequency'], 'synthetic': float((pr > 0).mean())},
            'price_variance_shares': {'calibration': cc['price_variance_shares'],
                                      'synthetic': price_structure(d, nb)[0]},
            'choice_shares': [float(s) for s in d['sub_id'].value_counts(normalize=True).sort_index().values],
        }
    # Three households for Figure 8: the most quarters with a soda purchase in the training quarters
    soda = df[(df['category_id'] == 3) & (df['Quarter'] <= n_quarters - calib['n_periods_holdout'])]
    fig08_ids = [int(i) - 1 for i in soda.groupby('id')['Quarter'].nunique().sort_values(ascending=False, kind='stable').index[:3]]
    prov = {
        'what': 'Provenance of the synthetic panel simulated_example/data/cat.csv (simulated_example/README.md)',
        'script': 'simulated_example/simulate_panel.py',
        'seed': args.seed,
        'n_households': N,
        'n_quarters': n_quarters,
        'n_occasions': int(len(df)),
        'occasions_per_household': {'mean': float(per_hh.mean()), 'min': int(per_hh.min()), 'max': int(per_hh.max())},
        'calibration_file': 'simulated_example/data/category_calibration.json',
        'calibration_sha256': sha256(args.calibration),
        'calibration_purchases_per_household_total': calib['purchases_per_household_total'],
        'generating_params_file': 'simulated_example/data/generating_params.npz',
        'generating_params_sha256': sha256(args.params),
        'parameter_source': {
            'chain': gp_meta.get('source_chain'), 'chain_file': gp_meta.get('source_chain_file'),
            'factor_paths': gp_meta.get('factor_paths'), 'household_parameters': gp_meta.get('household_parameters'),
            'extraction_seed': int(gp['seed']), 'script': 'simulated_example/extract_generating_params.py'},
        'noise_fraction': float(gp['noise_fraction']),
        'fixed_design_constants': {'promo_price_cut': PROMO_PRICE_CUT, 'promo_share_beta': list(PROMO_BETA)},
        'household_activity': {
            'parameters': calib['household_activity']['parameters'],
            'moments': {'calibration': calib['household_activity']['targets'],
                        'synthetic': activity_moments(occ['counts'])}},
        'achieved_vs_calibration': achieved,
        'fig08_case_study_ids': fig08_ids,
        'no_iri_row': NO_IRI_ROW,
    }
    (out_dir / 'sim_provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    print(f'wrote {csv}: {len(df)} occasions, {N} households, {os.path.getsize(csv) / 1e6:.1f} MB; '
          f'occasions per household mean {per_hh.mean():.1f} (min {per_hh.min()}, max {per_hh.max()})')
    for name, a in achieved.items():
        print(name, 'shares', np.round(a['choice_shares'], 2), 'rate', round(a['purchases_per_household_quarter']['synthetic'], 3))


if __name__ == '__main__':
    main()
