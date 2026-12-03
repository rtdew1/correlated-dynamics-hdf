"""Parameter recovery on the simulated example: the HDF, GPDH and CML fits against the known truth.

Inputs: the chains sim_hdf_f4, sim_gpdh and sim_cml (found through hdf.paths, HDF_CHAINS_DIR), the panel and
data/truth.npz in the data folder (HDF_DATA_DIR, which run_example.sh sets to simulated_example/data), the
holdout metrics scripts/metrics/compute_holdout_metrics.py wrote (metrics/holdout_metrics_<fit>.json), and the
stage timings run_example.sh logged (stage_times.tsv). Output: <outputs>/recovery_metrics.json.

The posterior summaries (mean and 2.5% / 97.5% quantiles of every coefficient beta[i, p, t], and for HDF of
the latent factors, the inverse length-scales and Lambda_omega) are computed here from the chains, with the
coefficient reconstruction of compute_holdout_metrics.py (same functions in hdf.analysis, same kernel jitters).

How recovery is judged
  Factors. A factor model fixes factors only up to order, and the HDF scale is shared between factor and
  loadings, so each true factor is matched to an estimated one: the permutation (and, for completeness,
  sign) maximising the summed absolute correlation of the posterior-mean factors with the true ones. Reported
  per factor: the correlation after matching, the RMSE after the best affine map of the estimate onto the
  truth (in units of the true factor's standard deviation), the coverage of the true path by the 95% band
  after that same affine map, and the R^2 of each true factor regressed on all estimated factors.
  Coefficients. beta[i, p, t] for every household, coefficient and quarter: correlation and RMSE of the
  posterior mean with the truth, and the share of true values inside the 95% posterior interval, overall
  and by coefficient type (brand intercept, price, promotion), for all three models (CML's coefficients are
  constant over time, so its errors include the dynamics it cannot represent). Each is also given for the
  household-category pairs with at least one training purchase, where the data speak to the coefficient.
  Loading correlation. The posterior mean of Lambda_omega against the true loading correlation: correlation
  over the off-diagonal entries and the mean cross-category correlation in the price, promotion and
  private-label blocks (the definition of scripts/exhibits/input_lambda_block_means.py).
  Holdout. Accuracy of HDF, GPDH and CML on the held-out quarters, and of the true coefficients (the accuracy
  a model that knew the truth would reach, given the Gumbel noise).

Run (the last stage of run_example.sh, with its HDF_DATA_DIR, HDF_OUTPUTS_DIR and HDF_CHAINS_DIR):
  python simulated_example/check_recovery.py [--kernel matern32] [--n_periods_holdout 4]
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hdf import paths, data_processing, analysis  # noqa: E402
from hdf.util import load_chain, open_chain  # noqa: E402

FITS = {'hdf': 'sim_hdf_f4', 'gpdh': 'sim_gpdh', 'cml': 'sim_cml'}
HDF_JITTER = 1e-6    # kernel jitters of the reconstruction, as in scripts/metrics/compute_holdout_metrics.py
GPDH_JITTER = 1e-4


def summarize(draws):
    """Posterior mean and 2.5% / 97.5% quantiles over the first axis (draws), stored as float32."""
    return dict(mean=draws.mean(0).astype(np.float32),
                q025=np.quantile(draws, 0.025, axis=0).astype(np.float32),
                q975=np.quantile(draws, 0.975, axis=0).astype(np.float32))


def posterior_summary(model, fit, kernel, n_periods):
    """Summaries of the coefficient draws, (pars, people, periods), and for HDF of the factors, the inverse
    length-scales (inv_ls_draws, factors x draws) and Lambda_omega."""
    res = load_chain(paths.chain_path(fit))
    extra = {}
    if model == 'hdf':
        lf, beta = analysis.infer_deterministics_mcdh_global(res, kernel=kernel, jitter=HDF_JITTER, constmf=True)
        beta = np.asarray(beta)                                          # (draws, pars, people, periods)
        chol = res.posterior['lkj_weights_corr'].to_numpy().transpose(2, 0, 1)
        extra = {f'factors_{k}': v for k, v in summarize(np.asarray(lf)).items()}
        extra.update({f'lambda_{k}': v for k, v in summarize(chol @ chol.transpose(0, 2, 1)).items()})
        extra['inv_ls_draws'] = res.posterior['inv_ls'].to_numpy()      # (factors, draws)
    elif model == 'gpdh':
        mu, beta = analysis.infer_deterministics_gpdh(res, kernel=kernel, jitter=GPDH_JITTER)
        beta = np.asarray(beta).transpose(0, 1, 3, 2)                   # (draws, pars, periods, people) -> (.., people, periods)
    else:
        betas = res.posterior['betas'].to_numpy()                       # (people, pars, draws): static coefficients
        beta = np.broadcast_to(betas.transpose(2, 1, 0)[:, :, :, np.newaxis], betas.shape[::-1] + (n_periods,))
    return {**{f'beta_{k}': v for k, v in summarize(beta).items()}, **extra}


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.ravel(a) - np.ravel(b)) ** 2)))


def factor_recovery(truth, s):
    f_true = truth['factors']                      # (factors, periods)
    f_hat, lo, hi = s['factors_mean'], s['factors_q025'], s['factors_q975']
    L = f_true.shape[0]
    best = None
    for perm in itertools.permutations(range(L)):
        for signs in itertools.product([1, -1], repeat=L):
            score = sum(signs[l] * corr(f_true[l], f_hat[perm[l]]) for l in range(L))
            if best is None or score > best[0]:
                best = (score, perm, signs)
    _, perm, signs = best
    out = {'permutation_true_to_estimated': list(perm), 'sign_flips': [int(x) for x in signs], 'by_factor': []}
    A = np.column_stack([f_hat.T, np.ones(f_hat.shape[1])])
    for l in range(L):
        e = f_hat[perm[l]]
        X = np.column_stack([e, np.ones_like(e)])
        (a, b), *_ = np.linalg.lstsq(X, f_true[l], rcond=None)
        aligned = a * e + b
        band = np.sort(np.vstack([a * lo[perm[l]] + b, a * hi[perm[l]] + b]), axis=0)
        coef, *_ = np.linalg.lstsq(A, f_true[l], rcond=None)
        r2 = 1 - np.sum((f_true[l] - A @ coef) ** 2) / np.sum((f_true[l] - f_true[l].mean()) ** 2)
        out['by_factor'].append({
            'true_factor': l + 1, 'matched_estimated_factor': int(perm[l]) + 1,
            'correlation': signs[l] * corr(f_true[l], e),
            'rmse_after_affine_alignment_in_true_sd': rmse(aligned, f_true[l]) / float(f_true[l].std()),
            'coverage_95_after_affine_alignment': float(np.mean((band[0] <= f_true[l]) & (f_true[l] <= band[1]))),
            'r2_on_all_estimated_factors': float(r2),
            'true_inv_ls': float(truth['inv_ls'][l]),
            'posterior_mean_inv_ls': float(s['inv_ls_draws'][perm[l]].mean()),
            'inv_ls_95': [float(x) for x in np.quantile(s['inv_ls_draws'][perm[l]], [0.025, 0.975])],
        })
    out['mean_abs_correlation'] = float(np.mean([abs(d['correlation']) for d in out['by_factor']]))
    return out


def beta_recovery(true_b, s, par_type, observed):
    """true_b and the summaries are (pars, people, periods); observed is a (pars, people) mask."""
    m, lo, hi = s['beta_mean'], s['beta_q025'], s['beta_q975']
    inside = (lo <= true_b) & (true_b <= hi)

    def block(sel):
        return {'correlation': corr(true_b[sel], m[sel]), 'rmse': rmse(true_b[sel], m[sel]),
                'coverage_95': float(inside[sel].mean()), 'mean_interval_width': float((hi - lo)[sel].mean()),
                'sd_of_truth': float(true_b[sel].std()), 'n': int(sel.sum())}

    out = {}
    for subset, mask in (('all', np.ones(observed.shape, bool)), ('observed_pairs', observed)):
        full = np.broadcast_to(mask[:, :, None], true_b.shape)
        out[subset] = {'overall': block(full)}
        for t, label in (('icept', 'brand_intercept'), ('price', 'price'), ('promo', 'promotion')):
            sel = full & (par_type == t)[:, None, None]
            out[subset][label] = block(sel)
    return out


def lambda_recovery(truth, s):
    R = truth['weight_corr']
    E = s['lambda_mean']
    off = ~np.eye(R.shape[0], dtype=bool)
    types, cats = truth['par_type'], truth['par_cat']
    nb = truth['n_brands_per_cat']
    is_private = np.zeros(len(types), bool)
    k = 0
    for c, n in enumerate(nb):
        is_private[k + n - 2] = True                # the last non-baseline intercept of category c
        k += n - 1
    blocks = {'price': types == 'price', 'promotion': types == 'promo', 'private_label': is_private}
    out = {'offdiagonal_correlation': corr(R[off], E[off]), 'offdiagonal_rmse': rmse(R[off], E[off]),
           'coverage_95_offdiagonal': float(np.mean((s['lambda_q025'][off] <= R[off]) & (R[off] <= s['lambda_q975'][off]))),
           'block_means': {}}
    for name, sel in blocks.items():
        iu = np.triu_indices(sel.sum(), 1)
        out['block_means'][name] = {'true': float(R[np.ix_(sel, sel)][iu].mean()),
                                    'estimated_posterior_mean': float(E[np.ix_(sel, sel)][iu].mean())}
    return out


def sampler_stats(fit):
    res = open_chain(paths.chain_path(fit))   # InferenceData (arviz 0.x) or DataTree (1.x); both read the same here
    ss = res.sample_stats
    out = {'chain': paths.chain_path(fit).name, 'n_chains': int(res.posterior.sizes['chain']),
           'n_draws': int(res.posterior.sizes['draw'])}
    if 'diverging' in ss:
        out['divergences'] = int(ss['diverging'].values.sum())
    if 'num_steps' in ss:
        out['mean_leapfrog_steps'] = float(ss['num_steps'].values.mean())
        out['max_leapfrog_steps'] = int(ss['num_steps'].values.max())
    if 'step_size' in ss:
        out['step_size'] = float(np.mean(ss['step_size'].values))
    return out


def stage_times():
    f = paths.OUTPUTS_DIR / 'stage_times.tsv'
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            name, start, end = line.split('\t')
            out[name] = int(end) - int(start)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--kernel', default='matern32', help='GP kernel of the HDF and GPDH fits')
    ap.add_argument('--n_periods_holdout', type=int, default=4, help='held-out final quarters, as in the fits')
    args = ap.parse_args()
    t0 = time.time()
    truth_path = paths.DATA_DIR / 'truth.npz'
    if not truth_path.exists():
        sys.exit(f'{truth_path} not found: set HDF_DATA_DIR to the folder simulate_panel.py wrote')
    truth = dict(np.load(truth_path))
    data, nbpc = data_processing.process(str(paths.CAT_CSV))
    true_b = truth['betas'].astype(np.float64).transpose(1, 0, 2)          # (pars, people, periods)
    par_type = truth['par_type']
    n_people = true_b.shape[1]
    n_periods = true_b.shape[2]
    n_train = n_periods - args.n_periods_holdout

    # household-category pairs with a training purchase, expanded to (pars, people)
    tr = data['period'] < n_train
    bought = np.zeros((len(nbpc), n_people), bool)
    bought[data['cat'][tr], data['id'][tr]] = True
    observed = bought[truth['par_cat']]

    summaries = {}
    for m, f in FITS.items():
        summaries[m] = posterior_summary(m, f, args.kernel, n_periods)
        print(f'{m}: posterior summaries from {paths.chain_path(f).name}', flush=True)
    metrics = {m: json.loads(paths.metrics_path(f'holdout_metrics_{f}.json').read_text()) for m, f in FITS.items()}

    # Accuracy with the true coefficients, the ceiling the Gumbel noise leaves
    test = data['period'] >= n_train
    y_true_pred = analysis.pred(X=data['X'][test], beta_draws=true_b.transpose(0, 2, 1)[None],
                                n_brands_per_cat=nbpc, pd_idx=data['period'][test], id_idx=data['id'][test],
                                cat_idx=data['cat'][test])
    oracle = float(np.mean(y_true_pred == data['y'][test]))

    out = {
        'what': 'Recovery of the known parameters by the simulated-example fits (simulated_example/README.md)',
        'design': {'n_households': int(truth['n_households']), 'n_quarters': int(truth['n_quarters']),
                   'n_categories': len(nbpc), 'n_brands_per_cat': [int(x) for x in nbpc],
                   'n_coefficients': int(true_b.shape[0]), 'n_factors': int(truth['factors'].shape[0]),
                   'kernel': str(truth['kernel']), 'n_purchases': int(len(data['y'])),
                   'n_holdout_purchases': int(test.sum()), 'holdout_quarters': args.n_periods_holdout,
                   'generating_seed': int(truth['seed'])},
        'holdout_accuracy': {m: metrics[m]['overall']['acc'] for m in FITS},
        'holdout_accuracy_true_coefficients': oracle,
        'holdout_metrics': {m: {'overall': metrics[m]['overall'], 'by_cat': metrics[m]['by_cat']} for m in FITS},
        'factor_recovery': factor_recovery(truth, summaries['hdf']),
        'beta_recovery': {m: beta_recovery(true_b, summaries[m], par_type, observed) for m in FITS},
        'loading_correlation_recovery': lambda_recovery(truth, summaries['hdf']),
        'sampler': {m: sampler_stats(f) for m, f in FITS.items()},
    }
    # Loading correlation of the paper's posterior (the population the households were resampled from), for
    # reference next to the realised correlation of the 200 generating households
    if 'lambda_paper' in truth:
        off = ~np.eye(truth['lambda_paper'].shape[0], dtype=bool)
        out['loading_correlation_recovery']['offdiagonal_correlation_with_paper_posterior_mean'] = corr(
            truth['lambda_paper'][off], summaries['hdf']['lambda_mean'][off])
    f = paths.OUTPUTS_DIR / 'run_settings.json'            # the chain settings run_example.sh used
    if f.exists():
        out['run_settings'] = json.loads(f.read_text())
    rt = stage_times()
    rt['check_recovery'] = round(time.time() - t0, 1)
    out['runtime_s'] = rt
    dest = paths.OUTPUTS_DIR / 'recovery_metrics.json'
    dest.write_text(json.dumps(out, indent=2))
    fr = out['factor_recovery']['by_factor']
    print('holdout accuracy:', {k: round(v, 4) for k, v in out['holdout_accuracy'].items()}, 'true coefficients:', round(oracle, 4))
    print('factor correlations after alignment:', [round(d['correlation'], 3) for d in fr])
    for m in FITS:
        b = out['beta_recovery'][m]['all']['overall']
        print(f'{m}: beta corr {b["correlation"]:.3f}, rmse {b["rmse"]:.3f}, 95% coverage {b["coverage_95"]:.3f}')
    print(f'wrote {dest}')


if __name__ == '__main__':
    main()
