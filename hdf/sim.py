"""Simulated choices: get_choices() turns coefficient paths and features into logit choices (Gumbel-max when
sim=True). simulated_example/simulate_panel.py draws the synthetic panel's choices with it.
"""
import numpy as np


# Get choices from betas (specify rng if sim=True)
def get_choices(
    betas, X, id, cat, period, n_brands_per_cat, sim=False, rng=None, return_utils=False
):
    # Infer relevant settings from inputs
    n_people, n_pars, n_periods_total = betas.shape
    n_cats = len(n_brands_per_cat)
    n_nz_icepts = n_brands_per_cat.sum() - n_cats
    n_feats = (n_pars - n_nz_icepts) // n_cats
    n_obs_total = len(X)
    n_brands = np.sum(n_brands_per_cat)

    # Add zeros for baseline brands
    cat_brand_idx = []
    i = 0
    for c in range(n_cats):
        cat_brand_idx.append([])
        for j in range(n_brands_per_cat[c]):
            cat_brand_idx[c].append(i)
            i += 1

    cat_nz_icept_idx = []
    i = 0
    for c in range(n_cats):
        cat_nz_icept_idx.append([])
        for j in range(n_brands_per_cat[c] - 1):
            cat_nz_icept_idx[c].append(i)
            i += 1

    beta_nz_icepts = betas[:, :n_nz_icepts, :]
    beta_icepts = np.zeros((n_people, n_brands, n_periods_total))
    for c in range(n_cats):
        beta_icepts[:, cat_brand_idx[c][1:], :] = beta_nz_icepts[
            :, cat_nz_icept_idx[c], :
        ]

    # Separate out the feature betas:
    beta_feats = betas[:, n_nz_icepts:, :].reshape(
        n_people, n_cats, n_feats, n_periods_total
    )

    # Use betas (intercepts and features) to compute utilities
    utils = np.zeros((n_obs_total, n_brands))
    for b in range(n_brands):
        error = rng.gumbel(size=(n_obs_total,)
                           ) if sim else np.zeros(n_obs_total)
        utils[:, b] = (
            beta_icepts[id, b, period]
            + np.sum(beta_feats[id, cat, :, period] * X[:, b], axis=1)
            + error
        )

    if return_utils:
        return utils
    else:
        # Compute utility-maximizing choices
        y = np.zeros(n_obs_total, dtype=int)
        for m in range(n_obs_total):
            y[m] = int(np.argmax(utils[m, cat_brand_idx[cat[m]]]))

        return y
