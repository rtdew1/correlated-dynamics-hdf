"""Post-processing of fitted chains: reconstructs latent factors and sensitivities (infer_deterministics_*),
vectorized prediction (pred, pred_cat), elasticities, counterfactuals and fit metrics.
"""
import numpy as np
from .util import maternk
from .model import cat_param_index
from functools import partial
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd

def infer_deterministics_mcdh_full(
        az_res,
        n_global_factors, 
        n_ind_factors, 
        n_cat_factors, 
        n_pars_per_cat, 
        jitter=1e-6,
        kernel='matern32',
        constrain_weights=True,
        n_feats=2
    ):
    """n_pars_per_cat = n_brands_per_cat - 1 + n_feats. Category factors load by parameter
    (hdf.model.cat_param_index)."""
    kernel = partial(maternk, kind=kernel)
    n_cats = len(n_pars_per_cat)

    alpha = az_res.posterior['alpha'].values.transpose((2,0,1))

    # Get and slice weights:
    weights = az_res.posterior['weights_unconstrained'].values.transpose((3,0,1,2))
    if constrain_weights:
        weights = np.log(1 + np.exp(weights))

    # Global factors:
    global_weights = weights[:,:n_global_factors]

    # model.py names the global-factor sites z_latent_factor and inv_ls (no "global_" prefix), as in mcdh_global
    z_global_lf = az_res.posterior['z_latent_factor'].values.transpose((2,0,1))
    global_mf = az_res.posterior['global_mean_functions'].values.transpose((1,0))

    n_iters, n_people, n_pars = alpha.shape
    n_periods = z_global_lf.shape[2]

    K_global_lf = np.array([
        [
            kernel(
                np.arange(1, n_periods + 1), 
                amp=1, 
                inv_ls=az_res.posterior['inv_ls'].to_numpy()[p,i],
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_global_factors)
        ]
        for i in range(n_iters)
    ])
    # Compute cholesky decomposition of covariance samples
    L_global_lf = np.array([np.linalg.cholesky(K_global_lf[i]) for i in range(n_iters)])
    global_lf = np.array([
        [global_mf[i,l] + L_global_lf[i,l] @ z_global_lf[i,l] for l in range(n_global_factors)]
        for i in range(n_iters)
    ])
    # Compute global contribution
    global_contribution = np.array([global_weights[i].transpose((1, 2, 0)) @ global_lf[i] for i in range(n_iters)])

    # Individual factors:
    if n_ind_factors > 0:
        ind_weights = weights[:,n_global_factors:n_global_factors+n_ind_factors]
        ind_mf = az_res.posterior['ind_mean_functions'].values.transpose((1,0))
        z_ind_lf = az_res.posterior['z_ind_latent_factor'].values.transpose((3,0,1,2))
        K_ind_lf = np.array([
            [
                kernel(
                    np.arange(1, n_periods + 1), 
                    amp=1, 
                    inv_ls=az_res.posterior['ind_inv_ls'].to_numpy()[p,i],
                    jitter=jitter, 
                    use_jnp=False
                )
                for p in range(n_ind_factors)
            ]
            for i in range(n_iters)
        ])
        # Compute cholesky decomposition of covariance samples
        L_ind_lf = np.array([np.linalg.cholesky(K_ind_lf[i]) for i in range(n_iters)])
        ind_lf = np.array([
            [ind_mf[i,l] + L_ind_lf[i,l] @ z_ind_lf[i,l] for l in range(n_ind_factors)]
            for i in range(n_iters)
        ])
        # Compute individual contribution
        ind_contribution = np.array([ind_weights[i].transpose((1, 2, 0)) @ ind_lf[i].transpose((2, 0, 1)) for i in range(n_iters)])
    else:
        ind_lf = None
        ind_contribution = 0

    # Category factors:
    if n_cat_factors > 0:
        cat_weights = weights[:,n_global_factors+n_ind_factors:]
        cat_mf = az_res.posterior['cat_mean_functions'].values.transpose((1,0))
        z_cat_lf = az_res.posterior['z_cat_latent_factor'].values.transpose((3,0,1,2))
        K_cat_lf = np.array([
            [
                kernel(
                    np.arange(1, n_periods + 1), 
                    amp=1, 
                    inv_ls=az_res.posterior['cat_inv_ls'].to_numpy()[p,i],
                    jitter=jitter, 
                    use_jnp=False
                )
                for p in range(n_cat_factors)
            ]
            for i in range(n_iters)
        ])
        # Compute cholesky decomposition of covariance samples
        L_cat_lf = np.array([np.linalg.cholesky(K_cat_lf[i]) for i in range(n_iters)])
        cat_lf = np.array([
            [cat_mf[i,l] + L_cat_lf[i,l] @ z_cat_lf[i,l] for l in range(n_cat_factors)]
            for i in range(n_iters)
        ])
        # Compute categorical contribution
        cat_par_idx = cat_param_index(np.asarray(n_pars_per_cat) - n_feats + 1, n_feats)
        cat_contribution = np.zeros((n_iters, n_people, n_pars, n_periods))
        for i in range(n_iters):
            for p in range(n_pars):
                selected_cat_factors = cat_lf[i, :, :, cat_par_idx[p]]
                cat_contribution[i, :, p, :] = cat_weights[i, :, :, p].T @ selected_cat_factors
    else:
        cat_lf = None
        cat_contribution = 0

    # Sum all contributions to compute beta
    beta = alpha[:, :, :, np.newaxis] + global_contribution + ind_contribution + cat_contribution

    return beta, global_lf, ind_lf, cat_lf


# Infer mcdh_global deterministics
def infer_deterministics_mcdh_global_zeromf(
        az_res, 
        kernel='matern32', 
        jitter=1e-6,
        constrain_weights=True
    ):
    """
    Inputs:
    - az_res = MCMC results from .nc file, in arviz xarray format, with stacked chain/draw dimensions
    - kernel = string, one of matern12, matern32, or rw
    """
    kernel = partial(maternk, kind=kernel)
    alpha = az_res.posterior['alpha'].values.transpose((2,0,1))
    weights = az_res.posterior['weights_unconstrained'].values.transpose((3,2,1,0))
    if constrain_weights:
        weights = np.log(1 + np.exp(weights))
    z_lf = az_res.posterior['z_latent_factor'].values.transpose((2,0,1))
    n_iters, n_people, n_pars = alpha.shape
    _, n_lf, n_periods = z_lf.shape

    if 'mean_functions' in list(az_res.posterior.keys()):
        mf = az_res.posterior['mean_functions'].values.transpose((1,0))
    else:
        mf = np.zeros((n_iters, n_lf))

    # Infer covariance samples for lf
    K_lf = np.array([
        [
            kernel(
                np.arange(1, n_periods + 1), 
                amp=1, 
                inv_ls=az_res.posterior['inv_ls'].to_numpy()[p,i], 
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_lf)
        ]
        for i in range(n_iters)
    ])
    # Compute cholesky decomposition of covariance samples
    L_lf = np.array([np.linalg.cholesky(K_lf[i]) for i in range(n_iters)])
    lf = np.array([
        [mf[i,l] + L_lf[i,l] @ z_lf[i,l] for l in range(n_lf)]
        for i in range(n_iters)
    ])
    beta_draws = np.array([
        [
            alpha[i,:,p,np.newaxis] + np.matmul(weights[i,p], lf[i]) 
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    return lf, beta_draws


def infer_deterministics_mcdh_global_constmf(
        az_res, 
        kernel='matern32', 
        jitter=1e-6,
        constrain_weights=True
    ):
    kernel = partial(maternk, kind=kernel)
    alpha = az_res.posterior['alpha'].values.transpose((2,0,1))
    mf = az_res.posterior['mean_functions'].values.transpose((1,0))
    weights = az_res.posterior['weights_unconstrained'].values.transpose((3,2,1,0))
    if constrain_weights:
        weights = np.log(1 + np.exp(weights))
    z_lf = az_res.posterior['z_latent_factor'].values.transpose((2,0,1))
    n_iters, n_people, n_pars = alpha.shape
    _, n_lf, n_periods = z_lf.shape

    # Infer covariance samples for lf
    K_lf = np.array([
        [
            kernel(
                np.arange(1, n_periods + 1), 
                amp=1, 
                inv_ls=az_res.posterior['inv_ls'].to_numpy()[p,i], 
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_lf)
        ]
        for i in range(n_iters)
    ])
    # Compute cholesky decomposition of covariance samples
    L_lf = np.array([np.linalg.cholesky(K_lf[i]) for i in range(n_iters)])
    lf = np.array([
        [mf[i,l] + L_lf[i,l] @ z_lf[i,l] for l in range(n_lf)]
        for i in range(n_iters)
    ])
    beta_draws = np.array([
        [
            alpha[i,:,p,np.newaxis] + np.matmul(weights[i,p], lf[i]) 
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    return lf, beta_draws


def infer_deterministics_mcdh_global(az_res, kernel='matern32', jitter=1e-6, constmf=True, constrain_weights=True):
    if constmf:
        return infer_deterministics_mcdh_global_constmf(az_res, kernel=kernel, jitter=jitter, constrain_weights=constrain_weights)
    else:
        return infer_deterministics_mcdh_global_zeromf(az_res, kernel=kernel, jitter=jitter, constrain_weights=constrain_weights)

# ---------------------------------------------- Observed (macroeconomic) factors: mcdh_me ----------------------------------------------
# Infer mcdh_me deterministics
def infer_deterministics_mcdh_me_zeromf(
        az_res, 
        macros_RT,
        kernel='matern32', 
        jitter=1e-6,
        constrain_weights=True
    ):
    """
    Inputs:
    - az_res = MCMC results from .nc file, in arviz xarray format, with stacked chain/draw dimensions
    - kernel = string, one of matern12, matern32, or rw
    """
    kernel = partial(maternk, kind=kernel)

    alpha = az_res.posterior['alpha'].values.transpose((2,0,1))
    w_all = az_res.posterior['weights_unconstrained'].values.transpose((3, 2, 1, 0))
    z_lf = az_res.posterior['z_latent_factor'].values.transpose((2,0,1))
    
    n_iters, n_people, n_pars = alpha.shape
    _, n_lf, n_periods = z_lf.shape

    if 'mean_functions' in list(az_res.posterior.keys()):
        mf = az_res.posterior['mean_functions'].values.transpose((1,0))
    else:
        mf = np.zeros((n_iters, n_lf))

    # Infer covariance samples for lf
    K_lf = np.array([
        [
            kernel(
                np.arange(1, n_periods + 1), 
                amp=1, 
                inv_ls=az_res.posterior['inv_ls'].to_numpy()[p,i], 
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_lf)
        ]
        for i in range(n_iters)
    ])
    # Compute cholesky decomposition of covariance samples
    L_lf = np.array([np.linalg.cholesky(K_lf[i]) for i in range(n_iters)])
    lf = np.array([
        [mf[i,l] + L_lf[i,l] @ z_lf[i,l] for l in range(n_lf)]
        for i in range(n_iters)
    ])

    #split weights
    w_lf = w_all[..., : n_lf]
    w_macro = w_all[..., n_lf : ]

    #apply constraint
    if constrain_weights:
        w_lf = np.log(1 + np.exp(w_lf))

    beta_draws = np.array([
        [
            alpha[i,:,p,np.newaxis] + np.matmul(w_lf[i,p], lf[i]) + np.matmul(w_macro[i,p], macros_RT)
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    return lf, beta_draws


def infer_deterministics_mcdh_me_constmf(
        az_res, 
        macros_RT,
        kernel='matern32', 
        jitter=1e-6,
        constrain_weights=True
    ):
    kernel = partial(maternk, kind=kernel)

    alpha = az_res.posterior['alpha'].values.transpose((2,0,1))
    mf = az_res.posterior['mean_functions'].values.transpose((1,0))
    w_all = az_res.posterior['weights_unconstrained'].values.transpose((3, 2, 1, 0))
    z_lf = az_res.posterior['z_latent_factor'].values.transpose((2,0,1))
    
    n_iters, n_people, n_pars = alpha.shape
    _, n_lf, n_periods = z_lf.shape

    # Infer covariance samples for lf
    K_lf = np.array([
        [
            kernel(
                np.arange(1, n_periods + 1), 
                amp=1, 
                inv_ls=az_res.posterior['inv_ls'].to_numpy()[p,i], 
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_lf)
        ]
        for i in range(n_iters)
    ])
    # Compute cholesky decomposition of covariance samples
    L_lf = np.array([np.linalg.cholesky(K_lf[i]) for i in range(n_iters)])
    lf = np.array([
        [mf[i,l] + L_lf[i,l] @ z_lf[i,l] for l in range(n_lf)]
        for i in range(n_iters)
    ])

    #split weights and constrain only lf weights
    w_lf = w_all[..., : n_lf]
    w_macro = w_all[..., n_lf : ]
    if constrain_weights:
        w_lf = np.log(1 + np.exp(w_lf))

    beta_draws = np.array([
        [
            alpha[i,:,p,np.newaxis] + np.matmul(w_lf[i,p], lf[i]) + np.matmul(w_macro[i,p], macros_RT)
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    return lf, beta_draws


def infer_deterministics_mcdh_me(
        az_res, 
        macros_RT,
        kernel='matern32', 
        jitter=1e-6, 
        constmf=True, 
        constrain_weights=True):
    if constmf:
        return infer_deterministics_mcdh_me_constmf(az_res, macros_RT, kernel=kernel, jitter=jitter, constrain_weights=constrain_weights)
    else:
        return infer_deterministics_mcdh_me_zeromf(az_res, macros_RT, kernel=kernel, jitter=jitter, constrain_weights=constrain_weights)

# ---------------------------------------------- end of mcdh_me ----------------------------------------------

# Infer gpdh deterministics
def infer_deterministics_gpdh(az_res, kernel, jitter=1e-6):
    """
    Inputs:
    - az_res = MCMC results from .nc file, in arviz xarray format, with stacked chain/draw dimensions
    """

    z_mu_draws = az_res.posterior['z_mu'].to_numpy().transpose(2, 0, 1)
    z_beta_draws = az_res.posterior['z_beta'].to_numpy().transpose(3, 0, 1, 2)
    n_iters, n_pars, n_periods_total, n_people = z_beta_draws.shape
    kernel = partial(maternk, kind=kernel)

    # Infer covariance samples for mu
    K_mu = np.array([
        [
            kernel(
                np.arange(1, n_periods_total + 1), 
                amp=az_res.posterior['mu_amp'].to_numpy()[p,i], 
                inv_ls=az_res.posterior['mu_inv_ls'].to_numpy()[p,i], 
                jitter=jitter, 
                use_jnp=False
            )
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    # Compute cholesky decomposition of covariance samples for mu

    L_mu = np.array([np.linalg.cholesky(K_mu[i]) for i in range(n_iters)])
    
    # Reconstruct mu from its mean, cholesky, and z:
    mu_draws = np.array([
        [
            az_res.posterior['mu_mf'].to_numpy()[p,i] + np.matmul(L_mu[i,p], z_mu_draws[i,p]) 
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    # Likewise, reconstruct beta covariance:
    K_beta = np.array([
        [
            kernel(
                np.arange(1, n_periods_total + 1), 
                amp=az_res.posterior['beta_amp'].to_numpy()[p,i], 
                inv_ls=az_res.posterior['beta_inv_ls'].to_numpy()[p,i], 
                jitter=jitter,  
                use_jnp=False
            )
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])
    L_beta = np.array([np.linalg.cholesky(K_beta[i]) for i in range(n_iters)])

    beta_draws = np.array([
        [
            mu_draws[i,p,np.newaxis].T + np.matmul(L_beta[i,p], z_beta_draws[i,p]) 
            for p in range(n_pars)
        ]
        for i in range(n_iters)
    ])

    return mu_draws, beta_draws


# Vectorized prediction
## Choice probabilities within a single category
def pred_cat(X, beta_draws, pd_idx, id_idx, out='pred'):
    """
    Inputs:
    ALL CATEGORY SPECIFIC!
    - X = (n_obs, n_brands, n_feats) array of features
    - beta_draws = (n_iters, n_pars, n_periods, n_people) array of samples of beta, where the first parameters are 
      intercepts, and the remaining parameters are coefficients of the features
    - pd_idx = (n_obs,) array of indices of periods
    - id_idx = (n_obs,) array of indices of people
    """

    n_obs, n_brands, n_feats = X.shape
    n_iters, n_pars, n_periods, n_people = beta_draws.shape
    if pd_idx.max() >= n_periods:
        raise ValueError('`pd_idx` contains invalid period indices, or beta_draws is the wrong shape.')
    if id_idx.max() >= n_people:
        raise ValueError('`id_idx` contains invalid person indices, or beta_draws is the wrong shape.')
    if n_pars != (n_brands - 1 + n_feats):
        raise ValueError('n_pars should equal n_brands - 1 + n_feats; `beta_draws` may be the wrong shape.')

    beta_icepts = beta_draws[:,:n_brands-1]
    beta_feats = beta_draws[:,n_brands-1:]

    util = np.zeros((n_iters, n_obs, n_brands))
    util[:,:,0] = (beta_feats[:, :, pd_idx, id_idx].transpose(0,2,1) * X[:, 0]).sum(2)
    for b in range(1, n_brands):
        util[:,:,b] = beta_icepts[:,b-1, pd_idx, id_idx] + (beta_feats[:, :, pd_idx, id_idx].transpose(0,2,1) * X[:,b]).sum(2)

    e_x = np.exp(util - np.max(util, axis=2)[:,:,np.newaxis])
    prob_draws = e_x / e_x.sum(axis=2)[:,:,np.newaxis]
    avg_probs = prob_draws.mean(axis=0)
    pred = np.argmax(avg_probs, axis=1)

    # Return the requested output
    if out == 'pred':
        return pred
    elif out == 'prob_draws':
        return prob_draws
    else:
        raise ValueError('Invalid `out` argument: must be either pred or prob_draws')

def pred(X, beta_draws, n_brands_per_cat, pd_idx, id_idx, cat_idx, out='pred'):
    """
    Inputs:
    - X = (n_obs, n_brands, n_feats) array of features
    - beta_draws = (n_iters, n_pars, n_periods, n_people) array of samples of beta, where the first parameters are 
      intercepts, and the remaining parameters are coefficients of the features
    - pd_idx = (n_obs,) array of indices of periods
    - id_idx = (n_obs,) array of indices of people
    - cat_idx = (n_obs,) array of indices of categories
    """

    # Infer number of categories
    cat_dict = {c: i for i, c in enumerate(np.sort(np.unique(cat_idx)))}
    n_cats = len(cat_dict)

    # Handle case where `n_brands_per_cat` is a constant int
    if isinstance(n_brands_per_cat, int):
        n_brands_per_cat = np.full(n_cats, n_brands_per_cat)

    # Handle case where model is static (i.e., `period=None`)
    if pd_idx is None:
        pd_idx = np.zeros(len(cat_idx)).astype(int)

    # Infer other dimensions
    n_obs, n_brands_total, n_feats = X.shape
    if np.sum(n_brands_per_cat) != n_brands_total:
        raise ValueError('Number of total brands implied by `n_brands_per_cat` does not match `X`.')
    
    n_iters, n_pars_total, n_periods, n_people = beta_draws.shape
    if pd_idx.max() >= n_periods:
        raise ValueError('`pd_idx` contains invalid period indices, or beta_draws is the wrong shape.')
    if id_idx.max() >= n_people:
        raise ValueError('`id_idx` contains invalid person indices, or beta_draws is the wrong shape.')
    if n_pars_total != (n_brands_total - n_cats + n_cats * n_feats):
        raise ValueError('n_pars should equal n_brands_total - n_cats + n_feats; `beta_draws` may be the wrong shape.')
    
    # Subset beta_draws
    n_nz_icepts = n_brands_total - n_cats  
    beta_feats = beta_draws[:,n_nz_icepts:].reshape(n_iters, n_cats, n_feats, n_periods, n_people)
    
    # Create a list of the indices of beta_draws corresponding the nonzero intercepts for each category
    # (i.e., cat_nz_icept_idx[c] says which index of beta_draws corresponds to category c's nonzero intercepts)
    cat_nz_icept_idx = []
    i = 0
    for c in range(n_cats):
        cat_nz_icept_idx.append([])
        for j in range(n_brands_per_cat[c] - 1):
            cat_nz_icept_idx[c].append(i)
            i += 1

    # Likewise, create an index to denote which of the total brands belongs to which category
    # so we can select the right columns from X
    cat_brand_idx = []
    i = 0
    for c in range(n_cats):
        cat_brand_idx.append([])
        for j in range(n_brands_per_cat[c]):
            cat_brand_idx[c].append(i)
            i += 1

    # Use the category-specific prediction function get all predictions
    prob_draws = np.zeros((n_iters, n_obs, n_brands_per_cat.max()))
    for c in range(n_cats):
        X_c = X[:, cat_brand_idx[c], :]
        beta_draws_c = np.concatenate([beta_draws[:, cat_nz_icept_idx[c], :, :], beta_feats[:,c]], axis=1)
        prob_draws[:, cat_idx == c, :n_brands_per_cat[c]] = \
            pred_cat(X_c[cat_idx == c], beta_draws_c, pd_idx[cat_idx == c], id_idx[cat_idx == c], out='prob_draws')
    avg_probs = prob_draws.mean(axis=0)
    pred = np.argmax(avg_probs, axis=1)

    # Return the requested output
    if out == 'pred':
        return pred
    elif out == 'prob_draws':
        return prob_draws
    else:
        raise ValueError('Invalid `out` argument: must be either pred or prob_draws.')        



# Compute prediction metrics (accuracy, precision, recall)
def get_metrics(y, y_pred, verbose=True):
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average="macro")
    rec = recall_score(y, y_pred, average="macro")
    if verbose:
        print(f'Accuracy:  {acc}')
        print(f'Precision: {prec}')
        print(f'Recall:    {rec}')
    return acc, prec, rec

    

def extract_cat_data(
        which_cat, 
        n_cats, 
        n_brands_per_cat, 
        data, 
        beta_draws, 
    ):
    n_nz_icepts = n_brands_per_cat.sum() - n_cats
    cat_X = data['X'][data['cat'] == which_cat]
    pd_idx = data['period'][data['cat'] == which_cat]
    id_idx = data['id'][data['cat'] == which_cat]
    n_feats = cat_X.shape[2]

    # Create a list of the indices of beta_draws corresponding the nonzero intercepts for each category
    # (i.e., cat_nz_icept_idx[c] says which index of beta_draws corresponds to category c's nonzero intercepts)
    cat_nz_icept_idx = []
    i = 0
    for c in range(n_cats):
        cat_nz_icept_idx.append([])
        for j in range(n_brands_per_cat[c] - 1):
            cat_nz_icept_idx[c].append(i)
            i += 1

    # Likewise, create an index to denote which of the total brands belongs to which category
    # so we can select the right columns from X
    cat_brand_idx = []
    i = 0
    for c in range(n_cats):
        cat_brand_idx.append([])
        for j in range(n_brands_per_cat[c]):
            cat_brand_idx[c].append(i)
            i += 1

    # Subset cat_X to only include the brands in the specified category
    cat_X = cat_X[:, cat_brand_idx[which_cat]]

    # Extract the relevant beta draws:
    cat_idx = cat_nz_icept_idx[which_cat]
    cat_idx.extend(range(n_nz_icepts + (which_cat * n_feats), n_nz_icepts + ((which_cat + 1) * n_feats)))
    beta_draws_cat = beta_draws[:, cat_idx]

    return cat_X, pd_idx, id_idx, beta_draws_cat

def compute_category_elasticity(
        cat, 
        price_idx, 
        n_cats, 
        n_brands_per_cat, 
        data, 
        beta_draws, 
        return_draws=False
    ):

    # Format the data for the specified category
    cat_X, pd_idx, id_idx, beta_draws_cat = extract_cat_data(cat, n_cats, n_brands_per_cat, data, beta_draws)

    # Compute elasticity:
    cat_prices = cat_X[:, :, price_idx]
    n_brands_cat = n_brands_per_cat[cat]
    prob_draws = pred_cat(cat_X, beta_draws_cat.transpose(0,1,3,2), pd_idx, id_idx, out='prob_draws')
    price_coef_draws = beta_draws_cat[:,n_brands_cat - 1 + price_idx]
    price_coef_draws = price_coef_draws[:,id_idx,pd_idx][:,:,np.newaxis]
    elas_draws = price_coef_draws * cat_prices * (1 - prob_draws)

    if return_draws:
        return elas_draws
    else:
        elas_post_mean = elas_draws.mean(0)
        avg_elas_post_mean = pd.DataFrame(elas_post_mean).groupby(pd_idx).mean()
        return avg_elas_post_mean
    
def counterfactual_choice_probs(
        cat, 
        brand,
        price_change, # formatted as ratio (e.g., 0.9 for 10% decrease)
        price_idx, 
        n_cats, 
        n_brands_per_cat, 
        data, 
        beta_draws,
        promo_idx=None, 
        return_draws=False    
    ):

    # Format the data for the specified category
    cat_X, pd_idx, id_idx, beta_draws_cat = extract_cat_data(cat, n_cats, n_brands_per_cat, data, beta_draws)
    cat_X[:, brand, price_idx] = cat_X[:, brand, price_idx] * price_change
    if promo_idx is not None:
        cat_X[:, brand, promo_idx] = 1

    # Compute choice predictions:
    prob_draws = pred_cat(cat_X, beta_draws_cat.transpose(0,1,3,2), pd_idx, id_idx, out='prob_draws')

    if return_draws:
        return prob_draws
    else:
        return prob_draws.mean(0)