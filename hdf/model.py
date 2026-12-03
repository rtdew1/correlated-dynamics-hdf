"""Builds the NumPyro models; get_model() dispatches on model_type (mixed_logit, gpdh, mcdh_global,
mcdh_full, mcdh_me). The paper's HDF is mcdh_global; this is the heart of the package.
"""
import numpy as np
from jax import vmap
import jax.numpy as jnp
from jax.nn import softmax
import numpyro
import numpyro.distributions as dist
from functools import partial
from .util import maternk
from jax import lax

# Which category factor each of the 38 (generally n_pars) parameters loads on, in mcdh_full.
# beta is ordered as all non-base brand intercepts first, grouped by category (n_brands_per_cat[c] - 1
# each), then (price, promotion, ...) per category, parameter n_nz_icepts + n_feats*c + f. Each parameter
# loads on its own category's factor, so category c's factor drives c's intercepts and c's price and
# promotion, as the paper describes (README.md, category factors in Table 5).
def cat_param_index(n_brands_per_cat, n_feats):
    """Integer array of length n_pars: the category factor index of each parameter (see above)."""
    nb = np.asarray(n_brands_per_cat)
    n_cats = len(nb)
    return np.concatenate([np.repeat(np.arange(n_cats), nb - 1), np.repeat(np.arange(n_cats), n_feats)])

# Obtain MCMC model (as a function)
def get_model(
    model_type,
    data,
    n_brands_per_cat,
    train_mask=None,
    kernel="matern32",
    n_global_factors=None,
    n_ind_factors=None,
    n_cat_factors=None,
    include_deterministics=False,
    constrain_weights=True,
    estimate_weight_means=False,
    weight_mean=0,
    mean_zero_lf=False,

    #------ macro options (macro standardization happens upstream in data_processing) ------
    macro_names = None
):
    if (n_global_factors == None) and (model_type == "mcdh_global"):
        raise ValueError("n_global_factors must be specified for model type 'mcdh_global'")
    if (n_ind_factors == None) and (n_global_factors == None) and (n_cat_factors == None) and (model_type == "mcdh_full"):
        raise ValueError("One of n_ind_factors, n_global_factors, and n_cat_factors must be specified for model type 'mcdh_full'")
    if ((n_global_factors == None) or (macro_names == None)) and (model_type == "mcdh_me"):
        raise ValueError("n_global and macro_names must be specified for model type 'mcdh_me'")

    # Infer relevant settings from inputs
    n_obs_total, n_brands, n_feats = data["X"].shape
    n_cats = len(n_brands_per_cat)
    n_people = data["id"].max() + 1

    n_nz_icepts = n_brands - n_cats
    n_pars = n_nz_icepts + n_feats * n_cats

    # Set kernel
    if isinstance(kernel, str):
        kernel = partial(maternk, kind=kernel)

    # Limit input data to only the training subset
    if train_mask is None:
        train_mask = np.ones(n_obs_total).astype(bool)
    n_obs_train = train_mask.sum()
    cat_train = data["cat"][train_mask]
    print("Model for categories:", np.sort(np.unique(cat_train)))

    # Categories need to be in sequential order:
    if any(np.sort(np.unique(cat_train)) != np.sort(np.arange(n_cats))):
        for i, c in enumerate(np.sort(np.unique(cat_train))):
            cat_train[cat_train == c] = i

    # Training masks
    id_train = data["id"][train_mask]
    id_by_cat = [id_train[cat_train == c] for c in range(n_cats)]

    # Create period array (use constant array if model is static)
    if model_type == "mixed_logit":
        n_periods_total = 1
        period_train = np.zeros(n_obs_train).astype(int)
    else:
        n_periods_total = data["period"].max() + 1
        period_train = data["period"][train_mask]

    period_by_cat = [period_train[cat_train == c] for c in range(n_cats)]
        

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

    # Define model as inner function
    def model(X=None, y=None):
        # Training masks
        X_by_cat = [X[cat_train == c][:, cat_brand_idx[c]]
                    for c in range(n_cats)]
        y_by_cat = [y[cat_train == c] for c in range(n_cats)]

        match model_type:
            case "mixed_logit":
                mu = numpyro.sample("mu", dist.Normal(scale=5.0), sample_shape=(n_pars,))

                sd_dist = numpyro.sample("sd_dist", dist.HalfNormal(5), sample_shape=(n_pars,))
                lkj_chol0 = numpyro.sample("lkj_chol0", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                lkj_chol = jnp.matmul(jnp.diag(jnp.sqrt(sd_dist)), lkj_chol0)

                betas = numpyro.sample("betas", dist.MultivariateNormal(mu, scale_tril=lkj_chol), sample_shape=(n_people,))[:, :, None]

            case "gpdh":
                # Sample mean functions (mu)
                mu_mf = numpyro.sample("mu_mf", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                mu_inv_ls = numpyro.sample("mu_inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_pars,))
                mu_amp = numpyro.sample("mu_amp", dist.HalfNormal(5.0), sample_shape=(n_pars,))
                z_mu = numpyro.sample("z_mu", dist.Normal(), sample_shape=(n_pars, n_periods_total))
                K_mu = jnp.array([
                    kernel(np.arange(1, n_periods_total + 1), amp=mu_amp[p], inv_ls=mu_inv_ls[p], jitter=1e-6, use_jnp=True)
                    for p in range(n_pars)
                ])
                L_mu = vmap(jnp.linalg.cholesky)(K_mu)
                mu = mu_mf[:,jnp.newaxis] + jnp.matmul(L_mu, z_mu[:,:,jnp.newaxis]).squeeze()

                # Sample betas
                beta_inv_ls = numpyro.sample("beta_inv_ls", dist.Weibull(scale=-np.log(0.001), concentration=0.5), sample_shape=(n_pars,))
                beta_amp = numpyro.sample("beta_amp", dist.HalfNormal(5.0), sample_shape=(n_pars,))
                z_beta = numpyro.sample("z_beta", dist.Normal(), sample_shape=(n_pars, n_periods_total, n_people))
                K_beta = jnp.array([
                    kernel(np.arange(1, n_periods_total + 1), amp=beta_amp[p], inv_ls=beta_inv_ls[p], jitter=1e-6, use_jnp=True)
                    for p in range(n_pars)
                ])
                L_beta = vmap(jnp.linalg.cholesky)(K_beta)
                betas = (mu[:,:,jnp.newaxis] + jnp.matmul(L_beta, z_beta)).transpose((2, 0, 1))

                if include_deterministics:
                    mu = numpyro.deterministic("mu", mu)
                    betas = numpyro.deterministic("betas", betas)

            case "mcdh_global":
                # Sample LFs
                inv_ls = numpyro.sample("inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_global_factors,))
                z_lf = numpyro.sample("z_latent_factor", dist.Normal(), sample_shape=(n_global_factors, n_periods_total))
                K_lf = jnp.array([
                    kernel(
                        X=jnp.arange(1, n_periods_total + 1), 
                        amp=1, # Assume amplitudes of one; scale identified by the weights
                        inv_ls=inv_ls[l], 
                        jitter=1e-6, 
                        use_jnp=True
                    )
                    for l in range(n_global_factors)
                ])  
                L_lf = vmap(jnp.linalg.cholesky)(K_lf)

                # Mean functions for latent factors:
                if mean_zero_lf:
                    latent_factors = jnp.matmul(L_lf, z_lf[:,:,jnp.newaxis]).squeeze()
                else: 
                    mean_functions = numpyro.sample("mean_functions", dist.Normal(scale=5.0), sample_shape=(n_global_factors,))
                    latent_factors = mean_functions[:,jnp.newaxis] + jnp.matmul(L_lf, z_lf[:,:,jnp.newaxis]).squeeze()

                # Compute individual "intercepts"
                alpha_mean = numpyro.sample("alpha_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                alpha_lkj_chol = numpyro.sample("alpha_lkj_chol", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                alpha_lkj_sd = numpyro.sample("alpha_lkj_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                alpha_cov_chol = jnp.matmul(jnp.diag(alpha_lkj_sd), alpha_lkj_chol)
                alpha = numpyro.sample("alpha", dist.MultivariateNormal(loc=alpha_mean, scale_tril=alpha_cov_chol), sample_shape=(n_people,))

                # Compute individual weights
                if estimate_weight_means:
                    weights_mean = numpyro.sample("weights_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                else:
                    weights_mean = weight_mean*jnp.ones(n_pars)
                lkj_weights_sd = numpyro.sample("lkj_weights_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                lkj_weights_corr = numpyro.sample("lkj_weights_corr", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                lkj_chol = jnp.matmul(jnp.diag(jnp.sqrt(lkj_weights_sd)), lkj_weights_corr)
                weights = numpyro.sample("weights_unconstrained", dist.MultivariateNormal(loc=weights_mean, scale_tril=lkj_chol), sample_shape=(n_global_factors, n_people))
                if constrain_weights:
                    weights = jnp.log(1 + jnp.exp(weights))

                # Compute individual betas
                betas = alpha[:,:,jnp.newaxis] + weights.transpose((1, 2, 0)) @ latent_factors

                if include_deterministics:
                    latent_factors = numpyro.deterministic("latent_factors", latent_factors)
                    betas = numpyro.deterministic("betas", betas)
            
            case "mcdh_full":
                n_total_factors = n_global_factors + n_ind_factors + n_cat_factors

                ## Global latent factors ---------------------
                if n_global_factors > 0:
                    global_inv_ls = numpyro.sample("inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_global_factors,))
                    z_global_lf = numpyro.sample("z_latent_factor", dist.Normal(), sample_shape=(n_global_factors, n_periods_total))
                    K_global_lf = jnp.array([
                        kernel(
                            X=jnp.arange(1, n_periods_total + 1), 
                            amp=1, # Assume amplitudes of one; scale identified by the weights
                            inv_ls=global_inv_ls[l], 
                            jitter=1e-6, 
                            use_jnp=True
                        )
                        for l in range(n_global_factors)
                    ])  
                    L_global_lf = vmap(jnp.linalg.cholesky)(K_global_lf)
                    global_mean_functions = numpyro.sample("global_mean_functions", dist.Normal(scale=5.0), sample_shape=(n_global_factors,))
                    global_latent_factors = global_mean_functions[:,jnp.newaxis] + jnp.matmul(L_global_lf, z_global_lf[:,:,jnp.newaxis]).squeeze()

                ## Individual-level latent factors ---------------------
                if n_ind_factors > 0:
                    ind_inv_ls = numpyro.sample("ind_inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_ind_factors,))
                    z_ind_lf = numpyro.sample("z_ind_latent_factor", dist.Normal(), sample_shape=(n_ind_factors, n_periods_total, n_people))
                    K_ind_lf = jnp.array([
                        kernel(
                            X=jnp.arange(1, n_periods_total + 1), 
                            amp=1, # Assume amplitudes of one; scale identified by the weights
                            inv_ls=ind_inv_ls[l], 
                            jitter=1e-6, 
                            use_jnp=True
                        )
                        for l in range(n_ind_factors)
                    ])  
                    L_ind_lf = vmap(jnp.linalg.cholesky)(K_ind_lf)
                    ind_mean_functions = numpyro.sample("ind_mean_functions", dist.Normal(scale=5.0), sample_shape=(n_ind_factors,))
                    ind_latent_factors = jnp.array([ind_mean_functions[l] + L_ind_lf[l] @ z_ind_lf[l] for l in range(n_ind_factors)])

                ## Category-level latent factors ---------------------
                if n_cat_factors > 0:
                    cat_inv_ls = numpyro.sample("cat_inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_cat_factors,))
                    z_cat_lf = numpyro.sample("z_cat_latent_factor", dist.Normal(), sample_shape=(n_cat_factors, n_periods_total, n_cats))
                    K_cat_lf = jnp.array([
                        kernel(
                            X=jnp.arange(1, n_periods_total + 1), 
                            amp=1, # Assume amplitudes of one; scale identified by the weights
                            inv_ls=cat_inv_ls[l], 
                            jitter=1e-6, 
                            use_jnp=True
                        )
                        for l in range(n_cat_factors)
                    ])  
                    L_cat_lf = vmap(jnp.linalg.cholesky)(K_cat_lf)
                    cat_mean_functions = numpyro.sample("cat_mean_functions", dist.Normal(scale=5.0), sample_shape=(n_cat_factors,))
                    cat_latent_factors = jnp.array([cat_mean_functions[l] + L_cat_lf[l] @ z_cat_lf[l] for l in range(n_cat_factors)])

                # Compute individual "intercepts"
                alpha_mean = numpyro.sample("alpha_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                alpha_lkj_chol = numpyro.sample("alpha_lkj_chol", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                alpha_lkj_sd = numpyro.sample("alpha_lkj_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                alpha_cov_chol = jnp.matmul(jnp.diag(alpha_lkj_sd), alpha_lkj_chol)
                alpha = numpyro.sample("alpha", dist.MultivariateNormal(loc=alpha_mean, scale_tril=alpha_cov_chol), sample_shape=(n_people,))

                # Compute individual weights
                if estimate_weight_means:
                    weights_mean = numpyro.sample("weights_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                else:
                    weights_mean = weight_mean*jnp.ones(n_pars)
                lkj_weights_sd = numpyro.sample("lkj_weights_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                lkj_weights_corr = numpyro.sample("lkj_weights_corr", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                lkj_chol = jnp.matmul(jnp.diag(jnp.sqrt(lkj_weights_sd)), lkj_weights_corr)
                weights = numpyro.sample("weights_unconstrained", dist.MultivariateNormal(loc=weights_mean, scale_tril=lkj_chol), sample_shape=(n_total_factors, n_people))
                if constrain_weights:
                    weights = jnp.log(1 + jnp.exp(weights))

                # Slice the weights by group
                if n_global_factors > 0:
                    global_weights = weights[:n_global_factors]
                if n_ind_factors > 0:
                    ind_weights = weights[n_global_factors:n_global_factors+n_ind_factors]
                if n_cat_factors > 0:
                    cat_weights = weights[n_global_factors+n_ind_factors:]

                # Compute individual betas
                # Category factor of each parameter: its own category's (cat_param_index)
                cat_par_idx = jnp.asarray(cat_param_index(n_brands_per_cat, n_feats))
                
                # Expand alpha to match the target shape
                alpha_expanded = jnp.array(alpha[:, :, np.newaxis])

                # Compute global contribution
                if n_global_factors > 0:
                    global_contribution = jnp.array(global_weights.transpose((1, 2, 0)) @ global_latent_factors)
                else:
                    global_contribution = 0

                # Compute individual contribution
                if n_ind_factors > 0:
                    ind_contribution = jnp.array(ind_weights.transpose((1, 2, 0)) @ ind_latent_factors.transpose((2, 0, 1)))
                else:
                    ind_contribution = 0

                # Compute category contribution:
                if n_cat_factors > 0:
                    cat_latent_factors = jnp.array(cat_latent_factors)
                    cat_weights = jnp.array(cat_weights)
                    cat_par_idx = jnp.array(cat_par_idx)
                   
                    # Define a function to compute the category contribution for each p
                    def compute_cat_contribution(p):
                        selected_cat_factor = cat_latent_factors[:, :, cat_par_idx[p]] 
                        # Using dynamic_slice for dynamic indexing
                        cat_weight_slice = lax.dynamic_slice(cat_weights, (0, 0, p), (n_cat_factors, n_people, 1))
                        cat_weight_slice_reshaped = cat_weight_slice.T
                        return cat_weight_slice_reshaped @ selected_cat_factor
                    
                    # Use vmap to apply this function over the range of n_pars
                    cat_contributions_mapped = vmap(compute_cat_contribution)(jnp.arange(n_pars))
                    
                    # Since vmap returns an array of shape (n_pars, n_people, n_periods),
                    # we need to transpose it to (n_people, n_pars, n_periods)
                    cat_contribution = cat_contributions_mapped.sum(1).transpose((1, 0, 2))
                else:
                    cat_contribution = 0

                # Sum all contributions to compute beta
                betas = alpha_expanded + global_contribution + ind_contribution + cat_contribution

                if include_deterministics:
                    global_latent_factors = numpyro.deterministic("global_latent_factors", global_latent_factors)
                    if n_ind_factors > 0:
                        ind_latent_factors = numpyro.deterministic("ind_latent_factors", ind_latent_factors)
                    if n_cat_factors > 0:
                        cat_latent_factors = numpyro.deterministic("cat_latent_factors", cat_latent_factors)
                    betas = numpyro.deterministic("betas", betas)
                
            case "mcdh_me": 
                # Sample LFs
                macros_RT = jnp.asarray(data["macro"])
                n_macro = macros_RT.shape[0]
                inv_ls = numpyro.sample("inv_ls", dist.Weibull(0.1, 1), sample_shape=(n_global_factors,))
                z_lf = numpyro.sample("z_latent_factor", dist.Normal(), sample_shape=(n_global_factors, n_periods_total))
                K_lf = jnp.array([
                    kernel(
                        X=jnp.arange(1, n_periods_total + 1), 
                        amp=1, # Assume amplitudes of one; scale identified by the weights
                        inv_ls=inv_ls[l], 
                        jitter=1e-6, 
                        use_jnp=True
                    )
                    for l in range(n_global_factors)
                ])  
                L_lf = vmap(jnp.linalg.cholesky)(K_lf)

                # Mean functions for latent factors:
                if mean_zero_lf:
                    latent_factors = jnp.matmul(L_lf, z_lf[:,:,jnp.newaxis]).squeeze()
                else: 
                    mean_functions = numpyro.sample("mean_functions", dist.Normal(scale=5.0), sample_shape=(n_global_factors,))
                    latent_factors = mean_functions[:,jnp.newaxis] + jnp.matmul(L_lf, z_lf[:,:,jnp.newaxis]).squeeze()

                # Compute individual "intercepts"
                alpha_mean = numpyro.sample("alpha_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                alpha_lkj_chol = numpyro.sample("alpha_lkj_chol", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                alpha_lkj_sd = numpyro.sample("alpha_lkj_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                alpha_cov_chol = jnp.matmul(jnp.diag(alpha_lkj_sd), alpha_lkj_chol)
                alpha = numpyro.sample("alpha", dist.MultivariateNormal(loc=alpha_mean, scale_tril=alpha_cov_chol), sample_shape=(n_people,))

                # Compute individual weights
                if estimate_weight_means:
                    weights_mean = numpyro.sample("weights_mean", dist.Normal(scale=5.0), sample_shape=(n_pars,))
                else:
                    weights_mean = weight_mean*jnp.ones(n_pars)
                lkj_weights_sd = numpyro.sample("lkj_weights_sd", dist.HalfNormal(5), sample_shape=(n_pars,))
                lkj_weights_corr = numpyro.sample("lkj_weights_corr", dist.LKJCholesky(dimension=n_pars, concentration=2.0))
                lkj_chol = jnp.matmul(jnp.diag(jnp.sqrt(lkj_weights_sd)), lkj_weights_corr)
                
                
                weights_unconstrained = numpyro.sample("weights_unconstrained", 
                                                        dist.MultivariateNormal(loc=weights_mean, scale_tril=lkj_chol), 
                                                        sample_shape=(n_global_factors + n_macro, n_people))
                
                weights = weights_unconstrained[:n_global_factors]
                
                if constrain_weights:
                    weights = jnp.log(1 + jnp.exp(weights))

                macro_weights = weights_unconstrained[n_global_factors:]

                # Compute individual betas
                betas = alpha[:,:,jnp.newaxis] + weights.transpose((1, 2, 0)) @ latent_factors + macro_weights.transpose((1, 2, 0)) @ macros_RT

                if include_deterministics:
                    latent_factors = numpyro.deterministic("latent_factors", latent_factors)
                    betas = numpyro.deterministic("betas", betas)

            case _:
                raise ValueError("error defining model: please enter a valid model type")

        # Obtain betas for feature(s)
        beta_feats = betas[:, n_nz_icepts:, :].reshape(
            (n_people, n_cats, n_feats, n_periods_total)
        )

        # For each category
        for c in range(n_cats):
            # Compute utilities
            utils = jnp.array(
                [
                    (X_by_cat[c][:, 0] * beta_feats[id_by_cat[c], c, :, period_by_cat[c]]).sum(axis=1) if b == 0
                    else betas[id_by_cat[c], cat_nz_icept_idx[c][b - 1], period_by_cat[c]] \
                    + (X_by_cat[c][:, b] * beta_feats[id_by_cat[c], c, :, period_by_cat[c]]).sum(axis=1)
                    for b in range(n_brands_per_cat[c])
                ]
            ).T

            # Convert to probabilities
            p = softmax(utils, axis=-1)

            # Sample choices
            numpyro.sample(f"choice_{c}", dist.Categorical(p), obs=y_by_cat[c])

    return model
