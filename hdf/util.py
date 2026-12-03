"""Gaussian-process kernels and chain I/O shared by the package and its scripts.

maternk() builds the Matern-1/2, Matern-3/2 and random-walk covariance matrices of the paper's fits (used by
model.py and analysis.py). open_chain() and load_chain() read the NetCDF chains scripts/fit.py writes, under
arviz 0.17 (environment/requirements.txt, where az.from_netcdf returns an InferenceData) and also under arviz
1.x (where it returns an xarray DataTree, which has no .stack(..., inplace=)), so a chain can be inspected
outside the tested environment."""
from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

# Matern kernels
def maternk(X, amp, inv_ls, jitter, kind="matern32", use_jnp=False):
    if use_jnp:
        X = jnp.array(X)
    arr = X.reshape(-1, 1)
    temp = jnp.abs(arr.T - arr)
    match kind:
        case "matern12":
            mat = jnp.exp(-inv_ls * temp)
        case "matern32":
            mat = jnp.exp(-inv_ls * temp) * (1 + inv_ls * temp)
        case "rw":
            # Random walk / Brownian motion: f(t) = f(t-1) + eps, unit-variance increments,
            # i.e. k(t,t') = min(t,t'). inv_ls is unused (no hyperparameter; scale comes
            # from the factor weights, as with the other kernels' unit amplitude).
            mat = jnp.minimum(arr, arr.T)
        case _:
            raise ValueError(
                f"{kind} is not a valid kernel. Please choose one of ['matern12', 'matern32', 'rw']."
            )
    ret = amp**2 * mat + jitter * jnp.identity(len(X))
    return ret if use_jnp else np.array(ret)


# Chain I/O

def _is_inference_data(res):
    # arviz 0.x returns an InferenceData; arviz 1.x returns an xarray.DataTree.
    return type(res).__name__ == 'InferenceData'


def open_chain(path):
    """az.from_netcdf(path): an InferenceData under arviz 0.x, an xarray DataTree under arviz 1.x.

    Both expose the groups as attributes (res.posterior, res.sample_stats) whose variables index the same
    way, which is all the unstacked readers (check_recovery.sampler_stats) use.
    """
    import arviz as az
    return az.from_netcdf(str(path))


def load_chain(path, sample_dim='sample'):
    """Read a chain and stack (chain, draw) into one sample dimension, last on every variable.

    Returns what the analysis code takes as `az_res`: an object whose .posterior (and every other group
    with chain and draw dimensions, e.g. .sample_stats) is an xarray Dataset with the draws stacked into
    `sample_dim`. Under arviz 0.x this is exactly
    az.from_netcdf(path).stack(sample=('chain', 'draw'), inplace=False), the call the paper's numbers were
    computed with. Under arviz 1.x the same stack is applied group by group to the DataTree's
    datasets, which gives the same arrays in the same order (Dataset.stack is what InferenceData.stack
    calls on each group).
    """
    res = open_chain(path)
    stack = {sample_dim: ('chain', 'draw')}
    if _is_inference_data(res):
        return res.stack(**stack, inplace=False)
    groups = {}
    for name, node in res.children.items():
        ds = node.to_dataset()
        groups[name] = ds.stack(**stack) if {'chain', 'draw'} <= set(ds.dims) else ds
    return SimpleNamespace(**groups)

