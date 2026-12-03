"""MCMC (NUTS) runner: run_mcmc() samples and saves the posterior as an ArviZ NetCDF file, with optional
memory tracking. Called by scripts/fit.py.
"""
import jax.numpy as jnp
from jax import random
import numpyro
from numpyro.infer import MCMC, NUTS
import arviz as az
import psutil


# Print memory usage, useful for debugging memory issues in the larger models:

def print_memory():
    print("## GPU Memory ##")
    import nvidia_smi
    nvidia_smi.nvmlInit()
    deviceCount = nvidia_smi.nvmlDeviceGetCount()

    for i in range(deviceCount):
        handle = nvidia_smi.nvmlDeviceGetHandleByIndex(i)
        util = nvidia_smi.nvmlDeviceGetUtilizationRates(handle)
        mem = nvidia_smi.nvmlDeviceGetMemoryInfo(handle)
        print(f"|Device {i}| Mem Used: {(mem.total - mem.free)/1024**2:5.2f}MB / {mem.total/1024**2:5.2f}MB | gpu-util: {util.gpu:3.1%} | gpu-mem: {util.memory:3.1%} |")
    print("## CPU Memory ##")
    memory = psutil.virtual_memory()
    print(f"Total memory: {memory.total / (1024**3):.2f} GB")
    print(f"Available memory: {memory.available / (1024**3):.2f} GB")
    print(f"Used memory: {memory.used / (1024**3):.2f} GB")
    print(f"Memory usage: {memory.percent}%")



# Run MCMC with the specified model and settings:

def run_mcmc(model, X, y, seed, name, num_warmup, num_samples, target_accept_prob=0.8, max_tree_depth=10, track_memory=False):
    rng_key = random.PRNGKey(seed)
    rng_key, rng_key_ = random.split(rng_key)

    numpyro.enable_x64()

    print("creating kernel")
    kernel = NUTS(
        model,
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
        init_strategy=numpyro.infer.init_to_sample,
        find_heuristic_step_size=True,
    )
    # Record sampler health per draw (energy for E-BFMI, tree size, step size). These
    # are quantities NUTS already computes; recording them does not perturb sampling.
    EXTRA = ("energy", "num_steps", "adapt_state.step_size")
    
    print("running mcmc")
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, jit_model_args=True)
    mcmc.run(rng_key_, X=jnp.array(X), y=jnp.array(y), extra_fields=EXTRA)
    numpyro_data = az.from_numpyro(mcmc)
    numpyro_data.to_netcdf(name)
    print(f'MCMC results successfully saved to "{name}".')

    if track_memory:
        print_memory()
