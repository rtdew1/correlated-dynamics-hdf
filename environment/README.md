# Environment

The code runs on Python 3.11 with JAX 0.4.19, NumPyro 0.13.2 and ArviZ 0.17.0, at the exact versions pinned
in `requirements.txt` (CPU) and `requirements-cuda12.txt` (GPU). These are the versions the paper's chains
were fit with, in 2023-2024 on NVIDIA V100 GPUs, and the versions the package's refits used in November 2026.
The full model fits need a GPU. Metrics, exhibits and the simulated example run on a CPU.

## Files

| File | What it is |
|---|---|
| `requirements.txt` | CPU build: exact versions of every package the code imports, with the CPU build of jaxlib 0.4.19. |
| `requirements-cuda12.txt` | The same versions with the CUDA 12.3 / cuDNN 8.9 build of jaxlib 0.4.19 and the NVIDIA cu12 wheels it runs on. Install this one on a GPU. |
| `setup_env.sh` | Builds `<repo>/.venv` from `requirements-cuda12.txt` (`JAX_EXTRA=cuda12`, the default) or `requirements.txt` (`JAX_EXTRA=cpu`). Uses `uv` when it is on the PATH, otherwise `venv` and `pip`. |

## Setup

**On a GPU machine.** An NVIDIA GPU whose driver supports CUDA 12, on x86_64 Linux:

```
bash environment/setup_env.sh
source .venv/bin/activate
```

The script needs Python 3.11. With `uv` on the PATH it installs 3.11 itself (`uv python install 3.11`);
without `uv`, put a 3.11 interpreter on the PATH and run `PYTHON=python3.11 bash environment/setup_env.sh`.
It ends by printing the Python, JAX, NumPyro and ArviZ versions and the devices JAX sees. A GPU should appear
there. There is no CUDA 13 option: jaxlib 0.4.19 has no CUDA 13 build.

**CPU only.** Run `JAX_EXTRA=cpu bash environment/setup_env.sh`, which installs `requirements.txt`; its
`jaxlib` pin is the CPU build. It installs on Linux and on macOS (Apple silicon included). A CPU covers
metrics, exhibits and `simulated_example/`. The full fits were run on GPUs only; their speed on a CPU was not
measured under this stack.

**On a remote GPU machine.** Run the same script there, inside a batch job if that is how the machine is
shared. It needs only Python 3.11 (or `uv`) and network access to PyPI.

## Tested configuration

- Python 3.11, jax and jaxlib 0.4.19 (the CUDA 12.3 / cuDNN 8.9 build on the GPU), numpyro 0.13.2, arviz
  0.17.0, numpy 1.26.3, pandas 2.1.4, xarray 2023.12.0, h5netcdf 1.3.0, h5py 3.10.0, scipy 1.11.4,
  scikit-learn 1.3.2, matplotlib 3.8.2, seaborn 0.13.2, psutil 5.9.7, tqdm 4.66.1.
- Fits: one NVIDIA GPU with 45 GB of memory, 6 CPU cores and 56 GB of RAM per fit. One NVIDIA GPU with at
  least 40 GB of memory is enough; each IRI fit took 0.41 to
  2.48 hours on such a GPU.
- Metrics and exhibits: Linux CPU nodes and an Apple M2 Ultra desktop, under the CPU build.

The fit scripts' environment: set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` so that JAX uses most of the GPU's
memory, and `JAX_PLATFORMS=cuda` so that a fit fails rather than falling back to the CPU.

`hdf/util.py` also reads chains under arviz 1.x, but that path is not the tested one.

## Memory per chain

The fits peaked at 19.3GB of host memory. Reading a chain back takes much more
memory than the file's size (peak resident memory of the metrics jobs):

| Chain | File size | Memory to read and post-process it |
|---|---|---|
| CML (`cml_v1`) | 2.3 GB | 8.8 GB |
| HDF (`hdf_v1_f4_m32`) | 3.1 GB | 23.2 GB |
| GPDH (`gpdh_v1_m32`) | 11.4 GB | 30.9 GB |

The exhibits built from the HDF, GPDH and CML posteriors share one cache of 30.6 GB
(`setup_data.pkl`). Rebuilding it peaked at 47.7 GB,
and the largest CPU job, Table 11, at 49.8 GB, so a
machine with 64 GB of RAM covers every metrics and exhibit job.

## Optional package: nvidia-ml-py3

`hdf/inference.py` has an optional memory printout (`print_memory`, used when memory tracking is switched on)
that imports `nvidia_smi`, from the `nvidia-ml-py3` package. That package is not in the requirements files. No
fit, metric or exhibit needs it. Install it with `pip install nvidia-ml-py3==7.352.0` (the version in the
paper's original environment) only to use the printout.

## Quick start

Without the licensed data, the simulated example checks that the environment works end to end:

```
bash environment/setup_env.sh
source .venv/bin/activate
bash simulated_example/run_example.sh
```

Its fits are meant for a GPU. `simulated_example/README.md` gives its runtimes and results, and the settings
that shorten the chains for a quicker check.
