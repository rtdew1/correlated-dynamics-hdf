#!/bin/bash
# Build the replication package's Python environment in <repo>/.venv: Python 3.11, jax/jaxlib 0.4.19,
# numpyro 0.13.2, arviz 0.17.0, the versions the paper's chains were fit with.
#
#   bash environment/setup_env.sh                  # NVIDIA GPU, CUDA 12 driver: requirements-cuda12.txt
#   JAX_EXTRA=cpu bash environment/setup_env.sh    # no GPU: requirements.txt (CPU jaxlib), slow but complete
#
# Needs Python 3.11. With uv on PATH, uv installs it if it is missing (`uv python install 3.11`); without uv,
# put a 3.11 interpreter on PATH and pass it: PYTHON=python3.11 bash environment/setup_env.sh. There is no
# CUDA 13 option: jaxlib 0.4.19 has no CUDA 13 build. To build on a remote GPU machine, run this
# script there, inside a batch job if that is how the machine is shared.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$REPO/.venv"
JAX_EXTRA="${JAX_EXTRA:-cuda12}"

case "$JAX_EXTRA" in
  cuda12) REQ="$REPO/environment/requirements-cuda12.txt" ;;
  cpu)    REQ="$REPO/environment/requirements.txt" ;;
  *) echo "JAX_EXTRA must be cuda12 or cpu (got '$JAX_EXTRA')" >&2; exit 2 ;;
esac

if command -v uv >/dev/null 2>&1; then
  if [ -n "${PYTHON:-}" ]; then
    uv venv --python "$(command -v "$PYTHON")" "$VENV"
  else
    uv python install 3.11
    uv venv --python 3.11 "$VENV"
  fi
  INSTALL=(uv pip install --python "$VENV/bin/python")
else
  PY="${PYTHON:-python3.11}"
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  INSTALL=("$VENV/bin/python" -m pip install)
fi

"${INSTALL[@]}" -r "$REQ"

"$VENV/bin/python" -c 'import sys, jax, numpyro, arviz; print("python", sys.version.split()[0]); print("jax", jax.__version__, "numpyro", numpyro.__version__, "arviz", arviz.__version__); print("devices", jax.devices())'
echo "environment ready: source $VENV/bin/activate"
