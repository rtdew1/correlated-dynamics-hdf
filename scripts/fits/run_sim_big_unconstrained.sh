#!/bin/bash
# sim_big_unconstrained: Constraint simulation, HDF fit with unconstrained weights (Web Appendix A.2)
# The `command` of this fit's entry in fits.json.
cd "$(dirname "$0")/../.."
export HDF_CHAINS_DIR="$(pwd)/outputs/chains"
cd iden_sims/constraint_sim
python run_fits_big.py --only unconstrained
