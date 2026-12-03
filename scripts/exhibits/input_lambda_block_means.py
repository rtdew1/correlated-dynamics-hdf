"""Inline numbers num:086-088 (Section 4, Correlated Dynamics Between Categories): the mean
cross-category correlation in Lambda_omega within three parameter blocks, as printed in the final
text: promotion sensitivities (mean 0.293), private-label intercepts (0.182), price sensitivities
(0.125).

Definition: Lambda_omega is estimated by its posterior mean E[L L^T] over the Cholesky draws; each
number ('value') is the mean of the 21 upper-triangle entries of the 7x7 block for that parameter type.
For comparison the JSON also gives the same block means of the point estimate (E[L])(E[L])^T, the
estimate plotted in Figures 4 and 16 ('value_at_mean_cholesky').

Inputs: <chains_dir>/<fit_id>.nc (lkj_weights_corr).
Outputs: outputs/metrics/lambda_block_means.json.
"""
import os
import sys
import json
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib_lambda as lib

import numpy as np

from hdf import paths

BLOCKS = [('num:086', 'promotion', 'is_promo'),
          ('num:087', 'private_label_intercepts', 'is_private_label'),
          ('num:088', 'price', 'is_price')]


def block_mean(M, idx):
    sub = M[np.ix_(idx, idx)]
    return float(sub[np.triu_indices(len(idx), 1)].mean())


def main():
    args = lib.base_parser(__doc__.splitlines()[0]).parse_args()
    t0 = time.time()
    chol = lib.load_lkj_chol(args.fit_id, args.chains_dir)
    lab = lib.parameter_labels(n_pars=chol.shape[1])
    post_mean = lib.lambda_posterior_mean(chol)          # E[L L^T], unsorted parameter order
    at_mean_chol = lib.lambda_at_mean_chol(chol)         # (E[L])(E[L])^T
    order = lab['sorted_indices']

    out = {'fit_id': args.fit_id, 'n_draws': int(chol.shape[0]),
           'definition': 'mean of the upper-triangle entries of the 7x7 block of E[L L^T]',
           'numbers': {}}
    for num_id, name, mask in BLOCKS:
        idx = order[lab[mask]]                           # positions in the chain's parameter order
        out['numbers'][name] = {
            'id': num_id, 'parameter_indices': idx.tolist(),
            'parameters': lab['par_names'][idx].tolist(),
            'value': block_mean(post_mean, idx),
            'value_at_mean_cholesky': block_mean(at_mean_chol, idx)}
        print(f"{num_id} {name:26s} E[LL^T] {out['numbers'][name]['value']:.4f}   "
              f"(E L)(E L)^T {out['numbers'][name]['value_at_mean_cholesky']:.4f}")
    json_out = paths.metrics_path('lambda_block_means.json')
    json_out.write_text(json.dumps(out, indent=1))
    print('wrote', lib.rel(json_out))
    print(f'elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
