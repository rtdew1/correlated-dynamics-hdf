# scripts/exhibits/_lib_taxonomy.py: helpers for the weight-based trajectory taxonomy of Web Appendix K
# (Segmentation by Dynamics; Table 16, Figure 22). Imported by tab16_weight_taxonomy.py; produces
# nothing itself. Two groups of functions, pure numpy:
#   - row_scores / agg_scores / weight_taxonomy: linear sufficient-statistic scores of the
#     factor weights and the seven-type trajectory taxonomy built on them.
#   - fit_clogit / quarterly_price_path / simulate_choices: quarter-by-quarter conditional
#     logits (brand dummies + price + promo, mirroring the HDF utility with brand 0 as the
#     zero-intercept base) and constant-preference choice simulation, used only for the
#     endogeneity placebo (Web Appendix K, Validity): placebo choices simulated on the REAL
#     price paths must show flat quarterly paths if the estimator does not manufacture
#     dynamics from price movement.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import numpy as np


def fit_clogit(P, R, y, l2=1e-3, max_iter=60, tol=1e-7):
    """Conditional logit: u_b = delta_b(base 0) + bp*price_b + br*promo_b. Newton MLE.
    P, R: (n_obs, n_brands) price/promo of each alternative; y: chosen index.
    Returns (theta, se, ll): theta = [delta_1..delta_{B-1}, bp, br]."""
    n, B = P.shape
    J = B - 1 + 2
    F = np.zeros((n, B, J))
    for b in range(1, B):
        F[:, b, b-1] = 1.0
    F[:, :, J-2] = P
    F[:, :, J-1] = R
    th = np.zeros(J)
    I = np.eye(J)
    H = -I
    for _ in range(max_iter):
        U = F @ th
        U -= U.max(axis=1, keepdims=True)
        Pr = np.exp(U); Pr /= Pr.sum(axis=1, keepdims=True)
        Fbar = np.einsum('kb,kbj->kj', Pr, F)
        g = (F[np.arange(n), y] - Fbar).sum(axis=0) - l2 * th
        H = -(np.einsum('kb,kbi,kbj->ij', Pr, F, F) - Fbar.T @ Fbar) - l2 * I
        step = np.linalg.solve(H, g)
        th = th - step
        if np.abs(step).max() < tol:
            break
    U = F @ th; U -= U.max(axis=1, keepdims=True)
    Pr = np.exp(U); Pr /= Pr.sum(axis=1, keepdims=True)
    ll = float(np.log(Pr[np.arange(n), y] + 1e-300).sum())
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return th, se, ll


def quarterly_price_path(P, R, y, q, T=48, min_obs=50, l2=1e-3):
    """Fit fit_clogit per quarter; return (T,) price-coef path + SEs (nan where too few obs)."""
    bp = np.full(T, np.nan); se = np.full(T, np.nan)
    for t in range(T):
        m = q == t
        if m.sum() < min_obs:
            continue
        th, s, _ = fit_clogit(P[m], R[m], y[m], l2=l2)
        bp[t] = th[-2]; se[t] = s[-2]
    return bp, se


def simulate_choices(P, R, delta, bp, br, rng):
    """Simulate MNL choices on the REAL design. bp scalar (homogeneous) or per-row array
    (heterogeneous-but-CONSTANT-in-time person effects)."""
    n, B = P.shape
    U = np.zeros((n, B))
    U[:, 1:] += delta
    U += P * (np.asarray(bp)[:, None] if np.ndim(bp) else bp)
    U += R * br
    U -= U.max(axis=1, keepdims=True)
    Pr = np.exp(U); Pr /= Pr.sum(axis=1, keepdims=True)
    return (Pr.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1)


def row_scores(weights, contrast):
    """Raw linear sufficient-statistic scores, one per person per parameter row:
    score[i, r] = sum_l weights[l, i, r] * contrast[l].
    weights: (4 factors, people, n_param_rows) softplus posterior means. Returns (people, n_rows)."""
    return np.einsum('lpr,l->pr', weights, contrast)


def agg_scores(scores_by_row, scale):
    """Average per-row (per-category) scores into one score per person, after dividing each
    row by a COMMON per-row scale. Mirrors the path construction: z-scoring a path divides
    all its time-contrasts by one sigma per category, so different contrasts of the same
    category must share a scale. scale: (n_rows,)."""
    return (scores_by_row / scale).mean(axis=1)


def weight_taxonomy(rec_change, post_recovery, end_change, trough_depth, decline_before_rec,
                    move_sd=0.5, band_sd=0.25):
    """The seven trajectory types, as threshold rules on linear weight scores.

    Each input is a per-person score <omega_i, c> for one factor-path contrast c
    (windows are 0-indexed quarters; recession = q27-33, PRE = q20-26, POST = q34-40).
    Because time-contrasts cancel the level alpha, these scores fully determine the
    corresponding change in the person's fitted sensitivity path — the paper's "weights are
    sufficient statistics" identity.

      rec_change         = <omega, theta(REC) - theta(PRE)>: recession-window change;
                           negative = sensitivity deepens during the official recession
      post_recovery      = <omega, theta(POST) - theta(REC)>: post-recession recovery;
                           positive = bounces back after the official window
      end_change         = <omega, theta(q41-47) - theta(PRE)>: end-of-sample change
                           relative to the pre-recession window
      trough_depth       = <omega, theta(q24-33) - avg(theta(q0-6), theta(q41-47))>:
                           negative = path is LOW near the recession relative to both
                           endpoints (the long-U shape of the paper's case-study figure)
      decline_before_rec = <omega, theta(q0-6) - theta(PRE)>: positive = the path fell
                           between the early sample and the pre-window, i.e., this
                           person's downturn began before the official recession

    Thresholds are in cross-person standard deviations of the respective score:
    `move_sd` (default 0.5) is the bar for ASSERTING a movement (dip/rise/trough/late
    decline); `band_sd` (default 0.25) plays two roles — the recovery split within
    already-qualified drops, and the (stricter) stability box. Types are mutually exclusive.
    """
    # The common yardstick for all recession-window comparisons: the cross-person SD of
    # the recession-change score.
    rec_sd = rec_change.std()

    # --- raw candidate pools for the two RECOVERING dip shapes ---------------------------
    deep_trough = (
        trough_depth < -move_sd * trough_depth.std()  # their path near the recession sits LOWER (relative to
                                                      # their own early- and late-sample levels) than move_sd
                                                      # cross-person SDs of the trough score: a clear long-U shape
    )
    recovering_drop = (
        (rec_change < -move_sd * rec_sd)              # their coefficient FELL from the pre-window into the official
                                                      # recession by more than move_sd cross-person SDs
        & (post_recovery > band_sd * rec_sd)          # AND it rose back after the recession by at least band_sd of
                                                      # that SAME recession yardstick, i.e., they clawed back at
                                                      # least a meaningful fraction of a typical qualifying drop
    )

    # --- the seven mutually exclusive types ----------------------------------------------
    early_onset = (
        deep_trough                                   # they have the long-U shape,
        & (
            ~recovering_drop                          # and EITHER they are not also an official-window
                                                      # drop-with-recovery (so no conflict to resolve),
            | (decline_before_rec > -rec_change)      # OR (tie-break) the amount they fell BEFORE the official
                                                      # window exceeds the amount they fell inside it — their
                                                      # downturn mostly pre-dates the recession
        )
    )
    rec_dip = (
        recovering_drop                               # official-window drop that recovers afterward,
        & ~early_onset                                # minus anyone the tie-break assigned to early-onset
    )
    no_recovery = (
        (rec_change < -move_sd * rec_sd)              # fell in the official window just like the dips,
        & (post_recovery <= band_sd * rec_sd)         # BUT did NOT bounce back meaningfully afterward,
        & ~early_onset                                # and is not claimed by early-onset
    )
    rise = (
        (rec_change > move_sd * rec_sd)               # their coefficient ROSE during the official window by more
                                                      # than move_sd cross-person SDs,
        & ~early_onset                                # and they are not an early-onset person (whose rebound can
                                                      # itself look like a within-window rise)
    )
    late_decline = (
        ~(early_onset | rec_dip)                      # not already classified as a recovering-dip type,
        & (end_change < -move_sd * end_change.std())  # AND by the end of the sample they sit LOWER than their
                                                      # pre-recession level by more than move_sd SDs of the
                                                      # end-change score,
        & (np.abs(rec_change) <= move_sd * rec_sd)    # AND their official-window change was too small to qualify
                                                      # as a drop or a rise — flat through the recession itself
    )
    stable = (
        (np.abs(rec_change) <= band_sd * rec_sd)      # essentially no movement in the official window (within the
                                                      # TIGHTER band_sd band — a stricter bar, because 'stable' is
                                                      # a positive claim that nothing happened),
        & (np.abs(end_change) <= band_sd * end_change.std())  # AND essentially no end-of-sample change either,
        & ~(early_onset | rec_dip)                    # and not claimed by a dip type (a U-shaped person can have
                                                      # small window and end changes yet still not be 'stable')
    )
    mixed = ~(early_onset | rec_dip | no_recovery | rise | late_decline | stable)
    # ^ everyone else: movement between the bands (bigger than band_sd, smaller than move_sd),
    #   or a shape with no named type — deliberately left as an honest residual rather than
    #   being forced into the nearest type
    return {'early-onset dip': early_onset, 'rec-period dip': rec_dip, 'no-recovery drop': no_recovery,
            'rise': rise, 'late decline': late_decline, 'stable': stable, 'other/mixed': mixed}
