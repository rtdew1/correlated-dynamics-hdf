"""Recession-effect machinery shared by Figures 19 and 20 (Web Appendix J, Change Probabilities, Onset,
and Duration of Recession Effects); write_json is also used by Tables 15 and 17.

The same logic as scripts/exhibits/fig06_recession_timing_coffee.py (Figure 6), vectorized over
customers. Nothing here is random.

Definitions (baseline t0 = period 20, window periods 20-43):
  change probability  P_it = Pr(beta_it - beta_i,20 < 0 | data) for price sensitivity, the share of
                      posterior draws in which customer i's price coefficient at t is below its period-20
                      value (more negative = more price sensitive).
  onset (Figure 19)   first period in the window with P_it >= 0.5; the cumulative share of customers with
                      onset at or before T, for T = 20..44, out of all customers.
  duration (Fig. 20)  customers with P_it >= 0.8 somewhere are "affected"; onset is the first such period;
                      recovery is the first later period with P_it < 0.5; duration = recovery - onset, or
                      43 - onset when there is no recovery inside the window.
"""
import json
import numpy as np

PERIOD_START, PERIOD_END = 20, 44            # baseline period and end (exclusive) of the window
ONSET_THRESHOLD = 0.5                        # Figure 19 (paper: p_0 = 0.5)
AFFECTED_THRESHOLD, RECOVERY_THRESHOLD = 0.8, 0.5   # Figure 20 (as in fig06)


def time_points():
    return np.arange(PERIOD_START, PERIOD_END)


def price_change_probs(beta_draws, price_idx):
    """(n_params, n_users, T) posterior probability that price sensitivity fell below its period-20 value."""
    w = beta_draws[:, price_idx, :, PERIOD_START:PERIOD_END]        # draws, params, users, T
    return np.mean((w - w[..., 0:1]) < 0, axis=0)


def first_exceedance(prob, thresh=ONSET_THRESHOLD):
    """(n_users,) index within the window of the first P >= thresh, NaN if never."""
    hit = prob >= thresh
    idx = np.argmax(hit, axis=-1).astype(float)
    idx[~hit.any(axis=-1)] = np.nan
    return idx


def cumulative_onset(prob, thresh=ONSET_THRESHOLD):
    """Cumulative proportion of all users whose first exceedance is at or before T, T = 20..44."""
    times = PERIOD_START + first_exceedance(prob, thresh)
    time_range = np.arange(PERIOD_START, PERIOD_END + 1)
    n = prob.shape[0]
    cum = np.array([np.sum(~np.isnan(times) & (times <= T)) / n for T in time_range])
    return time_range, cum


def onset_and_duration(prob, p_threshold=AFFECTED_THRESHOLD, recovery_threshold=RECOVERY_THRESHOLD):
    """Per-user affected flag, onset period and duration, as defined in the module docstring."""
    tp = time_points()
    n_users = prob.shape[0]
    affected = np.zeros(n_users, bool)
    onset = np.full(n_users, np.nan)
    duration = np.full(n_users, np.nan)
    for u in range(n_users):
        series = prob[u]
        above = np.where(series >= p_threshold)[0]
        if len(above) == 0:
            continue
        affected[u] = True
        o = above[0]
        onset[u] = tp[o]
        below = np.where(series[o:] < recovery_threshold)[0]
        duration[u] = (tp[o + below[0]] if len(below) else tp[-1]) - tp[o]
    return affected, onset, duration


def summarize(affected, onset, duration):
    """Share affected, and mean/median onset and duration among the affected."""
    on, du = onset[affected], duration[affected]
    return {'frac_affected': float(np.mean(affected)),
            'mean_onset': float(np.mean(on)) if len(on) else None,
            'median_onset': float(np.median(on)) if len(on) else None,
            'mean_duration': float(np.mean(du)) if len(du) else None,
            'median_duration': float(np.median(du)) if len(du) else None,
            'n_affected': int(affected.sum())}


def write_json(path, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=conv)
