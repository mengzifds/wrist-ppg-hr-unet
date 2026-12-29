"""Pure-NumPy transition prior + sum-product / Viterbi decoding.

The transition prior follows BeliefPPG's ``PriorLayer.fit_layer``
(Gaussian on log-HR changes by default, or Laplace on raw HR changes).
Inputs are per-second bin probabilities.
"""
import numpy as np
from scipy.stats import laplace, norm


def bin_values(n_bins=64, min_bpm=30.0, max_bpm=210.0):
    return min_bpm + (max_bpm - min_bpm) * np.arange(n_bins) / float(n_bins)


def hr_of_bin(i, n_bins=64, min_bpm=30.0, max_bpm=210.0):
    return min_bpm + (max_bpm - min_bpm) * i / float(n_bins)


def fit_transition_prior(label_chunks, n_bins=64, min_bpm=30.0,
                         max_bpm=210.0, distr="gauss", sigma_scale=1.0,
                         alpha=1.0):
    """Fit a (n_bins, n_bins) transition matrix T[new, old].

    label_chunks: list of 1-D arrays of HR in bpm (consecutive 1-s labels).
    """
    if distr == "laplace":
        diffs = np.concatenate([y[1:] - y[:-1] for y in label_chunks
                                if len(y) > 1], axis=0)
        mu, sigma = laplace.fit(diffs)
        sigma = sigma * float(sigma_scale)
    elif distr == "gauss":
        diffs = np.concatenate([np.log(y[1:]) - np.log(y[:-1])
                                for y in label_chunks if len(y) > 1], axis=0)
        mu, sigma = norm.fit(diffs)
        sigma = sigma * float(sigma_scale)
    else:
        raise ValueError(distr)
    if distr == "laplace":
        i = np.arange(n_bins, dtype=np.float32)[:, None]
        j = np.arange(n_bins, dtype=np.float32)[None, :]
        a = np.abs(i - j)
        trans = (laplace.cdf(a + 1, mu, sigma)
                 - laplace.cdf(a - 1, mu, sigma)).astype(np.float64)
    else:
        edges = min_bpm + (max_bpm - min_bpm) * (
            np.arange(n_bins + 1, dtype=np.float64) - 0.5) / float(n_bins)
        log_edges = np.log(edges)
        lo = log_edges[:-1]
        hi = log_edges[1:]
        dmax = hi[:, None] - lo[None, :]
        dmin = lo[:, None] - hi[None, :]
        trans = norm.cdf(dmax, mu, sigma) - norm.cdf(dmin, mu, sigma)
    trans = np.asarray(trans, dtype=np.float64)
    if alpha < 1.0:
        trans = alpha * trans + (1.0 - alpha) / float(n_bins)
    return trans.astype(np.float32)


def decode_sum_product(probs, transition, bins=None):
    """Online sum-product filtering; returns expected HR (bpm)."""
    probs = np.clip(np.asarray(probs, dtype=np.float32), 1e-12, 1.0)
    if bins is None:
        bins = np.arange(probs.shape[1], dtype=np.float32)
    state = np.ones(probs.shape[1], dtype=np.float32) / probs.shape[1]
    out = np.empty(probs.shape[0], dtype=np.float32)
    for t in range(probs.shape[0]):
        prior = transition @ state
        state = prior * probs[t]
        state /= state.sum() + 1e-12
        out[t] = float(np.sum(state * bins))
    return out


def decode_viterbi(probs, transition, bins=None):
    """Viterbi decoding; returns HR (bpm) of the best path."""
    probs = np.clip(np.asarray(probs, dtype=np.float32), 1e-12, 1.0)
    if bins is None:
        bins = np.arange(probs.shape[1], dtype=np.float32)
    T, D = probs.shape
    prev = np.ones(D, dtype=np.float32) / D
    back = np.empty((T, D), dtype=np.int32)
    for t in range(T):
        trans = prev[None, :] * transition  # (new, old)
        best_old = np.argmax(trans, axis=1)
        back[t] = best_old
        cur = trans[np.arange(D), best_old] * probs[t]
        s = cur.sum()
        prev = cur / (s + 1e-12)
    path = np.empty(T, dtype=np.int32)
    cur = int(np.argmax(prev))
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(back[t, cur])
    return bins[path].astype(np.float32)
