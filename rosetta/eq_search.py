"""EQ search: blind (seed-free) alignment that opens variance bands one at a time.

Observation behind it (see README, 'The diamond, measured'): after independent PPMI-SVD,
each language's highest-variance axes correspond across languages, and the true rotation is
close to diagonal at the top and mixes more with rank. So instead of searching the full
d x d rotation at once (where Gromov-Wasserstein failed on Bible-sized corpora), we:

  1. start with the top `k0` axes and enumerate their sign flips (axes from an SVD only
     have a sign ambiguity if they correspond),
  2. widen the low-pass by `step` axes at a time, trying sign flips of the new axes plus
     random mixing of the new axes with their neighbours,
  3. polish each candidate with ICP (mutual nearest neighbours -> Procrustes),
  4. keep a small beam by a LABEL-FREE score: mean CSLS similarity of mutual nearest
     neighbours among frequent words (how well the two clouds interlock).

No word pair, string, or verse alignment is used anywhere in this file.
"""
import itertools

import numpy as np

from .align import csls, mutual_pairs, procrustes
from .corpus import normalize


def interlock_score(Ys, Yt, k=10):
    """Label-free fit of two aligned clouds: mean CSLS of mutual nearest neighbours,
    times the fraction of words that have a mutual partner."""
    S = csls(Ys @ Yt.T, k)
    pairs = mutual_pairs(S)
    if not pairs:
        return -1.0, pairs
    vals = np.array([S[i, j] for i, j in pairs])
    return float(vals.mean() * len(pairs) / len(Ys)), pairs


def icp(Xs, Xt, W, iters=8, k=10):
    for _ in range(iters):
        S = csls((Xs @ W) @ Xt.T, k)
        pairs = mutual_pairs(S)
        if len(pairs) < Xs.shape[1] + 2:
            break
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        W_new = procrustes(Xs[a], Xt[b])
        if np.allclose(W_new, W, atol=1e-6):
            break
        W = W_new
    return W


def _random_orthogonal(n, rng):
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    return Q * np.sign(np.diag(R))


def eq_search(Es, Et, n_words=1500, k0=2, k_max=30, step=2, beam=4, n_mix=6, mix=0.6, seed=0, log=None):
    """Return (W_top, k_max) mapping source top-k_max axes onto target top-k_max axes."""
    rng = np.random.default_rng(seed)

    def low(X, k):
        return normalize(X[:n_words, :k])

    # stage 0: sign enumeration of the first k0 axes
    Xs, Xt = low(Es, k0), low(Et, k0)
    cands = []
    for signs in itertools.product([1, -1], repeat=k0):
        W = icp(Xs, Xt, np.diag(signs).astype(float))
        sc, _ = interlock_score(Xs @ W, Xt)
        cands.append((sc, W))
    cands.sort(key=lambda c: -c[0])
    cands = cands[:beam]
    k = k0
    while k < k_max:
        k_new = min(k + step, k_max)
        Xs, Xt = low(Es, k_new), low(Et, k_new)
        nxt = []
        for _, Wp in cands:
            base = np.eye(k_new)
            base[:k, :k] = Wp
            m = k_new - k
            for signs in itertools.product([1, -1], repeat=m):
                for r in range(n_mix):
                    W0 = base.copy()
                    W0[k:, k:] = np.diag(signs)
                    if r:
                        # mix new axes with a window of their neighbours
                        lo = max(0, k - 2 * m)
                        blk = k_new - lo
                        G = _random_orthogonal(blk, rng)
                        G = (1 - mix) * np.eye(blk) + mix * G
                        U, _, Vt = np.linalg.svd(G)
                        G = U @ Vt
                        W0[:, lo:] = W0[:, lo:] @ G
                    W = icp(Xs, Xt, W0)
                    sc, _ = interlock_score(Xs @ W, Xt)
                    nxt.append((sc, W))
        nxt.sort(key=lambda c: -c[0])
        cands = nxt[:beam]
        k = k_new
        if log:
            log(f"  k={k:3d} best interlock {cands[0][0]:.4f}")
    return cands[0][1], k_max


def seed_from_low_band(Es, Et, W, k, n_src=2500, n_tgt=2500):
    """Mutual CSLS pairs in the aligned low band, used to seed full-dimension refinement."""
    Ys = normalize(Es[:n_src, :k]) @ W
    Yt = normalize(Et[:n_tgt, :k])
    return mutual_pairs(csls(Ys @ Yt.T))
