"""Few-anchor decipherment: a handful of anchor pairs pin the low band, geometry does the rest.

pipeline(Es, Et, anchors, k):
  1. rotation fitted on the anchors using only the top-k variance axes of each language
     (the shared band; see README 'The diamond, measured'),
  2. mutual CSLS pairs in that aligned low band become a much larger seed,
  3. self-learning refinement in the full space.

name_anchors(...): the 'cartouche' route. Proper names keep their sound across languages,
so they are the one place where spelling is allowed to help. Only used to choose anchors.
"""
import numpy as np

from .align import csls, mutual_pairs, procrustes, refine
from .corpus import normalize


def low_band_rotation(Es, Et, anchors, k):
    a = np.array([p[0] for p in anchors])
    b = np.array([p[1] for p in anchors])
    Xs, Xt = normalize(Es[:, :k]), normalize(Et[:, :k])
    return procrustes(Xs[a], Xt[b])


def pipeline(Es, Et, anchors, k=20, n=2500, iters=10):
    if k >= Es.shape[1]:
        W, pairs = refine(Es, Et, anchors, n_src=n, n_tgt=n, iters=iters)
        return W, pairs
    Wl = low_band_rotation(Es, Et, anchors, k)
    Ys = normalize(Es[:n, :k]) @ Wl
    Yt = normalize(Et[:n, :k])
    seed = mutual_pairs(csls(Ys @ Yt.T)) + list(anchors)
    return refine(Es, Et, seed, n_src=n, n_tgt=n, iters=iters)


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def name_anchors(src_words, tgt_words, top=1500, min_len=4, min_sim=0.75, max_pairs=40):
    """Mutual-best spelling-similar pairs among frequent words (candidate proper names)."""
    S = [w for w in src_words[:top] if len(w) >= min_len]
    T = [w for w in tgt_words[:top] if len(w) >= min_len]
    best_s, best_t = {}, {}
    for s in S:
        for t in T:
            if abs(len(s) - len(t)) > 3:
                continue
            sim = 1 - _lev(s, t) / max(len(s), len(t))
            if sim >= min_sim:
                if sim > best_s.get(s, (0, None))[0]:
                    best_s[s] = (sim, t)
                if sim > best_t.get(t, (0, None))[0]:
                    best_t[t] = (sim, s)
    pairs = [(sim, s, t) for s, (sim, t) in best_s.items() if best_t[t][1] == s]
    pairs.sort(key=lambda x: (-x[0], src_words.index(x[1])))
    return [(s, t) for _, s, t in pairs[:max_pairs]]
