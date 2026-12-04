"""Alignment between two string-blind embedding spaces.

- procrustes: the rotation that best maps seed pairs (orthogonal, no stretch).
- csls: cross-domain similarity local scaling retrieval (corrects hubness).
- refine: iterative self-learning, starting from any seed.
- gw_seed: Gromov-Wasserstein matching that uses ONLY within-language similarity tables,
  i.e. no seed words at all. This is the 'Rosetta stone without a stone' step.
- band_seed: the same GW, run on a low band of variance directions first ("Sigh EQ" curriculum).
"""
import numpy as np
import ot


def procrustes(A, B):
    """Orthogonal W minimising ||A W - B||. A, B: (k, d) paired rows."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def csls(S, k=10):
    """S: (ns, nt) cosine similarities. Returns CSLS scores."""
    rs = np.sort(S, axis=1)[:, -k:].mean(1)
    rt = np.sort(S, axis=0)[-k:, :].mean(0)
    return 2 * S - rs[:, None] - rt[None, :]


def mutual_pairs(S):
    a = S.argmax(1)
    b = S.argmax(0)
    return [(i, j) for i, j in enumerate(a) if b[j] == i]


def refine(Xs, Xt, seed, n_src=2500, n_tgt=2500, iters=10, k=10):
    """Self-learning: fit rotation on current pairs, re-induce mutual CSLS pairs, repeat."""
    pairs = list(seed)
    W = None
    for _ in range(iters):
        if len(pairs) < 3:
            break
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        W = procrustes(Xs[a], Xt[b])
        S = csls((Xs[:n_src] @ W) @ Xt[:n_tgt].T, k)
        new = mutual_pairs(S)
        if set(new) == set(pairs):
            break
        pairs = new
    return W, pairs


def gw_coupling(Xs, Xt, n=1200, eps=5e-3, max_iter=300, seed=0):
    """Entropic Gromov-Wasserstein between the top-n words of each language.

    Uses only the two within-language similarity matrices. No word of one language is ever
    compared with a word of the other directly.
    """
    Cs = Xs[:n] @ Xs[:n].T
    Ct = Xt[:n] @ Xt[:n].T
    p = np.full(n, 1.0 / n)
    q = np.full(n, 1.0 / n)
    np.random.seed(seed)
    T = ot.gromov.entropic_gromov_wasserstein(
        Cs, Ct, p, q, loss_fun="square_loss", epsilon=eps, max_iter=max_iter, solver="PPA"
    )
    return T


def gw_seed(Xs, Xt, n=1200, eps=5e-3):
    T = gw_coupling(Xs, Xt, n=n, eps=eps)
    return mutual_pairs(T)


def evaluate(Xs, Xt, W, src_words, tgt_words, gold, src_ids=None, n_tgt=None, k=10):
    """P@1 and P@10 with CSLS retrieval over the target vocabulary."""
    sidx = {w: i for i, w in enumerate(src_words)}
    tidx = {w: i for i, w in enumerate(tgt_words)}
    n_tgt = n_tgt or len(tgt_words)
    items = []
    for s, ans in gold.items():
        if s not in sidx:
            continue
        a = {tidx[t] for t in ans if t in tidx and tidx[t] < n_tgt}
        if not a:
            continue
        if src_ids is not None and sidx[s] not in src_ids:
            continue
        items.append((sidx[s], a))
    if not items:
        return dict(n=0, p1=float("nan"), p10=float("nan"))
    S_all = (Xs @ W) @ Xt[:n_tgt].T
    S = csls(S_all, k)
    p1 = p10 = 0
    for i, a in items:
        order = np.argsort(-S[i])[:10]
        p1 += order[0] in a
        p10 += bool(a & set(order.tolist()))
    return dict(n=len(items), p1=p1 / len(items), p10=p10 / len(items))
