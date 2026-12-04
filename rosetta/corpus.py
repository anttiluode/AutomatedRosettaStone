"""Corpus loading, string-blind monolingual embeddings, and an evaluation-only gold dictionary.

Each language is embedded ONLY from its own text. No translation signal enters the embeddings.
The verse alignment of the Bible corpus is used for one thing: grading answers (gold_dictionary).
"""
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)

OLD_TESTAMENT = {
    "GEN", "EXO", "LEV", "NUM", "DEU", "JOS", "JDG", "RUT", "1SA", "2SA", "1KI", "2KI", "1CH", "2CH",
    "EZR", "NEH", "EST", "JOB", "PSA", "PRO", "ECC", "SON", "ISA", "JER", "LAM", "EZE", "DAN", "HOS",
    "JOE", "AMO", "OBA", "JON", "MIC", "NAH", "HAB", "ZEP", "HAG", "ZEC", "MAL",
}


def load_verses(path):
    """Return {verse_id: [tokens]} with lowercase letter-only tokens."""
    verses = {}
    for _, el in ET.iterparse(path):
        if el.tag == "seg" and el.get("type") == "verse":
            text = (el.text or "").lower()
            toks = TOKEN.findall(text)
            if toks:
                verses[el.get("id")] = toks
            el.clear()
    return verses


def book_of(verse_id):
    return verse_id.split(".")[1]


def select(verses, part):
    """part: 'all', 'ot' (Old Testament), 'nt' (New Testament)."""
    if part == "all":
        return verses
    want_ot = part == "ot"
    return {k: v for k, v in verses.items() if (book_of(k) in OLD_TESTAMENT) == want_ot}


class Embedding:
    """PPMI + truncated SVD word vectors from one monolingual corpus.

    The returned object exposes words (list), index (dict) and X (n x d, centred, unit rows).
    Nothing about spelling is used: rows are just ids with co-occurrence counts.
    """

    def __init__(self, verses, n_words=3000, n_ctx=8000, window=4, dim=160, cds=0.75, eig=0.5):
        stream = []
        for vid in sorted(verses, key=_verse_key):
            stream.extend(verses[vid])
            stream.append(None)  # verse boundary: windows do not cross it
        freq = Counter(t for t in stream if t is not None)
        self.freq = freq
        self.words = [w for w, _ in freq.most_common(n_words)]
        ctx_words = [w for w, _ in freq.most_common(n_ctx)]
        self.index = {w: i for i, w in enumerate(self.words)}
        cidx = {w: i for i, w in enumerate(ctx_words)}

        rows, cols, vals = [], [], []
        seg = []
        for t in stream + [None]:
            if t is not None:
                seg.append(t)
                continue
            for i, w in enumerate(seg):
                wi = self.index.get(w)
                if wi is None:
                    continue
                lo, hi = max(0, i - window), min(len(seg), i + window + 1)
                for j in range(lo, hi):
                    if j == i:
                        continue
                    ci = cidx.get(seg[j])
                    if ci is not None:
                        rows.append(wi)
                        cols.append(ci)
                        vals.append(1.0 / abs(i - j))
            seg = []
        C = sp.coo_matrix((vals, (rows, cols)), shape=(len(self.words), len(ctx_words))).tocsr()
        C.sum_duplicates()

        total = C.sum()
        pw = np.asarray(C.sum(1)).ravel() / total
        pc = np.asarray(C.sum(0)).ravel() ** cds
        pc = pc / pc.sum()
        C = C.tocoo()
        pmi = np.log(C.data / total / (pw[C.row] * pc[C.col] + 1e-30) + 1e-30)
        keep = pmi > 0
        P = sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)

        v0 = np.random.default_rng(0).normal(size=min(P.shape))  # deterministic ARPACK start
        U, S, _ = svds(P, k=dim, v0=v0)
        order = np.argsort(-S)
        U, S = U[:, order], S[order]
        X = U * (S ** eig)
        self.X = normalize(X)
        self.dim = dim


def _verse_key(vid):
    parts = vid.split(".")
    return (parts[1], int(parts[2]), int(parts[3]))


def normalize(X):
    """Unit rows, centre, unit rows (the usual iterative normalisation)."""
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def gold_dictionary(src_verses, tgt_verses, src_words, tgt_words, min_count=8, min_dice=0.35, slack=0.8):
    """EVALUATION ONLY. Word associations across aligned verses (Dice coefficient).

    For each source word the accepted answers are all target words whose Dice is within
    `slack` of the best one (so Finnish 'vesi', 'veden', 'vettä' can all count for 'water').
    A source word gets an entry only if its best Dice >= min_dice.
    """
    shared = sorted(set(src_verses) & set(tgt_verses))
    sset = set(src_words)
    tset = set(tgt_words)
    s_occ, t_occ = defaultdict(set), defaultdict(set)
    for k, vid in enumerate(shared):
        for w in set(src_verses[vid]):
            if w in sset:
                s_occ[w].add(k)
        for w in set(tgt_verses[vid]):
            if w in tset:
                t_occ[w].add(k)
    # inverted index for speed
    t_by_verse = defaultdict(list)
    for t, occ in t_occ.items():
        if len(occ) >= min_count:
            for k in occ:
                t_by_verse[k].append(t)
    gold = {}
    for s, occ in s_occ.items():
        if len(occ) < min_count:
            continue
        co = Counter()
        for k in occ:
            co.update(t_by_verse[k])
        if not co:
            continue
        scores = {t: 2 * c / (len(occ) + len(t_occ[t])) for t, c in co.items()}
        best = max(scores.values())
        if best < min_dice:
            continue
        gold[s] = {t for t, d in scores.items() if d >= slack * best}
    return gold
