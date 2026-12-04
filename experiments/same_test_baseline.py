"""Score the co-occurrence word maps on exactly the neural run's test.

Same 96 anchor families and 12 held-out families (experiments/neural_concepts.tsv), same
question: after a rotation fitted on the anchors, where does the correct Finnish family rank
among the 12 held-out Finnish families? A family vector is the mean of its surface forms
that exist in the word map. Compare with the J-space ranks in runs/neural-*/results.json.

    python experiments/same_test_baseline.py --data data
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rosetta.align import procrustes
from rosetta.corpus import Embedding, load_verses, normalize

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); args = ap.parse_args()
rows = [l.split("\t") for l in open(os.path.join(os.path.dirname(__file__), "neural_concepts.tsv"), encoding="utf-8")
        if l.strip() and not l.startswith("#")]
en = Embedding(load_verses(os.path.join(args.data, "English.xml")), n_words=8000)
fi = Embedding(load_verses(os.path.join(args.data, "Finnish.xml")), n_words=8000)

def fam(E, words, X):
    ids = [E.index[w] for w in words.split() if w in E.index]
    return X[ids].mean(0) if ids else None

out = {}
for k in (20, 160):
    Xe, Xf = normalize(en.X[:, :k]), normalize(fi.X[:, :k])
    A, B, T = [], [], []
    for role, ew, fw in rows:
        a, b = fam(en, ew, Xe), fam(fi, fw.strip(), Xf)
        if a is None or b is None:
            continue
        if role == "test":
            T.append((ew.split()[0], a, b))
        else:
            A.append(a)
            B.append(b)
    W = procrustes(np.array(A), np.array(B))
    names = [t[0] for t in T]
    src = np.array([t[1] for t in T]) @ W
    tgt = np.array([t[2] for t in T])
    src /= np.linalg.norm(src, axis=1, keepdims=True); tgt /= np.linalg.norm(tgt, axis=1, keepdims=True)
    S = src @ tgt.T
    ranks = {n: int((S[i] > S[i, i]).sum() + 1) for i, n in enumerate(names)}
    out[f"top{k}"] = {"anchors": len(A), "ranks": ranks, "rank1": sum(r == 1 for r in ranks.values()),
                      "mean_rank": float(np.mean(list(ranks.values())))}
    print(k, out[f"top{k}"])
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/same_test_baseline.json", "w"), indent=1)
