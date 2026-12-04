"""Reproduce every number in the README.

    python experiments/run_all.py --data DIR      (DIR holds English.xml, Finnish.xml, ... from
                                                    github.com/christos-c/bible-corpus/tree/master/bibles)

Writes results/results.json and prints markdown tables. CPU only, ~10 minutes.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rosetta.align import evaluate, procrustes  # noqa: E402
from rosetta.anchored import name_anchors, pipeline  # noqa: E402
from rosetta.corpus import Embedding, gold_dictionary, load_verses, normalize, select  # noqa: E402

TARGETS = ["Finnish", "German", "Hungarian", "Vietnamese"]


def neighbourhood_hit(Es, Et, W, src_words, tgt_words, gold, k_nn=10):
    """Of the rank-1 answers that are WRONG, how many are a correct translation of one of the
    source word's 10 nearest neighbours (right kind, wrong word)?"""
    from rosetta.align import csls

    sidx = {w: i for i, w in enumerate(src_words)}
    tidx = {w: i for i, w in enumerate(tgt_words)}
    S = csls((Es @ W) @ Et.T)
    wrong = near = 0
    for s, ans in gold.items():
        if s not in sidx:
            continue
        a = {tidx[t] for t in ans if t in tidx}
        if not a:
            continue
        i = sidx[s]
        top = int(np.argmax(S[i]))
        if top in a:
            continue
        wrong += 1
        nn = np.argsort(-(Es @ Es[i]))[1 : k_nn + 1]
        hit = False
        for j in nn:
            g = gold.get(src_words[j])
            if g and tgt_words[top] in g:
                hit = True
                break
        near += hit
    return near / max(wrong, 1), wrong


def band_test(Es, Et, src_words, tgt_words, gold, n_test=200, band=20, n_bands=8, seed=0, max_train=None):
    tidx = {w: i for i, w in enumerate(tgt_words)}
    sidx = {w: i for i, w in enumerate(src_words)}
    items = [s for s in gold if s in sidx and any(t in tidx for t in gold[s])]
    random.Random(seed).shuffle(items)
    test, train = items[:n_test], items[n_test:]
    if max_train:
        train = train[:max_train]
    tg = {s: gold[s] for s in test}
    A = np.array([sidx[s] for s in train])
    B = np.array([min(tidx[t] for t in gold[s] if t in tidx) for s in train])
    out = {"n_train": len(train), "n_test": len(test), "bands": [], "lowpass": {}, "highpass": {}}

    def run(ds, dt):
        Xs, Xt = normalize(Es[:, ds]), normalize(Et[:, dt])
        W = procrustes(Xs[A], Xt[B])
        r = evaluate(Xs, Xt, W, src_words, tgt_words, tg)
        return round(r["p1"], 3), round(r["p10"], 3)

    for b in range(n_bands):
        d = list(range(b * band, (b + 1) * band))
        out["bands"].append(run(d, d))
    out["mismatched_0_vs_4"] = run(list(range(band)), list(range(4 * band, 5 * band)))
    for k in [10, 20, 40, 80, 160]:
        out["lowpass"][k] = run(list(range(k)), list(range(k)))
    for k in [20, 40, 80]:
        out["highpass"][k] = run(list(range(k, 160)), list(range(k, 160)))
    return out


def anchor_test(Es, Et, src_words, tgt_words, gold, Ks=(20, 40, 80), ks=(20, 160), draws=3):
    tidx = {w: i for i, w in enumerate(tgt_words)}
    sidx = {w: i for i, w in enumerate(src_words)}
    items = [s for s in gold if s in sidx and any(t in tidx for t in gold[s])]
    out = {}
    for K in Ks:
        for k in ks:
            res = []
            for d in range(draws):
                anc = random.Random(d).sample(items, K)
                ap = [(sidx[s], min(tidx[t] for t in gold[s] if t in tidx)) for s in anc]
                W, _ = pipeline(Es, Et, ap, k=k)
                ev = {s: gold[s] for s in items if s not in anc}
                r = evaluate(Es, Et, W, src_words, tgt_words, ev)
                near, wrong = neighbourhood_hit(Es, Et, W, src_words, tgt_words, ev)
                res.append((r["p1"], r["p10"], near))
            m = np.mean(res, 0)
            out[f"K{K}_k{k}"] = [round(float(x), 3) for x in m]
    return out


def name_test(Es, Et, src_words, tgt_words, gold, K=20, k=20):
    na = name_anchors(src_words, tgt_words, max_pairs=K)
    sidx = {w: i for i, w in enumerate(src_words)}
    tidx = {w: i for i, w in enumerate(tgt_words)}
    ap = [(sidx[s], tidx[t]) for s, t in na]
    if len(ap) < 5:
        return {"names": na, "p1": None, "p10": None}
    W, _ = pipeline(Es, Et, ap, k=k)
    ev = {s: v for s, v in gold.items() if s not in dict(na)}
    r = evaluate(Es, Et, W, src_words, tgt_words, ev)
    return {"names": na, "p1": round(r["p1"], 3), "p10": round(r["p10"], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)  # noqa: E731

    en = load_verses(os.path.join(args.data, "English.xml"))
    E = Embedding(en)
    results = {}
    for L in TARGETS:
        log(f"English -> {L}")
        tv = load_verses(os.path.join(args.data, f"{L}.xml"))
        T = Embedding(tv)
        gold = gold_dictionary(en, tv, E.words, T.words)
        r = {"gold_entries": len(gold)}
        r["band"] = band_test(E.X, T.X, E.words, T.words, gold)
        log(f"  band done {r['band']['bands'][:3]}")
        r["anchors"] = anchor_test(E.X, T.X, E.words, T.words, gold)
        log(f"  anchors done {r['anchors']}")
        r["names"] = name_test(E.X, T.X, E.words, T.words, gold)
        log(f"  names {r['names']['p1']} {r['names']['p10']}")
        results[f"en-{L}"] = r

    # Non-parallel control: English embedded from the Old Testament only, Finnish from the New
    # Testament only. The two never saw the same text. Gold still comes from full verse alignment.
    log("non-parallel control: English OT vs Finnish NT")
    fi = load_verses(os.path.join(args.data, "Finnish.xml"))
    Eo = Embedding(select(en, "ot"))
    Fn = Embedding(select(fi, "nt"), n_words=2500)
    gold = gold_dictionary(en, fi, Eo.words, Fn.words)
    r = {"gold_entries": len(gold)}
    r["band"] = band_test(Eo.X, Fn.X, Eo.words, Fn.words, gold)
    r["anchors"] = anchor_test(Eo.X, Fn.X, Eo.words, Fn.words, gold, Ks=(40, 80))
    # same-content reference at the same scale: OT vs OT
    Fo = Embedding(select(fi, "ot"))
    gold2 = gold_dictionary(en, fi, Eo.words, Fo.words)
    r2 = {"gold_entries": len(gold2)}
    r2["band"] = band_test(Eo.X, Fo.X, Eo.words, Fo.words, gold2)
    r2["anchors"] = anchor_test(Eo.X, Fo.X, Eo.words, Fo.words, gold2, Ks=(40, 80))
    results["control_enOT-fiNT"] = r
    results["control_enOT-fiOT"] = r2
    log("controls done")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
