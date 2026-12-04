"""Matched English–Finnish Bible versus Bible + Wikipedia experiment."""
import argparse
from copy import copy
from pathlib import Path
import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
import torch

from neural_alignment import (ROOT, concepts, hidden_and_lens, rotation, shared_sample,
                              steering, test_examples)
from rosetta.corpus import normalize
from rosetta.neural import Corpus, Predictor, bible, validation
from rosetta.wiki_study import REV, study_data
from wiki_training import train, write_json


def count_map(windows, vocab_size):
    """Distance-weighted PPMI on exactly the windows presented to each LM."""
    total = sparse.csr_matrix((vocab_size, vocab_size), dtype=np.float64)
    rows = windows.reshape(-1, windows.shape[-1])
    for start in range(0, len(rows), 2048):
        chunk = rows[start:start+2048]
        block = sparse.csr_matrix(total.shape, dtype=np.float64)
        for d in range(1, 5):
            left, right = chunk[:, :-d].ravel(), chunk[:, d:].ravel()
            block += sparse.coo_matrix((np.full(left.shape, 1.0 / d), (left, right)), shape=total.shape).tocsr()
        total += block + block.T
    C = total.tocoo()
    pw = np.ravel(total.sum(axis=1)) / C.data.sum()
    pc = np.ravel(total.sum(axis=0)) ** 0.75
    pc /= pc.sum()
    pmi = np.log(C.data / C.data.sum() / (pw[C.row] * pc[C.col]))
    keep = pmi > 0
    P = sparse.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)
    U, S, _ = svds(P, k=160, v0=np.random.default_rng(0).normal(size=vocab_size))
    return normalize(U[:, ::-1] * np.sqrt(S[::-1]))


def tally_ranks(ranks):
    return dict(first=sum(r == 1 for r in ranks.values()), total=len(ranks),
                mean=float(np.mean(list(ranks.values()))), ranks=ranks)


def counting(maps, bank):
    summary = {}
    anchors = sum(r[0] == "anchor" for r in bank)
    names = [r[1] for r in bank[anchors:]]
    for dim in (20, 160):
        families = []
        for i, X in enumerate(maps):
            vec = normalize(X[:, :dim])
            families.append(np.stack([vec[r[2+i]].mean(0) for r in bank]))
        a, b = families
        mapped = a[anchors:] @ rotation(a[:anchors], b[:anchors])
        target = b[anchors:]
        sim = (mapped / np.maximum(np.linalg.norm(mapped, axis=1, keepdims=True), 1e-12)) @ (
            target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-12)).T
        ranks = 1 + (sim > sim.diagonal()[:, None]).sum(1)
        summary[dim] = tally_ranks(dict(zip(names, ranks.tolist())))
    return summary


def wiki_view(corpus, docs):
    view = copy(corpus)
    view.rows = {**corpus.rows, "test": docs}
    return view


def evaluate_pair(out, arm, seed, step, corpora, wiki, banks, args):
    held = shared_sample(*corpora, "test", 192, 8, 42)
    entry = dict(validation={}, tests={})
    models, geometry = [], []
    # Compute one Jacobian per language; the two panels share their anchors.
    bank = banks["original"] + [r for r in banks["fresh"] if r[0] != "anchor"]
    n = sum(r[0] == "anchor" for r in bank)
    index = {r[1]: i for i, r in enumerate(bank)}
    for i, (lang, c) in enumerate(zip(("en", "fi"), corpora)):
        m = Predictor(len(c.words), 64, c.length).to(args.device).eval()
        ck = torch.load(out / f"{arm}-{lang}-{seed}/{step}.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(ck["weights"])
        models.append(m)
        keys = sorted(k for k, row in c.rows["cal"].items() if len(row) >= 8)
        cal = np.random.default_rng(411+i).choice(keys, 32, replace=False).tolist()
        geometry.append(hidden_and_lens(m, c, cal, held, [r[2+i] for r in bank], args.device))
        keys = sorted(wiki[i].rows["test"])
        wikikeys = np.random.default_rng(501+i).choice(keys, min(192, len(keys)), replace=False).tolist()
        entry["validation"][lang] = dict(bible=validation(m, c, held, args.device),
                                          wiki=validation(m, wiki[i], wikikeys, args.device))
    permutations = np.random.default_rng(44)
    perms = [permutations.permutation(n) for _ in range(args.shuffles)]
    for panel, rows in banks.items():
        labels = [r[1] for r in rows[n:]]
        forms = [r[3] for r in rows[n:]]
        ids = [index[r[1]] for r in rows]
        entry["tests"][panel] = {}
        for domain, view in (("bible", corpora[1]), ("wiki", wiki[1])):
            samples = test_examples(view, forms, args.per_word, 43)
            if not samples:
                raise ValueError(f"No {panel} family examples in {domain}")
            s = steering(models[1], samples, geometry[0][1][ids], geometry[1][1][ids], n,
                         labels, geometry[1][2]*0.1, perms, args.device, forms)
            entry["tests"][panel][domain] = s
    return entry


def markdown(report):
    lines = ["# Paired Bible and Wikipedia training", "",
             "All gains are changes in natural-log probability. First guesses are among the eligible families in each panel.",
             "", "| Arm | Panel | Counting first (20 axes) | Counting first (160 axes) |",
             "|---|---|---:|---:|"]
    for arm, panels in report["counting"].items():
        for panel, values in panels.items():
            a, b = values.values()
            lines.append(f"| {arm} | {panel} | {a['first']}/{a['total']} | {b['first']}/{b['total']} |")
    lines += ["", "| Arm | Seed | Step | Panel | Domain | J first | Exact / shuffled | Family / shuffled | Form given family |",
              "|---|---:|---:|---|---|---:|---:|---:|---:|"]
    for row in report["checkpoints"]:
        for panel, domains in row["tests"].items():
            for domain, s in domains.items():
                rank = tally_ranks(s["j_ranks"])
                exact, family = s["logp_gain"], s["family"]["logp_gain"]
                lines.append(f"| {row['arm']} | {row['seed']} | {row['step']} | {panel} | {domain} | "
                             f"{rank['first']}/{rank['total']} | {exact['observed']:+.3f} / {exact['shuffled_mean']:+.3f} | "
                             f"{family['observed']:+.3f} / {family['shuffled_mean']:+.3f} | "
                             f"{s['form_given_family']['logp_gain']['observed']:+.3f} |")
    primary = paired_summary(report)
    if primary:
        lines += ["", "## Final paired differences", "",
                  "Mixed minus Bible only, computed within each initialization seed. "
                  "Family and exact gains have their own shuffled-anchor means subtracted.",
                  "", "| Panel | Domain | Seeds | Family differences (nats) | Mean | Exact mean |",
                  "|---|---|---|---|---:|---:|"]
        for r in primary:
            signed = ", ".join(f"{d:+.4f}" for d in r["family"])
            seeds = ", ".join(map(str, r["seeds"]))
            lines.append(f"| {r['panel']} | {r['domain']} | {seeds} | {signed} | "
                         f"{np.mean(r['family']):+.4f} | {np.mean(r['exact']):+.4f} |")
    return "\n".join(lines)+"\n"


def paired_summary(report):
    final = max(report["protocol"]["steps"])
    entries = {(r["arm"],r["seed"]): r for r in report["checkpoints"] if r["step"] == final}
    seeds = [s for s in report["protocol"]["seeds"] if ("mixed",s) in entries and ("bible",s) in entries]
    if not seeds:
        return []
    def adjusted(metric):
        return metric["observed"] - metric["shuffled_mean"]
    rows = []
    for panel in report["panels"]:
        for domain in ("bible","wiki"):
            row = dict(panel=panel, domain=domain, seeds=seeds, family=[], exact=[])
            for seed in seeds:
                clean = entries["bible",seed]["tests"][panel][domain]
                mix = entries["mixed",seed]["tests"][panel][domain]
                row["family"].append(adjusted(mix["family"]["logp_gain"])-adjusted(clean["family"]["logp_gain"]))
                row["exact"].append(adjusted(mix["logp_gain"])-adjusted(clean["logp_gain"]))
            rows.append(row)
    return rows



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--out", type=Path, default=ROOT/"runs/wiki-comparison")
    parser.add_argument("--wiki-words", type=int, default=3_000_000)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 400, 1200, 2400])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--shuffles", type=int, default=39)
    parser.add_argument("--per-word", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    steps = sorted(set([0]+args.steps))
    if (steps[0] < 0 or steps[-1] < 1 or args.batch < 2 or args.batch % 2
            or min(args.wiki_words,args.shuffles,args.per_word) < 1 or min(args.seeds)<0
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use positive budgets, an even batch size, and distinct nonnegative seeds.")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    config = dict(wiki_words=args.wiki_words, steps=steps, seeds=args.seeds, batch=args.batch,
                  shuffles=args.shuffles, per_word=args.per_word, wikipedia_revision=REV)
    config_path = out/"protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Changed protocol: choose a different --out directory")
    write_json(config_path, config)
    corpora = [Corpus(bible(args.data, lang), 8000, 32) for lang in ("English","Finnish")]
    by_lang, wiki, splits = [], [], {}
    for c, lang in zip(corpora, ("en", "fi")):
        wins, docs, splits[lang] = study_data(c,args.data,lang,args.wiki_words,steps[-1],args.batch)
        by_lang.append(wins)
        wiki.append(wiki_view(c,docs))
    write_json(out/"articles.json", splits)
    original = concepts(*corpora)
    full = concepts(*corpora, extra=Path(__file__).with_name("fresh_concepts.tsv"))
    old = {r[1] for r in original}
    banks = dict(original=original, fresh=[r for r in full if r[0]=="anchor" or r[1] not in old])
    report = dict(protocol=config, anchors=[r[1] for r in original if r[0]=="anchor"],
                  panels={k:[r[1] for r in v if r[0]=="test"] for k,v in banks.items()},
                  counting={}, checkpoints=[])
    for i, arm in enumerate(("bible","mixed")):
        cache = out/f"counting-{arm}.json"
        if not cache.exists():
            maps = [count_map(wins[i],len(c.words)) for wins,c in zip(by_lang,corpora)]
            write_json(cache, {name:counting(maps,rows) for name,rows in banks.items()})
        report["counting"][arm] = json.loads(cache.read_text())
        for seed in args.seeds:
            for c, lang, wins in zip(corpora,("en","fi"),by_lang):
                train(out,c,wins[i],lang,arm,seed,steps,args.device)
            for step in steps:
                path = out/f"scores-{arm}-{seed}-{step}.json"
                if not path.exists():
                    row = evaluate_pair(out,arm,seed,step,corpora,wiki,banks,args)
                    write_json(path, dict(arm=arm, seed=seed, step=step, **row))
                report["checkpoints"].append(json.loads(path.read_text()))
                report["final_paired"] = paired_summary(report)
                write_json(out/"results.json", report)
                (out/"results.md").write_text(markdown(report),encoding="utf-8")
    print(out/"results.md", flush=True)


if __name__ == "__main__":
    main()
