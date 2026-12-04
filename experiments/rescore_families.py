"""Re-run the published English → Finnish intervention on exactly its saved contexts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from neural_alignment import ROOT, concepts, hidden_and_lens, steering, test_examples
from rosetta.neural import Corpus, Predictor, bible


def rescore(run, data, device):
    old = json.loads((run / "results.json").read_text(encoding="utf-8"))
    cfg = old["settings"]
    corpora = [Corpus(bible(data, name), cfg["vocab"], 32) for name in ("English", "Finnish")]
    bank = concepts(*corpora)
    anchors = [r[1] for r in bank if r[0] == "anchor"]
    labels = [r[1] for r in bank if r[0] == "test"]
    if anchors != old["anchor_words"] or labels != old["test_families"]:
        raise ValueError("Glossary or Bible files differ from original run")
    n = len(anchors)
    rng = np.random.default_rng(44)
    perms = [rng.permutation(n) for _ in range(cfg["shuffles"])]
    forms = [r[3] for r in bank[n:]]
    samples = test_examples(corpora[1], forms, cfg["per_word"], 43)
    report = {}
    for previous in old["checkpoints"]:
        step = previous["step"]
        geometry = []
        for i, (name, corpus) in enumerate(zip(("en", "fi"), corpora)):
            ck = torch.load(run / f"{name}-{step}.pt", map_location=device, weights_only=True)
            if ck["words"] != corpus.words:
                raise ValueError("Checkpoint vocabulary differs from corpus")
            model = Predictor(len(corpus.words), ck["width"], ck["length"]).to(device).eval()
            model.load_state_dict(ck["weights"])
            geometry.append(hidden_and_lens(model, corpus, old["cal_verses"][name], old["test_passages"],
                                            [r[2+i] for r in bank], device))
        _, j, mag = geometry[1]
        scores = steering(model, samples, geometry[0][1], j, n, labels, mag * 0.1, perms, device, forms)
        error = max(abs(v["mapped"] - previous["routes"]["fi"]["steering"]["concepts"][w]["mapped"])
                    for w, v in scores["concepts"].items())
        if error > 0.001:
            raise RuntimeError(f"Original exact-form scores failed to reproduce: max error {error}")
        report[step] = dict(max_exact_replay_error=error, steering=scores)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/neural-20261204-131040-952198")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "results/saved_family_scores.json")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)
    report = rescore(args.run, args.data, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(args.out)
