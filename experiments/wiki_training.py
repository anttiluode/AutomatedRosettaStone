"""Paired training arm. Imported by wiki_comparison.py."""
import hashlib
import json

import torch
from torch.nn import functional as F

from rosetta.neural import Predictor


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def train(out, corpus, windows, lang, arm, seed, checkpoints, device):
    dest = out / f"{arm}-{lang}-{seed}"
    dest.mkdir(exist_ok=True)
    rng_seed = 1000 * seed + (101 if lang == "en" else 202)
    torch.manual_seed(rng_seed)
    model = Predictor(len(corpus.words), 64, corpus.length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    manifest = dict(seed=rng_seed, width=64, words=len(corpus.words),
                    vocab_sha=hashlib.sha256("\n".join(corpus.words).encode()).hexdigest(),
                    schedule_sha=hashlib.sha256(windows.tobytes()).hexdigest(),
                    checkpoints=checkpoints)
    mp = dest / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError(f"Existing training settings differ in {dest}")
    write_json(mp, manifest)
    done = [s for s in checkpoints if (dest / f"{s}.pt").exists()]
    start = max(done, default=0)
    if start == checkpoints[-1] and done:
        return
    if done:
        ck = torch.load(dest / f"{start}.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["weights"])
        optimizer.load_state_dict(ck["optimizer"])
    def save(step):
        tmp = dest / f"{step}.tmp"
        torch.save(dict(weights=model.state_dict(), optimizer=optimizer.state_dict()), tmp)
        tmp.replace(dest / f"{step}.pt")
    if not done:
        save(0)
    for i in range(start, checkpoints[-1]):
        seq = torch.from_numpy(windows[i]).to(device=device, dtype=torch.long)
        pred = model.output(model.finish(model.middle(seq[:, :-1])))
        loss = F.cross_entropy(pred.flatten(0, 1), seq[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if i+1 in checkpoints:
            save(i+1)
        if (i+1) % 400 == 0 or i+1 in checkpoints:
            print(f"{arm} {lang} seed {seed}: {i+1} updates", flush=True)
