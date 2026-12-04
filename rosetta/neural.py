"""Small causal LM and independent monolingual training data for the neural experiment."""
import hashlib
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rosetta.corpus import load_verses


PAD, BOS, UNK = 0, 1, 2


def bible(data, language):
    path = data / f"{language}.xml"
    if not path.exists():
        # Keep our writes separate from any simultaneous world_anchors.py download.
        path = data / "neural-input" / path.name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/{language}.xml"
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                tmp = Path(handle.name)
            try:
                urlretrieve(url, tmp)
                load_verses(tmp)  # Verify the download before caching it.
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return load_verses(path)


def split_name(verse):
    chapter = verse.rsplit(".", 1)[0]
    bucket = int(hashlib.sha256(chapter.encode()).hexdigest()[:8], 16) % 100
    return "test" if bucket < 10 else "cal" if bucket < 18 else "train"


class Corpus:
    def __init__(self, verses, vocab_size, length):
        self.length = length
        splits = {key: split_name(key) for key in verses}
        counts = Counter(w for key, words in verses.items() if splits[key] == "train" for w in words)
        self.words = ["<pad>", "<bos>", "<unk>"] + [w for w, _ in counts.most_common(vocab_size - 3)]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.rows = {split: {} for split in ("train", "cal", "test")}
        chunks = []
        for key in sorted(verses):
            tokens = [self.index.get(w, UNK) for w in verses[key]]
            split = splits[key]
            self.rows[split][key] = tokens
            if split == "train":
                seq = [BOS] + tokens
                for off in range(0, len(tokens), length):
                    chunk = seq[off:off + length + 1]
                    chunks.append(chunk + [PAD] * (length + 1 - len(chunk)))
        self.chunks = torch.tensor(chunks, dtype=torch.long)

    def prefix(self, tokens, end):
        """Right-padded context ending immediately BEFORE tokens[end]."""
        seq = ([BOS] + tokens[:end])[-self.length:]
        return seq + [PAD] * (self.length - len(seq)), len(seq) - 1


class Predictor(nn.Module):
    def __init__(self, vocab, width, length):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(length, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, 4, 3 * width, dropout=0.0, activation="gelu",
                                       norm_first=True, batch_first=True)
            for _ in range(4)
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab, bias=False)
        self.register_buffer("future", torch.ones(length, length, dtype=torch.bool).triu(1))

    def stack(self, h, start, stop):
        n = h.shape[1]
        for i in range(start, stop):
            h = self.blocks[i](h, src_mask=self.future[:n, :n], is_causal=True)
        return h

    def middle(self, x):
        h = self.token(x) + self.position(torch.arange(x.shape[1], device=x.device))
        return self.stack(h, 0, 2)

    def finish(self, h):
        return self.norm(self.stack(h, 2, 4))


def train_steps(model, optimizer, corpus, rng, device, steps, batch_size):
    model.train()
    for _ in range(steps):
        ids = rng.integers(len(corpus.chunks), size=batch_size)
        seq = corpus.chunks[ids].to(device)
        logits = model.output(model.finish(model.middle(seq[:, :-1])))
        loss = F.cross_entropy(logits.flatten(0, 1), seq[:, 1:].reshape(-1), ignore_index=PAD)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def validation(model, corpus, ids, device):
    # Score the first window of every selected verse. Include OOV coverage explicitly.
    total = known_loss = 0.0
    count = known = 0
    for start in range(0, len(ids), 24):
        seqs = [[BOS] + corpus.rows["test"][k][:corpus.length] for k in ids[start:start + 24]]
        seq = nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs], batch_first=True).to(device)
        target = seq[:, 1:]
        pred = model.output(model.finish(model.middle(seq[:, :-1])))
        losses = F.cross_entropy(pred.transpose(1, 2), target, reduction="none", ignore_index=PAD)
        mask = target > UNK
        total += losses.sum().item()
        known_loss += losses[mask].sum().item()
        count += (target != PAD).sum().item()
        known += mask.sum().item()
    return dict(nll=total / count, known_nll=known_loss / max(known, 1),
                known_fraction=known / count, tokens=count)
