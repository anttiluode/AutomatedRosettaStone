"""The world as the third side: anchors chosen by pictures, not by translation.

Each language's caption words get a VISUAL vector: the mean (centred) image embedding of the
images that the word was used to describe in that language. The image model (DINOv2 by
default) never saw text, and the captions were written independently per language, so
nobody translated anything. Two words in two languages that were used for the same kind of
picture end up close in the image space. Mutual nearest neighbours there become anchors.
"""
import json
import re
from collections import defaultdict

import numpy as np

from .align import csls, mutual_pairs

WORD = re.compile(r"^[^\W\d_]+$", re.UNICODE)


def load_xm3600_captions(path, langs):
    """{lang: {image_key: [token lists]}} from captions.jsonl (tokenized/lowercase field)."""
    out = {L: defaultdict(list) for L in langs}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            key = rec["image/key"]
            for L in langs:
                block = rec.get(L)
                if not block:
                    continue
                caps = block.get("caption/tokenized/lowercase") or [c.lower() for c in block.get("caption", [])]
                for c in caps:
                    toks = [t for t in c.split() if WORD.match(t)]
                    if toks:
                        out[L][key].append(toks)
    return out


def visual_word_vectors(captions, keys, feats, min_images=3, max_frac=0.2):
    """captions: {image_key: [token lists]} for one language; keys/feats: image ids and features.

    Returns (words, V) with V rows unit-norm. A word's vector is the mean of the centred,
    unit-norm features of the images it describes. Words used for more than `max_frac` of all
    captioned images ('a', 'the', 'ja') pick out no picture, so they are dropped. This rule looks
    only at picture counts, never at what the word is.
    """
    F = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    F = F - F.mean(0, keepdims=True)
    row = {k: i for i, k in enumerate(keys)}
    imgs = defaultdict(set)
    for key, caps in captions.items():
        i = row.get(key)
        if i is None:
            continue
        for toks in caps:
            for t in toks:
                imgs[t].add(i)
    n_captioned = max(1, sum(1 for k in captions if k in row))
    words = sorted((w for w, s in imgs.items() if min_images <= len(s) <= max_frac * n_captioned),
                   key=lambda w: -len(imgs[w]))
    V = np.stack([F[sorted(imgs[w])].mean(0) for w in words]) if words else np.zeros((0, F.shape[1]))
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    counts = {w: len(imgs[w]) for w in words}
    return words, V, counts


def visual_dictionary(words_a, Va, words_b, Vb, k=10):
    """Mutual CSLS nearest neighbours in image space, with their scores (highest first)."""
    S = csls(Va @ Vb.T, k=min(k, max(1, min(len(words_a), len(words_b)) - 1)))
    pairs = mutual_pairs(S)
    scored = sorted(((float(S[i, j]), words_a[i], words_b[j]) for i, j in pairs), reverse=True)
    return scored


def anchors_in_vocab(scored, src_index, tgt_index, K, skip=()):
    """Keep visual pairs whose words both exist in the text embeddings; top K by score."""
    out = []
    for sc, a, b in scored:
        if a in src_index and b in tgt_index and a not in skip:
            out.append((a, b, sc))
        if len(out) >= K:
            break
    return out
