"""Reproducible, unpaired Wikipedia sample and fixed-budget next-token windows."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq

from rosetta.corpus import TOKEN
from rosetta.neural import BOS, UNK

REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SHARDS = {"en": ("00041", 420296449), "fi": ("00003", 321879588)}


def wiki_sample(data, lang, words):
    shard, size = SHARDS[lang]
    path = data / "wiki-study" / f"{lang}.parquet"
    if not path.exists() or path.stat().st_size != size:
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REV}/"
               f"20231101.{lang}/train-00000-of-{shard}.parquet?download=true")
        print(f"Downloading {lang} Wikipedia shard", flush=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            urlretrieve(url, tmp)
            if tmp.stat().st_size != size:
                raise IOError(f"Incomplete Wikipedia shard: {tmp}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    file = pq.ParquetFile(path)
    rng = np.random.default_rng(4110 if lang == "en" else 4111)
    groups = rng.permutation(file.num_row_groups)
    train, test = {}, {}
    counts = [0, 0]
    limits = [words, max(120_000, words // 12)]
    for group in groups:
        table = file.read_row_group(int(group), columns=["id", "text"]).to_pylist()
        for idx in rng.permutation(len(table)):
            row = table[idx]
            key = str(row["id"])
            part = int(int(hashlib.sha256((lang+":"+key).encode()).hexdigest()[:8], 16) % 10 == 0)
            if counts[part] >= limits[part]:
                continue
            tokens = TOKEN.findall(row["text"].lower())[:min(2048, limits[part]-counts[part])]
            if len(tokens) < min(32, limits[part]-counts[part]):
                continue
            (test if part else train)[key] = tokens
            counts[part] += len(tokens)
            if counts == limits:
                return train, test
    raise ValueError(f"Wikipedia sample exhausted at {counts}; requested {limits}")


def pack(rows):
    # Documents stay intact in this stream. BOS marks a change of verse/article.
    return np.concatenate([np.asarray([BOS, *words], dtype=np.int32) for words in rows.values()])


def study_data(corpus, data, lang, wiki_words, steps, batch):
    train, test = wiki_sample(data, lang, wiki_words)
    def encode(rows):
        return {key: [corpus.index.get(w, UNK) for w in words] for key, words in rows.items()}
    encoded_test = encode(test)
    texts = [pack(corpus.rows["train"]), pack(encode(train))]
    # Fixed schedule for both arms and all seeds. Each sequence has 32 next-token targets.
    rng = np.random.default_rng(724 if lang == "en" else 725)
    starts = [rng.integers(len(text)-corpus.length, size=(steps, batch)) for text in texts]
    offsets = np.arange(corpus.length+1)
    bible_windows = texts[0][starts[0][:, :, None] + offsets]
    mixed_windows = bible_windows.copy()
    # Replace exactly half the windows in each update. Prefix draws are reused
    # across arms and the starts have no cross-language alignment.
    mixed_windows[:, ::2] = texts[1][starts[1][:, ::2, None] + offsets]
    return (bible_windows, mixed_windows), encoded_test, dict(
        train_words=sum(map(len, train.values())), test_words=sum(map(len, test.values())),
        train_articles=list(train), test_articles=list(test))
