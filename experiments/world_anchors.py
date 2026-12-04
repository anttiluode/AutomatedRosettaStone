"""World anchors: let pictures choose the Rosetta anchors, then let the text geometry do the rest.

    python experiments/world_anchors.py                     # downloads everything on first run
    python experiments/world_anchors.py --langs fi          # just Finnish
    python experiments/world_anchors.py --model google/vit-base-patch16-224   # a label-trained eye instead

What it does, per target language L (English is always the source):
  1. Bible embeddings for English and L, each from its own text only (as in run_all.py).
  2. Crossmodal-3600: 3600 photos, captioned INDEPENDENTLY in each language (nobody translated).
     Every photo goes through an image model that never saw text (DINOv2 by default).
  3. Each caption word gets a visual vector = mean of the photos it was used for.
     English and L words that are mutual nearest neighbours in that picture space = anchors.
  4. Those anchors pin the top-20 variance band of the Bible geometry (rosetta/anchored.py),
     which then translates the rest of the vocabulary.
  5. Graded against the verse-alignment gold dictionary, which is used for nothing else.
     Compared with the same number of anchors drawn at random from the gold dictionary itself.
  6. Finnish only: the same with English Old Testament vs Finnish New Testament (no shared text),
     where random anchors failed in size_control.py. Can the world rescue it?

Outputs: results/world_anchors.json and results/world_anchors.md
Needs: torch, transformers, pillow (+ numpy scipy pot). GPU optional but ~10x faster.
"""
import argparse
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rosetta.align import evaluate  # noqa: E402
from rosetta.anchored import pipeline  # noqa: E402
from rosetta.corpus import Embedding, gold_dictionary, load_verses, select  # noqa: E402
from rosetta.world import anchors_in_vocab, load_xm3600_captions, visual_dictionary, visual_word_vectors  # noqa: E402

BIBLE_URL = "https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/{}.xml"
CAPTIONS_URL = "https://google.github.io/crossmodal-3600/web-data/captions.zip"
IMAGES_URL = "https://open-images-dataset.s3.amazonaws.com/crossmodal-3600/images.tgz"
LANG_NAMES = {"fi": "Finnish", "de": "German", "hu": "Hungarian", "vi": "Vietnamese"}


def log(msg, t0=time.time()):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done - last > 50 << 20:
                last = done
                log(f"  {done >> 20} MB" + (f" / {total >> 20} MB" if total else ""))
    tmp.replace(dest)
    return dest


def ensure_bible(data_dir, names):
    for n in ["English"] + names:
        download(BIBLE_URL.format(n), Path(data_dir) / f"{n}.xml")


def ensure_xm3600(xm_dir):
    xm = Path(xm_dir)
    cap = xm / "captions.jsonl"
    if not cap.exists():
        z = download(CAPTIONS_URL, xm / "captions.zip")
        with zipfile.ZipFile(z) as zf:
            member = next(m for m in zf.namelist() if m.endswith("captions.jsonl"))
            with zf.open(member) as src, open(cap, "wb") as dst:
                dst.write(src.read())
    img_dir = xm / "images"
    if not any(xm.rglob("*.jpg")):
        t = download(IMAGES_URL, xm / "images.tgz")
        log("extracting images.tgz")
        with tarfile.open(t) as tf:
            try:
                tf.extractall(xm, filter="data")
            except TypeError:  # Python < 3.12
                tf.extractall(xm)
    return cap, img_dir


def image_features(img_dir, cache, model_name, device, batch=32):
    cache = Path(cache)
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return list(d["keys"]), d["feats"]
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    files = sorted(Path(img_dir).rglob("*.jpg")) or sorted(Path(img_dir).parent.rglob("*.jpg"))
    log(f"embedding {len(files)} images with {model_name} on {device}")
    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    keys, feats = [], []
    with torch.no_grad():
        for s in range(0, len(files), batch):
            chunk = files[s : s + batch]
            ims = [Image.open(p).convert("RGB") for p in chunk]
            inp = proc(images=ims, return_tensors="pt").to(device)
            out = model(**inp)
            f = getattr(out, "pooler_output", None)
            if f is None:
                f = out.last_hidden_state[:, 0]
            feats.append(f.float().cpu().numpy())
            keys.extend(p.stem for p in chunk)
            if (s // batch) % 20 == 0:
                log(f"  {s + len(chunk)}/{len(files)}")
    feats = np.concatenate(feats)
    np.savez(cache, keys=np.array(keys), feats=feats)
    return keys, feats


def grade_pairs(pairs, gold):
    """pairs: [(src, tgt, ...)] -> (gradeable, correct)."""
    g = [p for p in pairs if p[0] in gold]
    return len(g), sum(1 for p in g if p[1] in gold[p[0]])


def run_condition(E, T, gold, anchors_words, k_list=(20, 160)):
    sidx, tidx = E.index, T.index
    ap = [(sidx[a], tidx[b]) for a, b in anchors_words]
    ev = {s: v for s, v in gold.items() if s not in {a for a, _ in anchors_words}}
    out = {}
    for k in k_list:
        W, _ = pipeline(E.X, T.X, ap, k=k)
        r = evaluate(E.X, T.X, W, E.words, T.words, ev)
        out[f"k{k}"] = (round(r["p1"], 3), round(r["p10"], 3), r["n"])
    return out


def random_gold_anchors(E, T, gold, K, draws=3, k_list=(20, 160)):
    items = [s for s in gold if s in E.index and any(t in T.index for t in gold[s])]
    res = {f"k{k}": [] for k in k_list}
    for d in range(draws):
        anc = random.Random(d).sample(items, min(K, len(items)))
        words = [(s, min((t for t in gold[s] if t in T.index), key=lambda t: T.index[t])) for s in anc]
        r = run_condition(E, T, gold, words, k_list)
        for key, v in r.items():
            res[key].append(v[:2])
    return {key: tuple(round(float(x), 3) for x in np.mean(v, 0)) for key, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--xm", default=str(ROOT / "data" / "xm3600"))
    ap.add_argument("--langs", default="fi,de,hu,vi")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--features", default=None, help="cached .npz with keys/feats (skips the image model)")
    ap.add_argument("--min-images", type=int, default=3)
    ap.add_argument("--max-frac", type=float, default=0.2, help="drop words used for more than this share of images")
    ap.add_argument("--Ks", default="20,40,80")
    ap.add_argument("--out", default=str(ROOT / "results" / "world_anchors"))
    args = ap.parse_args()

    langs = [L.strip() for L in args.langs.split(",") if L.strip()]
    Ks = [int(k) for k in args.Ks.split(",")]
    ensure_bible(args.data, [LANG_NAMES[L] for L in langs])
    cap_path, img_dir = ensure_xm3600(args.xm)

    device = args.device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    cache = args.features or str(Path(args.xm) / f"features_{args.model.replace('/', '_')}.npz")
    keys, feats = image_features(img_dir, cache, args.model, device)
    log(f"image features {feats.shape}")

    caps = load_xm3600_captions(cap_path, ["en"] + langs)
    en_vw, en_V, en_cnt = visual_word_vectors(caps["en"], keys, feats, args.min_images, args.max_frac)
    log(f"English caption words with >= {args.min_images} images: {len(en_vw)}")

    en_bible = load_verses(str(Path(args.data) / "English.xml"))
    E = Embedding(en_bible)
    results = {"model": args.model, "min_images": args.min_images, "langs": {}}
    md = [f"# World anchors ({args.model})\n"]

    for L in langs:
        name = LANG_NAMES[L]
        log(f"English -> {name}")
        tv = load_verses(str(Path(args.data) / f"{name}.xml"))
        T = Embedding(tv)
        gold = gold_dictionary(en_bible, tv, E.words, T.words)
        L_vw, L_V, _ = visual_word_vectors(caps[L], keys, feats, args.min_images, args.max_frac)
        scored = visual_dictionary(en_vw, en_V, L_vw, L_V)
        g_all, c_all = grade_pairs([(a, b) for _, a, b in scored], gold)
        r = {
            "caption_words": len(L_vw),
            "visual_pairs": len(scored),
            "visual_pairs_gradeable": g_all,
            "visual_pairs_correct": c_all,
            "top_visual_pairs": [(a, b, round(s, 3)) for s, a, b in scored[:40]],
            "anchors": {},
        }
        md.append(f"\n## English → {name}\n")
        md.append(f"Caption words: {len(L_vw)}; mutual visual pairs: {len(scored)}; "
                  f"graded by the Bible dictionary: {c_all}/{g_all} correct.\n")
        md.append("Top visual pairs: " + ", ".join(f"{a}/{b}" for s, a, b in scored[:30]) + "\n")
        md.append("| anchors | source | anchor precision (graded) | top-20 band P@1 / P@10 | all 160 P@1 / P@10 |")
        md.append("|---|---|---|---|---|")
        for K in Ks:
            va = anchors_in_vocab(scored, E.index, T.index, K)
            words = [(a, b) for a, b, _ in va]
            gk, ck = grade_pairs(words, gold)
            vis = run_condition(E, T, gold, words) if len(words) >= 5 else None
            rnd = random_gold_anchors(E, T, gold, len(words) or K)
            r["anchors"][K] = {"n_visual": len(words), "visual_anchor_graded": [ck, gk],
                               "visual": vis, "random_gold_same_n": rnd, "anchor_words": words}
            if vis:
                md.append(f"| {len(words)} | pictures | {ck}/{gk} | {100*vis['k20'][0]:.1f} / {100*vis['k20'][1]:.1f} | "
                          f"{100*vis['k160'][0]:.1f} / {100*vis['k160'][1]:.1f} |")
            md.append(f"| {len(words) or K} | random gold (3 draws) | all correct | {100*rnd['k20'][0]:.1f} / {100*rnd['k20'][1]:.1f} | "
                      f"{100*rnd['k160'][0]:.1f} / {100*rnd['k160'][1]:.1f} |")
            log(f"  K={K}: visual {vis}  random {rnd}  anchors graded {ck}/{gk}")

        if L == "fi":
            log("  no-shared-text condition: English OT vs Finnish NT")
            Eo = Embedding(select(en_bible, "ot"), n_words=2500)
            Fn = Embedding(select(tv, "nt"), n_words=2500)
            gold2 = gold_dictionary(en_bible, tv, Eo.words, Fn.words)
            r["no_shared_text"] = {}
            md.append("\nNo shared text (English Old Testament vs Finnish New Testament):\n")
            md.append("| anchors | source | anchor precision (graded) | top-20 band P@1 / P@10 | all 160 P@1 / P@10 |")
            md.append("|---|---|---|---|---|")
            for K in Ks:
                va = anchors_in_vocab(scored, Eo.index, Fn.index, K)
                words = [(a, b) for a, b, _ in va]
                gk, ck = grade_pairs(words, gold2)
                vis = run_condition(Eo, Fn, gold2, words) if len(words) >= 5 else None
                rnd = random_gold_anchors(Eo, Fn, gold2, len(words) or K)
                r["no_shared_text"][K] = {"n_visual": len(words), "visual_anchor_graded": [ck, gk],
                                          "visual": vis, "random_gold_same_n": rnd, "anchor_words": words}
                if vis:
                    md.append(f"| {len(words)} | pictures | {ck}/{gk} | {100*vis['k20'][0]:.1f} / {100*vis['k20'][1]:.1f} | "
                              f"{100*vis['k160'][0]:.1f} / {100*vis['k160'][1]:.1f} |")
                md.append(f"| {len(words) or K} | random gold (3 draws) | all correct | {100*rnd['k20'][0]:.1f} / {100*rnd['k20'][1]:.1f} | "
                          f"{100*rnd['k160'][0]:.1f} / {100*rnd['k160'][1]:.1f} |")
                log(f"  no-shared K={K}: visual {vis}  random {rnd}  anchors graded {ck}/{gk}")
        results["langs"][L] = r

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    with open(str(out) + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log(f"wrote {out}.json and {out}.md")
    print("\n".join(md))


if __name__ == "__main__":
    main()
