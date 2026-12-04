"""Size-matched content control. The Finnish side is ALWAYS the New Testament (same size).
English side: New Testament (same content) vs Old Testament (different content).
If the collapse in run_all's control is about corpus size, both rows fail; if it is about
shared content, only the OT row fails.
Both rows fit their supervised rotations on the same number of pairs (120)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rosetta.corpus import Embedding, gold_dictionary, load_verses, select
from experiments.run_all import band_test, anchor_test

data = sys.argv[1] if len(sys.argv) > 1 else "data"
en = load_verses(os.path.join(data, "English.xml"))
fi = load_verses(os.path.join(data, "Finnish.xml"))
Fn = Embedding(select(fi, "nt"), n_words=2500)
out = {}
for part in ["nt", "ot"]:
    E = Embedding(select(en, part), n_words=2500)
    gold = gold_dictionary(en, fi, E.words, Fn.words)
    b = band_test(E.X, Fn.X, E.words, Fn.words, gold, max_train=120)
    a = anchor_test(E.X, Fn.X, E.words, Fn.words, gold, Ks=(40, 80))
    out[f"en{part.upper()}-fiNT"] = {"gold_entries": len(gold), "band": b, "anchors": a}
    print(part, len(gold), b["bands"][0], b["lowpass"][160], a, flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/size_control.json", "w"), indent=1)
