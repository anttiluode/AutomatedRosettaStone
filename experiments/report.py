"""Print the README tables from results/results.json (so no number is typed by hand)."""
import json
import sys

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/results.json"))
pairs = [k for k in R if k.startswith("en-")]


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


print("### Band by band (each language's own variance ranking, 20 axes per band)\n")
print("Held-out P@1 / P@10, rotation fitted band-to-band on ~all other gold pairs.\n")
print("| band (axes) | " + " | ".join(p[3:] for p in pairs) + " |")
print("|---|" + "---|" * len(pairs))
for b in range(8):
    row = [f"{pct(R[p]['band']['bands'][b][0])} / {pct(R[p]['band']['bands'][b][1])}" for p in pairs]
    print(f"| {b} ({20 * b}–{20 * b + 19}) | " + " | ".join(row) + " |")
row = [f"{pct(R[p]['band']['mismatched_0_vs_4'][0])} / {pct(R[p]['band']['mismatched_0_vs_4'][1])}" for p in pairs]
print("| control: band 0 → band 4 | " + " | ".join(row) + " |")

print("\n### Low-pass and high-pass\n")
print("| keep | " + " | ".join(p[3:] for p in pairs) + " |")
print("|---|" + "---|" * len(pairs))
for k in ["10", "20", "40", "80", "160"]:
    row = [f"{pct(R[p]['band']['lowpass'][k][0])} / {pct(R[p]['band']['lowpass'][k][1])}" for p in pairs]
    print(f"| top {k} | " + " | ".join(row) + " |")
for k in ["20", "40", "80"]:
    row = [f"{pct(R[p]['band']['highpass'][k][0])} / {pct(R[p]['band']['highpass'][k][1])}" for p in pairs]
    print(f"| drop top {k} | " + " | ".join(row) + " |")

print("\n### Few anchors: rotation fitted in the top-20 band vs all 160 axes\n")
print("Mean of 3 random anchor draws. P@1 / P@10 / share of wrong rank-1 answers that are a translation of one of the source word's 10 neighbours.\n")
print("| anchors | fit in | " + " | ".join(p[3:] for p in pairs) + " |")
print("|---|---|" + "---|" * len(pairs))
for K in [20, 40, 80]:
    for k in [20, 160]:
        key = f"K{K}_k{k}"
        row = []
        for p in pairs:
            a = R[p]["anchors"][key]
            row.append(f"{pct(a[0])} / {pct(a[1])} / {pct(a[2])}")
        print(f"| {K} | {'top 20' if k == 20 else 'all 160'} | " + " | ".join(row) + " |")

print("\n### Name anchors only (20 spelling-similar mutual-best pairs, top-20 band)\n")
print("| pair | P@1 | P@10 | first names found |")
print("|---|---|---|---|")
for p in pairs:
    n = R[p]["names"]
    names = ", ".join(f"{s}/{t}" for s, t in n["names"][:8])
    print(f"| {p[3:]} | {pct(n['p1'])} | {pct(n['p10'])} | {names} |")

print("\n### Shared content vs no shared content (English OT embeddings)\n")
print("| Finnish side | band 0 | top 20 | top 160 | 40 anchors, top 20 | 40 anchors, all 160 | 80 anchors, top 20 | 80 anchors, all 160 |")
print("|---|---|---|---|---|---|---|---|")
for key, label in [("control_enOT-fiOT", "Old Testament (same content)"), ("control_enOT-fiNT", "New Testament (different content)")]:
    r = R[key]
    b = r["band"]
    a = r["anchors"]
    cells = [
        f"{pct(b['bands'][0][0])} / {pct(b['bands'][0][1])}",
        f"{pct(b['lowpass']['20'][0])} / {pct(b['lowpass']['20'][1])}",
        f"{pct(b['lowpass']['160'][0])} / {pct(b['lowpass']['160'][1])}",
    ] + [f"{pct(a[k][0])} / {pct(a[k][1])}" for k in ["K40_k20", "K40_k160", "K80_k20", "K80_k160"]]
    print(f"| {label} | " + " | ".join(cells) + " |")

import os  # noqa: E402

sc_path = os.path.join(os.path.dirname(sys.argv[1] if len(sys.argv) > 1 else "results/results.json"), "size_control.json")
if os.path.exists(sc_path):
    S = json.load(open(sc_path))
    print("\n### Size-matched content control (Finnish side = New Testament; 120 training pairs each)\n")
    print("| English side | band 0 | top 20 | top 40 | top 80 | top 160 | 40 anchors, top 20 | 40 anchors, all 160 | 80 anchors, top 20 | 80 anchors, all 160 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key, label in [("enNT-fiNT", "New Testament (same text)"), ("enOT-fiNT", "Old Testament (no shared text)")]:
        b, a = S[key]["band"], S[key]["anchors"]
        cells = [f"{pct(b['bands'][0][0])} / {pct(b['bands'][0][1])}"]
        cells += [f"{pct(b['lowpass'][k][0])} / {pct(b['lowpass'][k][1])}" for k in ["20", "40", "80", "160"]]
        cells += [f"{pct(a[k][0])} / {pct(a[k][1])}" for k in ["K40_k20", "K40_k160", "K80_k20", "K80_k160"]]
        print(f"| {label} | " + " | ".join(cells) + " |")
