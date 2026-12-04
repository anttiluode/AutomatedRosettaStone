"""Train three small causal LMs, then compare their states and intervene inside them."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rosetta.neural import Corpus, Predictor, bible, train_steps, validation


def concepts(en, fi, extra=None):
    """Fixed human anchors and disjoint, predeclared test families; never infer labels from test verses."""
    bank = []
    used = [set(), set()]
    lines = Path(__file__).with_name("neural_concepts.tsv").read_text(encoding="utf-8").splitlines()
    if extra is not None:
        lines.extend(extra.read_text(encoding="utf-8").splitlines())
    for line in lines:
        if not line or line.startswith("#"):
            continue
        role, eng, fin = line.split("\t")
        forms = []
        for corpus, words, seen in zip((en, fi), (eng, fin), used):
            names = words.split()
            if seen.intersection(names):
                raise ValueError(f"Overlapping concept forms: {names}")
            seen.update(names)
            forms.append([corpus.index[w] for w in names if w in corpus.index])
        if all(forms):
            bank.append((role, eng.split()[0], *forms))
    return sorted(bank, key=lambda row: row[0])  # anchors, then tested families


def shared_sample(en, fi, split, limit, min_length, seed):
    keys = sorted(k for k in en.rows[split].keys() & fi.rows[split].keys()
                  if min(len(en.rows[split][k]), len(fi.rows[split][k])) >= min_length)
    rng = np.random.default_rng(seed)
    if len(keys) < 3:
        raise ValueError(f"Too few matching {split} verses")
    return [keys[i] for i in rng.permutation(len(keys))[:limit]]


def hidden_and_lens(model, corpus, cal_keys, test_keys, families, device):
    # Same eight observed words in length, independently tokenized in each language.
    # No final punctuation, EOS token or padding position in this comparison.
    def prefixes(keys, split):
        return torch.tensor([corpus.prefix(corpus.rows[split][k], 8)[0][:9] for k in keys], device=device)

    with torch.no_grad():
        state = model.middle(prefixes(test_keys, "test"))[:, -1]
        state = F.normalize(state - state.mean(0), dim=-1)
        gram = (state @ state.T).cpu().numpy()
        h = model.middle(prefixes(cal_keys, "cal")).detach()
    # Each example is independent. A sum of outputs gives per-example gradients
    # in a single backward pass; then average across calibration contexts.
    h.requires_grad_()
    final = model.finish(h)[:, -1]
    jac = []
    for i in range(final.shape[1]):
        grad = torch.autograd.grad(final[:, i].sum(), h, retain_graph=i + 1 < final.shape[1])[0]
        jac.append(grad[:, -1].mean(0))
    with torch.no_grad():
        readout = torch.stack([model.output.weight[ids].mean(0) for ids in families])
        directions = F.normalize(readout @ torch.stack(jac), dim=1)
    return gram, directions.cpu().numpy().astype(np.float64), float(h[:, -1].detach().norm(dim=1).median())


def passage_scores(a, b, permutations):
    tri = np.triu_indices(len(a), 1)
    x = a[tri]
    score = float(spearmanr(x, b[tri]).statistic)
    null = [float(spearmanr(x, b[np.ix_(p, p)][tri]).statistic) for p in permutations]
    return contrast(score, null)


def contrast(score, null):
    return dict(observed=score, shuffled_mean=float(np.mean(null)),
                p_one_sided=(1 + sum(bool(v >= score) for v in null)) / (1 + len(null)),
                shuffled=[float(v) for v in null])


def rotation(a, b):
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return u @ vt


def test_examples(corpus, forms, cap, seed):
    lookup = {token: i for i, ids in enumerate(forms) for token in ids}
    groups = [[] for _ in forms]
    for key, tokens in corpus.rows["test"].items():
        for end, token in enumerate(tokens):
            if end >= 2 and token in lookup:
                groups[lookup[token]].append((key, end))
    rng = np.random.default_rng(seed)
    samples = []
    for i, group in enumerate(groups):
        used = set()
        for j in rng.permutation(len(group)):
            key, end = group[j]
            if key in used:
                continue
            used.add(key)
            tokens = corpus.rows["test"][key]
            x, pos = corpus.prefix(tokens, end)
            samples.append((i, x, pos, tokens[end]))
            if len(used) == cap:
                break
    return samples


@torch.no_grad()
def intervention(model, samples, pushes, amplitude, device, forms=None):
    """Actual change in log P(observed next surface form) from patching the last input slot."""
    direction = torch.tensor(np.stack(pushes), device=device, dtype=torch.float32)
    result = []
    for first in range(0, len(samples), 32):
        group, x, pos, target = zip(*samples[first:first + 32])
        x = torch.tensor(x, device=device)
        pos = torch.tensor(pos, device=device)
        rows = torch.arange(len(pos), device=device)
        target = torch.tensor(target, device=device)
        group = torch.tensor(group, device=device)
        if forms is not None:
            family_ids = [torch.tensor(forms[i], device=device) for i in group.tolist()]
            members = torch.nn.utils.rnn.pad_sequence(family_ids, batch_first=True, padding_value=-1)
        h = model.middle(x)
        def read(state):
            logits = model.output(model.finish(state)[rows, pos])
            logp = logits.log_softmax(-1)
            exact = logp[rows, target]
            if forms is None:
                return exact
            family = logp.gather(1, members.clamp_min(0)).masked_fill(members < 0, -torch.inf)
            return torch.stack((exact, family.logsumexp(1)), dim=-1)
        baseline = read(h)
        effects = []
        for d in direction:
            changed = h.clone()
            changed[rows, pos] += amplitude * d[group]
            effects.append((read(changed) - baseline).cpu().numpy())
        result.append(np.stack(effects))
    return np.concatenate(result, axis=1)


def steering(model, samples, a, b, n_anchor, labels, scale, permutations, device, forms=None):
    src = a[n_anchor:]
    native = b[n_anchor:]
    fit = src @ rotation(a[:n_anchor], b[:n_anchor])
    pushes = [fit, native, np.roll(fit, 1, axis=0)]
    pushes.extend(src @ rotation(a[:n_anchor], b[:n_anchor][p]) for p in permutations)
    # Direct geometric readout: can each mapped direction pick its own Finnish
    # (or English control) family out of the entire held-out concept bank?
    similarities = fit @ native.T
    ranks = 1 + (similarities > similarities.diagonal()[:, None]).sum(axis=1)
    cosine = contrast(float(np.mean(similarities.diagonal())),
                      [float((d * native).sum(1).mean()) for d in pushes[3:]])
    effects = intervention(model, samples, pushes, scale, device, forms)
    group = np.array([s[0] for s in samples])

    def summary(changes):
        by_word = {}
        means = []
        for i, name in enumerate(labels):
            mask = group == i
            if mask.any():
                scores = changes[:, mask].mean(axis=1).astype(float)
                means.append(scores)
                by_word[name] = dict(n=int(mask.sum()), mapped=scores[0], native=scores[1],
                                     wrong_concept=scores[2], shuffled_mean=float(scores[3:].mean()))
        avg = np.stack(means).mean(0)
        return dict(logp_gain=contrast(avg[0], avg[3:]), native=avg[1], wrong_concept=avg[2],
                    concepts=by_word)

    result = summary(effects if forms is None else effects[:, :, 0])
    if forms is not None:
        result["family"] = summary(effects[:, :, 1])
        result["form_given_family"] = summary(effects[:, :, 0] - effects[:, :, 1])
    return dict(**result, j_cosine=cosine, j_ranks=dict(zip(labels, ranks.tolist())),
                j_candidates=len(labels), patch_norm=scale)



def save_report(out, report):
    target = out / "results.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(target)
    lines = ["# Independent English and Finnish predictors", "",
             "State similarity is Spearman correlation between matched passage geometries. "
             "Steering is macro-average change in log probability of the observed next form (nats).",
             "", "| Step | Route | Target known-word loss | State correlation / shuffled | "
             "J cosine / shuffled | Steering / shuffled | Wrong concept | Native | Water / shuffled (n) |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in report["checkpoints"]:
        for name, scores in entry["routes"].items():
            state, steer = scores["state"], scores["steering"]
            effect = steer["logp_gain"]
            water = steer["concepts"].get("water")
            w = f"{water['mapped']:.4f} / {water['shuffled_mean']:.4f} ({water['n']})" if water else "unscored"
            lines.append(f"| {entry['step']} | en → {name} | {entry['validation'][name]['known_nll']:.3f} | "
                         f"{state['observed']:.3f} / {state['shuffled_mean']:.3f} | "
                         f"{steer['j_cosine']['observed']:.3f} / {steer['j_cosine']['shuffled_mean']:.3f} | "
                         f"{effect['observed']:.4f} / {effect['shuffled_mean']:.4f} | "
                         f"{steer['wrong_concept']:.4f} | {steer['native']:.4f} | {w} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, help="new output directory")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 400, 1200, 2400])
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--shuffles", type=int, default=39)
    parser.add_argument("--contexts", type=int, default=192, help="held-out passage count")
    parser.add_argument("--per-word", type=int, default=16, help="distinct test verses per concept")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    steps = sorted(set([0] + args.steps))
    if min(steps) < 0 or args.width < 4 or args.width % 4 or args.contexts < 3 or min(
            args.shuffles, args.per_word, args.batch) < 1:
        parser.error("Use nonnegative steps, a width divisible by four, >=3 contexts and positive sample sizes.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.mha.set_fastpath_enabled(False)  # same masked path in training and patched eval
    out = args.out or ROOT / "runs" / ("neural-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}\nDevice: {args.device}", flush=True)
    length = 32
    en, fi = [Corpus(bible(args.data, lang), args.vocab, length) for lang in ("English", "Finnish")]
    corpora = {"en": en, "fi": fi, "en2": en}
    cal = {}
    for i, (name, corpus) in enumerate(corpora.items()):
        eligible = sorted(k for k, words in corpus.rows["cal"].items() if len(words) >= 8)
        if len(eligible) < 32:
            raise ValueError(f"{name} needs at least 32 eligible calibration verses")
        cal[name] = np.random.default_rng(411 + i).choice(eligible, 32, replace=False).tolist()
    test = shared_sample(en, fi, "test", args.contexts, 8, 42)
    bank = concepts(en, fi)
    n = sum(row[0] == "anchor" for row in bank)
    labels = [r[1] for r in bank[n:]]
    if n < args.width or len(labels) < 2 or "water" not in labels:
        raise ValueError(f"Need at least width anchor pairs and held-out water; found {n} pairs, {labels}")
    families = {name: [r[3 if name == "fi" else 2] for r in bank] for name in corpora}
    examples = {k: test_examples(corpora[k], families[k][n:], args.per_word, 43) for k in ("fi", "en2")}
    for k, cases in examples.items():
        if not any(item[0] == labels.index("water") for item in cases):
            raise ValueError(f"No held-out water contexts for {k}")
    seeds = {"en": 101, "fi": 202, "en2": 303}
    models, optimizers, rngs = {}, {}, {}
    for k, corpus in corpora.items():
        torch.manual_seed(seeds[k])
        models[k] = Predictor(len(corpus.words), args.width, length).to(args.device)
        optimizers[k] = torch.optim.AdamW(models[k].parameters(), lr=0.001)
        rngs[k] = np.random.default_rng(seeds[k])
    perm_rng = np.random.default_rng(44)
    anchor_perms = [perm_rng.permutation(n) for _ in range(args.shuffles)]
    passage_perms = [perm_rng.permutation(len(test)) for _ in range(args.shuffles)]
    report = dict(settings={**vars(args), "out": str(out), "data": str(args.data)}, seeds=seeds,
                  torch_version=str(torch.__version__), cal_verses=cal, test_passages=test,
                  anchor_words=[r[1] for r in bank[:n]], test_families=labels, checkpoints=[])
    print(f"{n} anchors, {len(labels)} held-out families, {len(test)} matched passages", flush=True)
    previous = 0
    for step in steps:
        entry = dict(step=step, validation={}, routes={})
        geom = {}
        for k, model in models.items():
            started = time.monotonic()
            train_steps(model, optimizers[k], corpora[k], rngs[k], args.device, step - previous, args.batch)
            model.eval()
            entry["validation"][k] = validation(model, corpora[k], test, args.device)
            geom[k] = hidden_and_lens(model, corpora[k], cal[k], test, families[k], args.device)
            torch.save(dict(weights=model.state_dict(), words=corpora[k].words, width=args.width,
                            length=length, step=step, seed=seeds[k]), out / f"{k}-{step}.pt")
            print(f"step {step} {k}: known-word loss {entry['validation'][k]['known_nll']:.3f} "
                  f"({time.monotonic() - started:.1f}s)", flush=True)
        for k in ("fi", "en2"):
            g, j, magnitude = geom[k]
            state = passage_scores(geom["en"][0], g, passage_perms)
            steer = steering(models[k], examples[k], geom["en"][1], j, n, labels, magnitude * 0.1,
                             anchor_perms, args.device)
            entry["routes"][k] = dict(state=state, steering=steer)
            gain = steer["logp_gain"]
            print(f"  en->{k}: state {state['observed']:.3f}, steering {gain['observed']:+.4f} "
                  f"vs shuffled {gain['shuffled_mean']:+.4f} nats", flush=True)
        report["checkpoints"].append(entry)
        save_report(out, report)
        previous = step
    print(f"Report: {out / 'results.md'}", flush=True)


if __name__ == "__main__":
    main()
