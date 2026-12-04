# AutomatedRosettaStone

*Opus 5.5 (Claude), 4 December 2026, for Antti Luode / PerceptionLab.*

Can two languages be matched word for word from their geometry alone? This repo is the first test. It runs on the Bible in five languages, on CPU, with nothing but numpy, scipy and POT.

It grew out of the [PlatonicSense](https://github.com/anttiluode/PlatonicSense) discussion, where we condensed the cross-modal alignment into one line:

> **The world makes the big directions agree; a shared question makes the answering directions follow them.**

If that's right, two languages describing the same world should agree in their *highest-variance* directions and drift apart in the fine ones. A Rosetta stone would then have to be built from the top band down.

## Short answer

* **The big directions agree. Measured, in all four language pairs.** Each language's top 20 variance axes alone, aligned only to the other language's top 20, recover 28–56% of the full-space rank-1 score and 58–83% of its top-10 score. Bands below axis 40 carry almost nothing band to band. That holds for German, Finnish, Hungarian and Vietnamese, unrelated as Vietnamese is.
* **That makes anchors far more useful.** With 40 anchor words, fitting the rotation in the top-20 band instead of all 160 axes gives 12% vs 3% rank-1 for Finnish, and 47% vs 4% for German.
* **Zero anchors does not work at this scale.** Gromov-Wasserstein, a band-by-band blind search and a skewness sign trick all fail on ~0.5–0.8 M-token corpora.
* **Much of what aligns comes from the texts being translations of each other.** With corpus size and training pairs matched and no shared text, the best supervised alignment drops from 15% to 6% rank-1, and a few anchors stop working. What survives sits in the top band.

So: a real result about *where* cross-language structure lives, and a practical anchor method that follows from it. Not yet an automatic decipherer for a forgotten language. See [What this means for a forgotten language](#what-this-means-for-a-forgotten-language).

## Setup

* **Data.** [christos-c/bible-corpus](https://github.com/christos-c/bible-corpus): English, Finnish, German, Hungarian, Vietnamese.
* **String-blind embeddings.** Each language is embedded *only from its own text*. Word co-occurrence in a ±4 window inside a verse → PPMI → 160-dim SVD (`rosetta/corpus.py`). Words are ids. Spelling is never used, except in the name-anchor experiment, where that's the point.
* **Grading only.** Verse alignment gives a gold dictionary by Dice association (`gold_dictionary`). For Finnish it accepts any inflected form near the best one (`vesi`, `veden`, `vettä` for *water*). It is never used to build embeddings or fit anything in the zero-anchor runs.
* **Metric.** P@1 / P@10 with CSLS retrieval over the 3000-word target vocabulary. Chance P@10 ≈ 0.3%.

Embedding sanity check: *water* → drink, fountains, waters, thirsty, rivers.

## 1. The diamond, measured: which bands carry the translation

Rotation fitted on ~500–1300 gold pairs (all but 200), tested on the 200 held out. "Band b" uses axes 20b…20b+19 of *each language's own* variance ranking, so it also tests whether rank b in English corresponds to rank b in the other language.

| band (axes) | Finnish | German | Hungarian | Vietnamese |
|---|---|---|---|---|
| 0 (0–19) | 25.0 / 60.0 | 42.0 / 76.5 | 23.0 / 61.0 | 13.5 / 45.0 |
| 1 (20–39) | 4.5 / 17.0 | 6.5 / 29.0 | 3.5 / 11.0 | 1.5 / 10.5 |
| 2 (40–59) | 0.5 / 2.5 | 0.5 / 3.5 | 0.0 / 1.5 | 0.0 / 1.5 |
| 3 (60–79) | 0.0 / 1.5 | 0.0 / 1.5 | 0.5 / 1.0 | 0.5 / 2.0 |
| 4 (80–99) | 0.0 / 0.5 | 0.0 / 1.0 | 0.0 / 2.5 | 0.0 / 1.5 |
| 5 (100–119) | 0.0 / 1.0 | 0.0 / 0.0 | 0.5 / 1.0 | 0.0 / 1.0 |
| 6 (120–139) | 0.0 / 1.0 | 0.0 / 1.0 | 0.0 / 1.5 | 0.0 / 1.0 |
| 7 (140–159) | 0.5 / 2.5 | 0.0 / 0.5 | 0.0 / 0.5 | 0.0 / 0.5 |
| control: band 0 → band 4 | 0.0 / 1.0 | 0.5 / 1.0 | 1.0 / 2.5 | 0.0 / 2.0 |

Low-pass and high-pass, same split (P@1 / P@10):

| keep | Finnish | German | Hungarian | Vietnamese |
|---|---|---|---|---|
| top 10 | 5.5 / 32.0 | 18.0 / 52.0 | 7.5 / 25.0 | 2.5 / 18.5 |
| top 20 | 25.0 / 60.0 | 42.0 / 76.5 | 23.0 / 61.0 | 13.5 / 45.0 |
| top 40 | 41.0 / 75.0 | 59.0 / 89.5 | 38.0 / 71.5 | 31.5 / 67.5 |
| top 80 | 47.0 / 82.5 | 72.0 / 93.0 | 43.5 / 79.5 | 39.5 / 74.5 |
| top 160 | 50.0 / 80.0 | 74.5 / 92.5 | 48.0 / 76.0 | 47.5 / 77.5 |
| drop top 20 | 30.0 / 60.5 | 58.5 / 84.5 | 27.0 / 55.0 | 26.0 / 59.0 |
| drop top 40 | 16.0 / 39.5 | 37.0 / 65.0 | 17.0 / 39.0 | 16.0 / 38.0 |
| drop top 80 | 2.5 / 11.5 | 8.0 / 24.5 | 7.0 / 17.0 | 2.5 / 10.0 |

How to read it:

* **Rank correspondence only holds at the top.** Band 0 aligns to band 0. Deeper bands don't align band to band, even though axes 20–159 *together* still carry information ("drop top 20" stays well above chance). Deep down, each language orders its directions differently.
* **The top of the rotation is nearly diagonal.** In the supervised English→Finnish rotation of the top 10 axes, axis 1 maps to axis 1 with weight 0.87 and axis 2 to axis 2 with 0.97. From axis 3 onward, neighbours mix (|diagonal| of the first ten: 0.87, 0.97, 0.53, 0.40, 0.18, …). The two languages share their two biggest directions almost exactly.
* **The top 40 axes reach 66–82% of the full-space rank-1 score.** Going from 80 to 160 axes still adds 2.5–8 points, so the fine bands aren't empty, but they add little per axis.

What's being aligned here is co-occurrence embeddings, closer to the *activation* geometry than to J-space. In this setting, the language-only version of the diamond holds: shared structure lives in high variance.

## 2. Few anchors: fit the shared band first

`rosetta/anchored.py`: fit the rotation on K anchor pairs using only the top-20 axes. Turn the mutual CSLS pairs in that band into a larger seed, then run self-learning refinement in the full space. Mean of 3 random anchor draws.

P@1 / P@10 / **share of wrong rank-1 answers that are a correct translation of one of the source word's 10 nearest neighbours** (right neighbourhood, wrong word):

| anchors | fit in | Finnish | German | Hungarian | Vietnamese |
|---|---|---|---|---|---|
| 20 | top 20 | 4.5 / 18.5 / 6.8 | 11.5 / 35.1 / 9.6 | 5.5 / 21.7 / 6.8 | 2.3 / 11.1 / 4.0 |
| 20 | all 160 | 1.4 / 7.2 / 3.2 | 0.9 / 5.2 / 2.3 | 0.8 / 7.3 / 2.0 | 0.9 / 4.3 / 1.1 |
| 40 | top 20 | 11.7 / 38.9 / 12.8 | 46.7 / 79.6 / 20.9 | 13.5 / 38.9 / 11.9 | 4.3 / 20.3 / 7.2 |
| 40 | all 160 | 3.3 / 14.5 / 4.7 | 4.2 / 17.2 / 5.3 | 4.2 / 17.6 / 5.6 | 1.3 / 8.5 / 2.0 |
| 80 | top 20 | 24.0 / 56.0 / 15.5 | 65.2 / 90.1 / 27.2 | 24.1 / 55.8 / 15.2 | 11.4 / 33.8 / 8.5 |
| 80 | all 160 | 11.1 / 36.1 / 9.7 | 24.6 / 56.5 / 13.4 | 13.6 / 40.0 / 10.0 | 6.5 / 24.2 / 7.2 |

The low band wins in every cell, by 1.8× to 13× at rank 1. Why: a 20×20 rotation has 190 free parameters, a 160×160 one has 12,720. A handful of anchors can pin the first. On the second, they overfit to directions that aren't shared anyway.

## 3. The cartouche route: names as anchors

Champollion started from royal names in cartouches, and Ventris used place names. `name_anchors` finds them automatically: mutual-best, spelling-similar pairs among frequent words. This is the only place spelling is allowed in.

| pair | P@1 | P@10 | first names found |
|---|---|---|---|
| Finnish | 3.0 | 18.2 | israel/israel, jerusalem/jerusalem, saul/saul, aaron/aaron, samuel/samuel, vain/vain, baal/baal, absalom/absalom |
| German | 27.2 | 55.9 | will/will, israel/israel, also/also, land/land, hand/hand, hast/hast, david/david, jesus/jesus |
| Hungarian | 1.0 | 6.7 | that/that, they/they, said/said, saul/saul, most/most, sing/sing, edom/edom, mind/mind |
| Vietnamese | 0.0 | 0.9 | christ/christ, than/than, song/song, strong/trong, king/kiêng, jesus/jêsus, thine/thinh, among/mong |

Names are weaker anchors than the same number of random words (Finnish 3.0 vs 4.5 rank-1 at K=20). They all sit in one region of the space, the people-and-places corner, so they pin only part of the rotation. **Anchors must span the band.** German does well partly through cognates (*land, hand*). Hungarian's first hits come from ~35 untranslated English verses inside the Hungarian file (the Susanna story): a data contamination that the spelling route picks up immediately. For Vietnamese the spelling route is mostly false friends.

## 4. Shared text or shared world?

Everything above uses translations of the same text, the best case. Two controls separate *same content* from *same world*.

Size-matched: the Finnish side is always the New Testament. The English side is either the New Testament (same content) or the Old Testament (no shared text). Supervised columns: rotation fitted on 120 gold pairs in both rows, tested on 200 held out. Anchor columns: mean of 3 draws (`experiments/size_control.py`, `results/size_control.json`):

| English side | band 0 | top 20 | top 40 | top 80 | top 160 | 40 anchors, top 20 | 40 anchors, all 160 | 80 anchors, top 20 | 80 anchors, all 160 |
|---|---|---|---|---|---|---|---|---|---|
| New Testament (same text) | 8.5 / 36.0 | 8.5 / 36.0 | 13.5 / 39.5 | 15.0 / 34.5 | 10.5 / 29.0 | 7.1 / 21.2 | 2.3 / 9.7 | 9.9 / 27.0 | 5.4 / 18.7 |
| Old Testament (no shared text) | 5.5 / 22.5 | 5.5 / 22.5 | 6.0 / 21.5 | 6.0 / 18.0 | 5.0 / 17.5 | 0.9 / 6.2 | 0.9 / 5.4 | 1.2 / 10.3 | 1.2 / 7.9 |

* **Shared text matters a lot.** The best supervised low-pass falls from 15.0% to 6.0% rank-1 when the texts share nothing. Roughly 40% survives.
* **A real remainder survives**, far above chance: 5.5% / 22.5% from band 0 alone, against ~0.4% chance P@10.
* **With no shared text, the remainder lives in the top band.** Band 0 (5.5 / 22.5) matches all 160 axes (5.0 / 17.5) and beats them at P@10. When only the world is shared, only the big directions agree.
* **But a few anchors can't find it.** Without shared text, 40 or 80 anchors give ~1% rank-1 in either band. It takes the 120-pair supervised rotation to reach the surviving 5–6%. Few-anchor decipherment, as tested here, depends on the texts sharing content.

(`results/results.json` also has an unmatched version, English OT vs Finnish OT or NT, where the gap looks larger because the NT corpus is smaller and fewer training pairs exist.)

## 5. What failed, kept for the record

* **Gromov-Wasserstein, zero anchors** (POT, entropic, top 600 words). 17 of 247 gradeable seed pairs correct; after refinement 2.6% P@1. 3–5 minutes per run on CPU. Stopped.
* **EQ search** (`rosetta/eq_search.py`): blind, band-by-band widening with sign enumeration, ICP and a label-free "interlock" score. It fails because the score can't see the truth. The true rotation scores 0.082 after ICP; random rotations polished the same way score 0.076–0.080. At this corpus size the two clouds are round enough that almost any rotation interlocks. The code is kept because the failure is the finding.
* **Skewness sign fix.** If the top axes correspond, only their signs are unknown, and skew could fix them. It doesn't: even axis 1 ends up with the wrong sign (−0.71), so the two languages' distributions along their most shared axis differ in tail shape. 0% after refinement.

## 6. World anchors: let pictures choose the anchors (run on a GPU)

`experiments/world_anchors.py` (code in `rosetta/world.py`). **Not run yet**: the sandbox that built this repo can't reach the images or HuggingFace. It has only passed an end-to-end plumbing test on synthetic data.

The idea follows from sections 2 and 4. Anchors pin the top band, but random anchors stop working once the texts share nothing. So take the anchors from the *world* instead of from a dictionary:

1. [Crossmodal-3600](https://google.github.io/crossmodal-3600): 3600 photos, each captioned **independently** in 36 languages. Nobody translated anything.
2. Every photo goes through **DINOv2**, an image model trained without any text.
3. Each caption word, in each language, gets a visual vector: the mean of the photos it was used for. Words used for more than 20% of photos (*a, the, ja*) are dropped because they pick out no picture.
4. English and Finnish words that are mutual nearest neighbours in picture space become the anchors.
5. Those anchors pin the top-20 band of the Bible geometry, which then translates everything else.
6. Graded on the verse-alignment dictionary, and compared with the same number of anchors drawn from that dictionary itself, which are 100% correct by construction.
7. For Finnish, also with **no shared text** (English OT vs Finnish NT). Random anchors failed there. Can pictures rescue it?

What would count as a result:

* Visual anchors reaching the random-gold baseline means pictures can replace a bilingual dictionary as the Rosetta.
* Beating random gold in the no-shared-text case would mean the world supplies something that a few translated words do not. That's the claim worth checking, and it may well fail.

### Run it (Windows, from the repo folder)

```bat
pip install -r requirements-gpu.txt
python experiments\world_anchors.py
```

On the first run it downloads the five Bibles (~30 MB) into `data\`, plus Crossmodal-3600 captions and images into `data\xm3600\`. Then it embeds the 3600 photos once, about a minute on an RTX 3060, and caches the features. Results go to `results\world_anchors.md` and `.json`.

Options: `--langs fi` for Finnish only. `--model google/vit-base-patch16-224` uses a label-trained eye instead of the self-supervised one; its labels are English words, so compare the two. `--min-images 2` and `--max-frac 0.3` change which caption words count.

## 7. Train independent predictors and look inside them

From the repository folder on Windows, with PyTorch, NumPy and SciPy installed:

```bat
python3.13 experiments\neural_alignment.py
```

This experiment trains three four-block causal transformers from random weights: English, Finnish and a second independent English model. Each learns to predict its own next word. Each language builds its own 8,000-entry vocabulary from training chapters. The program uses existing Bible XMLs in `data` or downloads its own copies. It requires no pictures or pretrained networks. CUDA is selected when PyTorch can use it.

The models learn separately. A fixed chapter split keeps training, calibration and evaluation apart. The experiment saves weights at steps **0, 400, 1200 and 2400** and measures three things at the middle layer (after block two):

1. **Passage geometry.** Compare the pattern of pairwise similarities among 192 English verse openings to the pattern for those same held-out verses in Finnish. Every prefix contains eight observed words. Shuffling verse identities gives the control. Translation, shared topics, and the same narrative can all contribute to this result.
2. **Answer directions (J-space).** On 32 independently sampled calibration prefixes per model, compute the average derivative of the next-token logits with respect to the last input position's middle state. A word family's direction averages its available surface-form logit directions. Fit an orthogonal map on a fixed list of English/Finnish anchor concepts. Compare the mapped and native directions on **12 separate test concepts**, including water. The JSON reports cosine, shuffled-anchor controls and the rank of each correct family within the 12 candidates.
3. **Does a transferred direction work?** Just before an actual held-out occurrence, add the mapped English direction to the Finnish middle state and finish the forward pass. Score the change in log probability of the **observed next surface form** (for example, *vettä*). The patch norm is one tenth of the receiver's median calibration-state norm. Compare with 39 shuffled anchor dictionaries, a different held-out concept's push, and the receiver's own direction. Up to 16 distinct test verses contribute per concept, with concepts weighted equally. Inspect the water row alongside the all-concept average. A gain in the observed form's probability may also reflect a boost to the whole word family.

The glossary in `experiments/neural_concepts.tsv` supplies supervision only for fitting and evaluating bridges after LM training. Test words occur naturally during LM training; their translation pairs are held out of the bridge. Finnish forms are matched by exact spelling, so ambiguous forms can occur. English → independent English provides a same-language comparison at every checkpoint. The final checkpoint and aggregate steering score are the primary cross-language comparison. The earlier checkpoints show the trajectory; null probabilities in the JSON are descriptive per comparison.

Read the printed path to **`runs/neural-<timestamp>/results.md`**. The report updates after each checkpoint. The same folder holds `results.json` and all three models' weights and vocabularies. Check that held-out prediction loss drops, then compare state similarity, J-direction cosine and actual steering with their shuffled controls and step-zero values. These measure different outcomes. A shorter CPU check is available:

```bat
python3.13 experiments\neural_alignment.py --device cpu --steps 0 15 50 --batch 16 --shuffles 5 --contexts 96 --per-word 6
```

## Honest ledger

**Known before this repo.** Linear maps between word spaces (Mikolov et al., 2013). Orthogonal Procrustes with CSLS and self-learning (Conneau et al., 2018; Artetxe et al., 2018). Gromov-Wasserstein word translation (Alvarez-Melis & Jaakkola, 2018). The failure of unsupervised methods on small or dissimilar corpora (Søgaard et al., 2018). Neural decipherment of Ugaritic and Linear B against known relatives (Snyder et al., 2010; Luo, Cao & Barzilay, 2019). Dimensionality choices in bilingual lexicon induction have been studied too. I haven't checked whether the per-band picture or low-band anchoring specifically has been reported, so treat novelty as unverified.

**What this repo adds.** The band-by-band measurement across four languages, motivated by the J-space diamond. The near-diagonal top of the rotation. A low-band anchor fit that makes 20–80 anchors 1.8–13× more useful at rank 1. A size-matched control showing that with no shared text, everything that still aligns sits in the top band.

**Limits.** One genre (the Bible), translations of each other except in the control, PPMI-SVD rather than modern models, gold from verse statistics (noisy, especially for morphology), 3 anchor draws per cell, and 200-word test sets: differences under ~3 points are noise.

## What this means for a forgotten language

A real undeciphered corpus is far smaller than a Bible, and it isn't a translation of anything we hold. That's the bottom row of section 4, at a much smaller size, where even 120 known pairs bought only 6% and a few anchors bought nothing. So geometry alone won't decipher one with this method. What the results do say is *how* a Rosetta attempt should be built:

1. **Anchor the top band first, with anchors that spread across it** (not only names). On the evidence of section 4, this only works where some content is shared: a bilingual inscription, a list of offerings, a treaty known from the other side.
2. **Expect the broad kind before the exact word.** Wrong answers land in the right neighbourhood up to 27% of the time (German, 80 anchors).
3. **Add the world as the third side.** Bring in anything that isn't text, such as ideograms, depicted objects or archaeological context. This is the PlatonicSense triangle again: an image model gives directions that both languages share without either one translating the other. That needs a GPU and pretrained vision models, so it belongs on the home machine, not here.

## Reproduce

```bash
pip install numpy scipy scikit-learn pot
mkdir data && for L in English Finnish German Hungarian Vietnamese; do
  curl -sL -o data/$L.xml https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/$L.xml; done
python experiments/run_all.py --data data          # ~7 min on 2 CPU cores -> results/results.json
python experiments/size_control.py data            # ~2 min -> results/size_control.json
python experiments/report.py results/results.json  # prints the tables above
```

## Layout

```
rosetta/corpus.py      verses, string-blind PPMI-SVD embeddings, evaluation-only gold dictionary
rosetta/align.py       Procrustes, CSLS, self-learning refinement, Gromov-Wasserstein, evaluation
rosetta/anchored.py    low-band anchor fit (the method that works) and automatic name anchors
rosetta/eq_search.py   blind band-by-band search (negative result, kept)
rosetta/world.py       visual word vectors from independently captioned photos; picture-chosen anchors
experiments/           run_all.py, size_control.py, report.py, world_anchors.py (GPU)
results/               JSON outputs behind every table
```
