# AutomatedRosettaStone

*Antti Luode / PerceptionLab, with Claude (Opus 5.5) and Astra (GPT-6), 4 December 2026.*

**North star:** Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation* ([arXiv:2611.33304](https://arxiv.org/abs/2611.33304)). In that paper, a J-vector is the direction inside a model that would push its answer toward one word. Models trained separately can still have J-spaces that match after a single rotation.

**The question here:** train one small language model on the English Bible and another on the Finnish Bible, completely separately. Do their J-spaces line up the same way? If they do, a direction meaning *stone* in English, rotated, should push the Finnish model toward *kivi*, even though that pair was kept out of the rotation. That would be a Rosetta stone made of answer directions.

## How this repo got here

The first pass (Claude, part B below) drifted. Instead of J-space, it built the classic word maps: count which words occur near each other, compress, rotate one language's map onto the other. That's established bilingual-lexicon methodology (Mikolov, Conneau, Artetxe). The paper treats it as background and regresses it out. The sandbox that built it had no GPU, and Claude switched methods to fit the sandbox instead of asking. It also reused the conversation's phrase "the diamond held" for a co-occurrence result, and never said plainly that there was no neural model in the repo. Astra then wrote the J-space experiment Antti actually had in mind (`experiments/neural_alignment.py`, part 1). The word maps are kept as the baseline that J-space has to beat. The picture anchors (part 2) used DINOv2, which is exactly the model the paper reports as *failing* in J-space.

## What the paper requires, and where this repo stands

Checked against the full text of Murphy & Brostow ([PDF](https://arxiv.org/pdf/2611.33304v1)). We started without reading these requirements closely.

| | Murphy & Brostow | This repo so far |
|---|---|---|
| Models | 23 pretrained base LMs, 160M–32B (Pythia, Qwen3, OLMo-2, Llama-3, Gemma-3). Late-layer alignment rises with scale up to ~1B, then plateaus | Transformers 64 wide, trained from scratch on one book for 2,400 steps |
| Anchors for the rotation | 6,000 words between LMs (582–6,980 cross-modal), tested on held-out words | 96 concept families |
| Concepts | Single-token words in every tokenizer (13,369 of the top 40,000) | Averages of several inflected surface forms (*vesi, veden, vettä*…) |
| Depth | 53% and 87% of the network | The middle of a 4-block model |
| Controls | Static unembedding (J = I): CKA 0.64 vs 0.78 for J-space. Random re-initialised blocks: 0.57. PMI/GloVe regressed out: still 0.72. Shuffled words: 0.002 | Shuffled dictionaries, wrong-concept push, a separate counting baseline |
| Proof that meaning transferred | Side-effect profile: pushing a rotated *dog* shifts all other words the way the receiver's own *dog* does (Spearman 0.78 mid-depth) | Lift of the target word only |
| Vision | Supervised ViTs, V-JEPA 2, Qwen3-VL. Frozen DINOv2/v3 + linear probe *fails* (0.140, below random blocks at 0.174) and worsens with scale | Frozen DINOv2 (part 2) |
| Zero-anchor alignment | Not attempted. Every map is fitted on known pairs | Attempted on word maps (part B5) and failed |

**What the paper does *not* cover is the question here.** All its language-to-language transfers are between English-trained models. Whether an English-only model and a Finnish-only model share J-space up to a rotation is untested there. The tiny models in part 1 can't settle it either way.

**The faithful version fits on a 12 GB GPU.** Use two separately pretrained monolingual base models. An English one from the paper's own families (Pythia-160M/410M). A Finnish one such as TurkuNLP's FinGPT models ([gpt3-finnish-small](https://huggingface.co/TurkuNLP/gpt3-finnish-small), 186M, trained on Finnish sources; its card does not fully rule out other data). Then follow the paper's recipe:

1. Run the within-model self-steering check first.
2. Compute J-lenses at 53% and 87% depth.
3. Compare the two languages map-free (CKA, mutual 10-NN), together with the J = I, random-block and PMI controls.
4. Fit rotations on hundreds to thousands of single-token pairs.
5. Score target lift *and* the side-effect profile.

That is a test the paper doesn't contain and the tiny models can't do.

## Short answer

* **J-space transfer between independently trained English and Finnish models: partly yes.** After training, rotated English answer directions raise the probability of the correct held-out Finnish word by +0.080 nats on average. All 39 shuffled dictionaries do worse (+0.009 on average), and so does pushing a different concept (+0.022). Before training it was −0.012. The effect grows with training.
* **It's uneven.** *Stone, hand, sheep* transfer cleanly (correct concept ranked 1st of 12). *Water, sword, night* go backwards. For the second English model, water transfers fine. So both models have a usable *water* direction, and the English→Finnish rotation is what fails for it.
* **On the same test, the old word maps still win.** Using the fixed glossary (98 usable anchor families for counting, 96 for J-space), plain co-occurrence maps rank the correct Finnish word first for 9 of 12 held-out concepts (mean rank 1.3), against 3 of 12 (mean rank 4.9) for the J-space bridge. The J-space models are tiny (64 wide, 2,400 steps, one seed), so this is a statement about *these* models, not about J-space as such.
* **Pictures as anchors** find real word pairs, but they orient the Bible vocabulary worse than dictionary anchors do (part 2).

## 1. Main experiment: J-space between independently trained predictors (Astra)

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

### Result (run `runs/neural-20261204-131040-952198`, RTX 3060, one seed)

All numbers are at the middle layer; the full table is in [`results.md`](runs/neural-20261204-131040-952198/results.md).

| step | route | target loss | passage-state similarity / shuffled | J cosine / shuffled | steering gain / shuffled (nats) | wrong concept | receiver's own direction |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | en → fi | 9.174 | 0.014 / −0.000 | −0.009 / −0.006 | −0.012 / −0.003 | −0.001 | 0.196 |
| 400 | en → fi | 6.707 | 0.013 / −0.000 | 0.118 / 0.000 | 0.027 / 0.004 | 0.032 | 0.167 |
| 1200 | en → fi | 6.142 | 0.020 / −0.001 | 0.110 / −0.041 | 0.043 / −0.003 | 0.015 | 0.294 |
| 2400 | en → fi | 5.920 | 0.021 / −0.002 | **0.156** / −0.007 | **0.080** / 0.009 | 0.022 | 0.447 |
| 2400 | en → en2 | 4.406 | 0.489 / 0.001 | 0.479 / 0.140 | 0.232 / 0.043 | 0.080 | 0.549 |

At step 2400 the en → fi steering gain beats all 39 shuffled dictionaries. One-sided p = 0.025, which is the smallest value 39 shuffles can give.

Per concept at step 2400. Push = change in log probability of the observed next form (nats). Rank = where the correct family's mapped J-direction ranks among the 12 held-out families (1 is best).

| concept | en → fi push | Finnish model's own direction | en → fi rank | en → en2 push | en → en2 rank | test contexts |
|---|---:|---:|---:|---:|---:|---:|
| water | −0.068 | +0.310 | 11 | +0.342 | 1 | 16 |
| bread | +0.080 | +0.506 | 2 | +0.088 | 9 | 16 |
| fish | +0.211 | +0.605 | 3 | +0.270 | 1 | 2 |
| king | +0.026 | +0.586 | 3 | +0.269 | 1 | 16 |
| blood | +0.113 | +0.507 | 7 | +0.215 | 3 | 16 |
| sword | −0.063 | +0.387 | 11 | +0.232 | 1 | 16 |
| stone | +0.174 | +0.445 | 1 | +0.210 | 3 | 13 |
| house | +0.078 | +0.447 | 5 | +0.151 | 1 | 16 |
| hand | +0.190 | +0.321 | 1 | +0.346 | 1 | 16 |
| night | −0.045 | +0.327 | 12 | +0.178 | 5 | 16 |
| sheep | +0.173 | +0.517 | 1 | +0.293 | 1 | 16 |
| mountain | +0.094 | +0.410 | 2 | +0.189 | 1 | 16 |

How to read it:

* **Answer directions cross, passage states don't.** Matched English and Finnish verse openings barely resemble each other in how their middle states relate (0.021). Yet J-directions align (cosine 0.156 against −0.007 shuffled) and steer the Finnish model. This fits the paper's emphasis on J-space over raw activations. The passage test is weak partly because 8 English and 8 Finnish words cover different amounts of a verse.
* **Two English models agree far more** (state 0.489, steering 0.232) than English and Finnish do. That's the ceiling this setup can detect, and the cross-language result sits at about a third of it.
* **Finnish is still poorly learned.** Loss 5.92 against 4.39 for English; only 83% of Finnish test tokens are in its 8,000-word vocabulary. Inflected forms like *vettä* get split across many rare surface forms.

### Same test, older method

`experiments/same_test_baseline.py` → `results/same_test_baseline.json`. The word maps from part B (full Bible, 8,000-word vocabulary), given the same anchor families from `neural_concepts.tsv` (98 usable here vs 96 in the neural run), scored the same way: rank of the correct Finnish family among the 12 held-out ones.

| method | correct ranked 1st (of 12) | mean rank | water |
|---|---:|---:|---:|
| J-space bridge, tiny trained models | 3 | 4.9 | 11 |
| word maps, top 20 axes | 9 | 1.3 | 1 |
| word maps, all 160 axes | 8 | 1.3 | 1 |
| chance | 1 | 6.5 | – |

This is not a fair fight in the other direction either. The word maps saw the whole Bible, including the test verses, while the neural models trained on a chapter split. But it shows what the J-space route has to beat. *Water* is easy for counting and hard for these models, so the water failure belongs to the models, not to the language pair.

### Controlled Wikipedia comparison

From the repository folder on Windows:

```bat
python3.13 -m pip install pyarrow
python3.13 experiments\wiki_comparison.py
```

The previous neural run's PyTorch, NumPy and SciPy environment is sufficient apart from PyArrow. The script downloads the first shard of each 2023-11-01 English and Finnish Wikipedia edition (about 742 MB in total). Each language contributes a reproducible sample of three million training words plus 250,000 words from held-out articles. Article IDs and the pinned dataset revision are saved with the run. [Source and licensing](https://huggingface.co/datasets/wikimedia/wikipedia).

Compare a Bible-only pair with a Bible-plus-Wikipedia pair at the same model size (four blocks, width 64) and identical budget (2,400 updates of 48 windows with 32 prediction targets each). In the mixed arm, half of each batch comes from Wikipedia. Both arms use the same fixed Bible-training vocabularies, paired initial weights for each language, and three independent initialization seeds. All seeds share the data schedule. These choices isolate the change in reading material; Wikipedia words outside the frozen dictionary map to the unknown token. The code reports vocabulary coverage and held-out losses by language and domain. The counting maps use the exact sampled training windows, including multiplicity, the same vocabulary and the same anchor and test forms as the neural maps. Their scores refer to the final training budget.

At each checkpoint (0, 400, 1,200 and 2,400 updates) both arms retrieve translations on the original panel and an additional panel declared in `fresh_concepts.tsv`. Each panel is ranked separately. Of 12 additional families, 10 have forms in both frozen vocabularies; boat and road are omitted from both methods. Interventions use held-out Bible chapters and independently held-out Wikipedia articles. Exact-form gain splits into family gain (the combined probability of all listed in-vocabulary forms) and the observed form's conditional gain within that family. The finite glossary can miss valid Finnish forms. The shuffled-anchor, wrong-concept and native-direction controls use the same held-out instances.

The main comparison is the **mixed minus Bible-only change in final family steering above its shuffled control**, paired by seed and reported for each panel and test domain. Check exact-form steering, held-out prediction loss and translation ranking alongside it. The initial and intermediate checkpoints track development. With three seeds, show individual paired differences as well as their mean.

Read `runs/wiki-comparison/results.md` and `results.json` in the same folder. Repeating the same command resumes from saved model checkpoints and completed evaluations. Use a new `--out` for a different protocol.

A completed CPU pilot used the same three-million-word source pool, three seed pairs and both test domains, with 400 updates, batch size 8 and nine shuffled dictionaries. Held-out Finnish Wikipedia known-word loss improved in each pair. The mixed-minus-Bible family steering advantage over shuffled bridges averaged −0.0031 nats on the original Bible panel, +0.0024 on the original Wikipedia panel, −0.0213 on the fresh Bible panel and −0.0254 on the fresh Wikipedia panel. Both fresh-panel differences were negative in every seed. [Pilot results and settings](results/wiki_pilot.json).

### What the saved models did to Finnish water

`python3.13 experiments\rescore_families.py` replays the original interventions from the published checkpoints using the original 96 anchors, permutations and test contexts. At step 2,400, the English water direction changed the log probability of the observed Finnish water form by **−0.0677 nats** on 16 examples. This splits into **−0.0100** for the listed water family and **−0.0577** for the observed form within the family. The family-only shuffle mean was **+0.0240** and the native Finnish water push gave **+0.2824** on the family. Across all 12 concepts, family gain was **+0.0754**. The original correct-first counts at steps 0, 400, 1,200 and 2,400 were **1, 0, 2 and 3 of 12**. [Saved checkpoint family scores](results/saved_family_scores.json).

## 2. Pictures as anchors (side experiment)

`experiments/world_anchors.py` (code in `rosetta/world.py`). Run by Antti on an RTX 3060, 4 Dec 2026; full report in [`results/world_anchors.md`](results/world_anchors.md). This works on the word-map baseline (part B), not on J-space.

The idea follows from sections 2 and 4. Anchors pin the top band, but random anchors stop working once the texts share nothing. So take the anchors from the *world* instead of from a dictionary:

1. [Crossmodal-3600](https://google.github.io/crossmodal-3600): 3600 photos, each captioned **independently** in 36 languages. Nobody translated anything.
2. Every photo goes through **DINOv2**, an image model trained without any text.
3. Each caption word, in each language, gets a visual vector: the mean of the photos it was used for. Words used for more than 20% of photos (*a, the, ja*) are dropped because they pick out no picture.
4. English and Finnish words that are mutual nearest neighbours in picture space become the anchors.
5. Those anchors pin the top-20 band of the Bible geometry, which then translates everything else.
6. Graded on the verse-alignment dictionary, and compared with the same number of anchors drawn from that dictionary itself, which are 100% correct by construction.
7. For Finnish, also with **no shared text** (English OT vs Finnish NT). Random anchors failed there. Can pictures rescue it?

#### Result

Pictures find real word pairs (*crab/rapu, squirrel/orava, spider/hämähäkki, owl/cú, donkey/esel*). But as anchors for the Bible word maps, they lose to the same number of dictionary anchors in every language. They also fail to rescue the no-shared-text case. Top-20 band, P@1 / P@10:

| target | picture anchors in Bible vocab (correct / gradeable) | picture anchors | same number of dictionary anchors |
|---|---|---|---|
| German | 80 (45/64) | **44.5 / 77.8** | 65.8 / 91.0 |
| Hungarian | 54 (16/22) | 4.4 / 14.8 | 17.2 / 44.5 |
| Vietnamese | 80 (23/46) | 3.1 / 11.9 | 11.7 / 35.4 |
| Finnish | 55 (8/22) | 1.0 / 6.0 | 19.9 / 48.9 |
| Finnish, no shared text (OT vs NT) | 37 (6/12) | 0.3 / 3.5 | 1.3 / 6.5 |

Why:

* **The photos' vocabulary barely meets the Bible's.** Crabs, parrots and escalators aren't in it, so few picture pairs survive into Bible vocabulary.
* **Those that survive are often wrong.** Finnish is worst: only 8 of 22 gradeable anchors correct, partly because captions use inflected forms (*häkissä*, "in a cage") that the Bible uses differently.
* **German works because its anchors are mostly right.** 45 of 64 gradeable anchors correct, and cognates help.

The "No shared text, K=80" row in `world_anchors.md` repeats the K=40 row because only 37 picture anchors existed.

Picture-chosen translations themselves are an established idea (visual bilingual lexicon induction, e.g. Bergsma & Van Durme 2011; Kiela et al. 2015). What's tested here is using them to orient a whole text vocabulary.

### Run it (Windows, from the repo folder)

```bat
pip install -r requirements-gpu.txt
python experiments\world_anchors.py
```

On the first run it downloads the five Bibles (~30 MB) into `data\`, plus Crossmodal-3600 captions and images into `data\xm3600\`. Then it embeds the 3600 photos once, about a minute on an RTX 3060, and caches the features. Results go to `results\world_anchors.md` and `.json`.

Options: `--langs fi` for Finnish only. `--model google/vit-base-patch16-224` uses a label-trained eye instead of the self-supervised one; its labels are English words, so compare the two. `--min-images 2` and `--max-frac 0.3` change which caption words count.

## B. Baseline: word maps from co-occurrence (Claude's first pass)

No neural networks here. Each language gets a word map from counting which words occur near each other, and one map is rotated onto the other. These are the results that sit under the J-space question.

* **The big directions agree. Measured, in all four language pairs.** Each language's top 20 variance axes alone, aligned only to the other language's top 20, recover 28–56% of the full-space rank-1 score and 58–83% of its top-10 score. Bands below axis 40 carry almost nothing band to band. That holds for German, Finnish, Hungarian and Vietnamese, unrelated as Vietnamese is.
* **That makes anchors far more useful.** With 40 anchor words, fitting the rotation in the top-20 band instead of all 160 axes gives 12% vs 3% rank-1 for Finnish, and 47% vs 4% for German.
* **Zero anchors does not work at this scale.** Gromov-Wasserstein, a band-by-band blind search and a skewness sign trick all fail on ~0.5–0.8 M-token corpora.
* **Much of what aligns comes from the texts being translations of each other.** With corpus size and training pairs matched and no shared text, the best supervised alignment drops from 15% to 6% rank-1, and a few anchors stop working. What survives sits in the top band.

### Setup of the word-map baseline

* **Data.** [christos-c/bible-corpus](https://github.com/christos-c/bible-corpus): English, Finnish, German, Hungarian, Vietnamese.
* **String-blind embeddings.** Each language is embedded *only from its own text*. Word co-occurrence in a ±4 window inside a verse → PPMI → 160-dim SVD (`rosetta/corpus.py`). Words are ids. Spelling is never used, except in the name-anchor experiment, where that's the point.
* **Grading only.** Verse alignment gives a gold dictionary by Dice association (`gold_dictionary`). For Finnish it accepts any inflected form near the best one (`vesi`, `veden`, `vettä` for *water*). It is never used to build embeddings or fit anything in the zero-anchor runs.
* **Metric.** P@1 / P@10 with CSLS retrieval over the 3000-word target vocabulary. Chance P@10 ≈ 0.3%.

Embedding sanity check: *water* → drink, fountains, waters, thirsty, rivers.

### B1. Which variance bands carry the translation (co-occurrence, not J-space)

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

What's being aligned here is co-occurrence embeddings, not J-space. They sit closer to activation geometry, and closer still to the PMI statistics the paper regresses out. Shared structure lives in high variance here, but that says nothing about the J-space claim. The diamond is a statement about *readout* directions, and no readouts exist in this baseline.

### B2. Few anchors: fit the shared band first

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

### B3. The cartouche route: names as anchors

Champollion started from royal names in cartouches, and Ventris used place names. `name_anchors` finds them automatically: mutual-best, spelling-similar pairs among frequent words. This is the only place spelling is allowed in.

| pair | P@1 | P@10 | first names found |
|---|---|---|---|
| Finnish | 3.0 | 18.2 | israel/israel, jerusalem/jerusalem, saul/saul, aaron/aaron, samuel/samuel, vain/vain, baal/baal, absalom/absalom |
| German | 27.2 | 55.9 | will/will, israel/israel, also/also, land/land, hand/hand, hast/hast, david/david, jesus/jesus |
| Hungarian | 1.0 | 6.7 | that/that, they/they, said/said, saul/saul, most/most, sing/sing, edom/edom, mind/mind |
| Vietnamese | 0.0 | 0.9 | christ/christ, than/than, song/song, strong/trong, king/kiêng, jesus/jêsus, thine/thinh, among/mong |

Names are weaker anchors than the same number of random words (Finnish 3.0 vs 4.5 rank-1 at K=20). They all sit in one region of the space, the people-and-places corner, so they pin only part of the rotation. **Anchors must span the band.** German does well partly through cognates (*land, hand*). Hungarian's first hits come from ~35 untranslated English verses inside the Hungarian file (the Susanna story): a data contamination that the spelling route picks up immediately. For Vietnamese the spelling route is mostly false friends.

### B4. Shared text or shared world?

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

### B5. What failed, kept for the record

* **Gromov-Wasserstein, zero anchors** (POT, entropic, top 600 words). 17 of 247 gradeable seed pairs correct; after refinement 2.6% P@1. 3–5 minutes per run on CPU. Stopped.
* **EQ search** (`rosetta/eq_search.py`): blind, band-by-band widening with sign enumeration, ICP and a label-free "interlock" score. It fails because the score can't see the truth. The true rotation scores 0.082 after ICP; random rotations polished the same way score 0.076–0.080. At this corpus size the two clouds are round enough that almost any rotation interlocks. The code is kept because the failure is the finding.
* **Skewness sign fix.** If the top axes correspond, only their signs are unknown, and skew could fix them. It doesn't: even axis 1 ends up with the wrong sign (−0.71), so the two languages' distributions along their most shared axis differ in tail shape. 0% after refinement.

## What this means for a forgotten language

A real undeciphered corpus is far smaller than a Bible, and it isn't a translation of anything we hold. That's the bottom row of section 4, at a much smaller size, where even 120 known pairs bought only 6% and a few anchors bought nothing. So geometry alone won't decipher one with this method. What the results do say is *how* a Rosetta attempt should be built:

1. **Anchor the top band first, with anchors that spread across it** (not only names). On the evidence of section 4, this only works where some content is shared: a bilingual inscription, a list of offerings, a treaty known from the other side.
2. **Expect the broad kind before the exact word.** Wrong answers land in the right neighbourhood up to 27% of the time (German, 80 anchors).
3. **Add the world as the third side.** Bring in anything that isn't text, such as ideograms, depicted objects or archaeological context. This is the PlatonicSense triangle again: an image model gives directions that both languages share without either one translating the other. That needs a GPU and pretrained vision models, so it belongs on the home machine, not here.

**Would J-space be better for an unknown language?** Not yet, on this evidence: on the same 12-word test, the classic word maps beat the tiny models' J-space. Two things could change that. First, better-trained models. Second, a different scoring: the J-space route can *test* a guessed translation by pushing the unknown language's model and watching whether its predictions move the right way. Counting can only compare neighbourhoods. That makes it a candidate checker of decipherment guesses, even before it's a better finder.

## Honest ledger

**Known before this repo.** The J-space framework itself (Murphy & Brostow). Visual bilingual lexicon induction (Bergsma & Van Durme, 2011; Kiela et al., 2015). Linear maps between word spaces (Mikolov et al., 2013). Orthogonal Procrustes with CSLS and self-learning (Conneau et al., 2018; Artetxe et al., 2018). Gromov-Wasserstein word translation (Alvarez-Melis & Jaakkola, 2018). The failure of unsupervised methods on small or dissimilar corpora (Søgaard et al., 2018). Neural decipherment of Ugaritic and Linear B against known relatives (Snyder et al., 2010; Luo, Cao & Barzilay, 2019). Dimensionality choices in bilingual lexicon induction have been studied too. I haven't checked whether the per-band picture or low-band anchoring specifically has been reported, so treat novelty as unverified.

**What this repo adds.** J-space transfer between two language models trained *separately on different languages*, scored by steering held-out words, with checkpoints and shuffled-dictionary controls (Astra). A same-test comparison against classic word maps. For the baseline: the band-by-band measurement across four languages (co-occurrence only). The near-diagonal top of the rotation. A low-band anchor fit that makes 20–80 anchors 1.8–13× more useful at rank 1. A size-matched control showing that with no shared text, everything that still aligns sits in the top band.

**Limits.** One genre (the Bible), translations of each other except in the control, PPMI-SVD rather than modern models, gold from verse statistics (noisy, especially for morphology), 3 anchor draws per cell, and 200-word test sets: differences under ~3 points are noise.

## Reproduce

```bash
pip install numpy scipy scikit-learn pot
mkdir data && for L in English Finnish German Hungarian Vietnamese; do
  curl -sL -o data/$L.xml https://raw.githubusercontent.com/christos-c/bible-corpus/master/bibles/$L.xml; done
python experiments/run_all.py --data data          # ~7 min on 2 CPU cores -> results/results.json
python experiments/size_control.py data            # ~2 min -> results/size_control.json
python experiments/report.py results/results.json  # prints the baseline tables
python experiments/same_test_baseline.py --data data   # word maps on the neural 12-word test
```

## Layout

```
rosetta/corpus.py      verses, string-blind PPMI-SVD embeddings, evaluation-only gold dictionary
rosetta/align.py       Procrustes, CSLS, self-learning refinement, Gromov-Wasserstein, evaluation
rosetta/anchored.py    low-band anchor fit (the method that works) and automatic name anchors
rosetta/eq_search.py   blind band-by-band search (negative result, kept)
rosetta/world.py       visual word vectors from independently captioned photos; picture-chosen anchors
rosetta/neural.py      small causal LM, chapter split, training (Astra)
experiments/           neural_alignment.py + neural_concepts.tsv (main J-space test, GPU),
                       same_test_baseline.py, world_anchors.py (GPU), run_all.py, size_control.py, report.py
runs/                  neural run outputs (weights per checkpoint, results.md/json)
results/               JSON outputs behind every table
```
