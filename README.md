# Recursive Masked Diffusion on Sudoku: Benchmark Saturation, Classical Baselines, and Two Corrections

**Recursive Masked Diffusion Models (R-MDMs) — a weight-shared block applied
repeatedly inside each denoising step, trained with loss at every loop — are an
established architecture ([arXiv:2606.18022](https://arxiv.org/html/2606.18022v1)).
This work reproduces their central finding independently, shows that the standard
Sudoku benchmark is **saturated** and replaces it, measures **classical solvers**
that prior work omits, measures a published **state-of-the-art** model on our own
benchmark, and reports two corrections against ourselves: the one architectural
component we added does not help, and our own classical baseline was understated
by a bug in our code.**

Trained from scratch: every weight randomly initialised, every tokenizer
hand-written, the primary benchmark generated rather than downloaded.
[Verify it in under a minute](#built-from-scratch--how-to-verify-it-in-under-a-minute).

> ### Relation to prior work — read this first
>
> We arrived at the recursive architecture independently and only afterwards
> identified [arXiv:2606.18022](https://arxiv.org/html/2606.18022v1), which
> establishes it. **The core mechanism is theirs, not ours.** Specifically, they
> already introduce: the weight-shared block applied recurrently within a
> denoising step; deep supervision via an all-steps loss; recursion as a
> substitute for parameter count; evaluation on Sudoku and text8; and
> extrapolation to more loops at inference than training.
>
> **What this work adds, and nothing more:**
>
> | contribution | status |
> |---|---|
> | **The standard split is saturated.** Plain constraint propagation solves **1000/1000** of the SATNet test set, so published accuracies on it (SATNet 98.3%) sit *below* a trivial non-learned baseline. | Checkable in seconds; invalidates the benchmark, not the models |
> | **A hard replacement benchmark**, 100k/1k, 21–28 clues, uniqueness re-verified after every cell removal, train/test leakage checked up to digit relabelling | Propagation solves 42.9% of it |
> | **Classical solver baselines** measured on our own test set | R-MDM compares only against neural baselines |
> | **Independent reproduction** that recursion substitutes for parameters, at two separate training budgets | Confirms R-MDM |
> | **The state of the art, measured rather than cited.** The published NCM checkpoints ([arXiv:2610.14162](https://arxiv.org/abs/2610.14162)) scored on our own 1,000 puzzles | 30.40% against our 99.60%, out of distribution for them. At their own 30-clue level: 86.6% against our 99.9% ([revision §2](revision/README.md#2-distribution-shift-ncms-own-difficulty-levels)) |
> | **NCM trained on our data.** The official NCM modules trained from scratch on our training split, for the full 50,000 generator updates | **3.90%** against our 99.60% on the same 1,000 puzzles, with 4.5× our training compute ([revision §1](revision/README.md#1-ncm-trained-on-our-data)) |
> | **The RRN benchmark, zero-shot.** Our model, trained only on our split, scored on all 18,000 RRN test puzzles (17–34 clues) | **99.91%**; trained on RRN instead, 99.88%. The Recurrent Transformer reports 99.5% after training on RRN ([revision §5](revision/README.md#5-the-rrn-benchmark)) |
> | ~~**Constraint propagation solves 3.0%** of our benchmark~~ | **Corrected.** Our solver contradicted itself on 875 of 1,000 puzzles. Fixed, it solves **42.90%**, so the margin is 2.3× rather than 33× |
> | ~~**Input injection** — re-adding the token embedding at every recursion~~ | **Retracted.** Worth **+0.05** in a matched test (§2b), **−0.95** with a second seed per arm. The +5.60 previously claimed here was a batch-size artefact. |
>
> **We do not claim to beat R-MDM.** Our 99.60% at 212k parameters and their best
> Sudoku result — 99.8% valid-puzzle rate at 10.6M — are measured on **different
> datasets with different metrics**: theirs asks whether the finished board is
> legal, ours whether all 81 cells match the one correct solution. A like-for-like
> comparison would require running on their benchmark, which we have not done.

---

## See it run

![one puzzle, three solvers](ncm/figures/demo.gif)

One held-out puzzle, 23 clues. A search-free classical solver stalls with 37
cells it cannot deduce; our 212k-parameter model starts 14 cells wrong at a
single pass and is correct by 61; the published NCM checkpoint fills its twelve
coarse-to-fine levels and finishes 12 cells short. Reproduce it with
`python ncm/demo.py --data data/sudoku_hard --run runs/rec1-full-s0 --ncm sudoku-hard --index 578`.

**Test set, checkpoints and per-run results:**
[huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion](https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion)
— one archive holding the 1,000-puzzle test set, the 100k training split, the
seed-0 checkpoints and every run's `result.json`.

**Revision experiments (December 2026)**, run in response to reviewer comments:
[`revision/README.md`](revision/README.md) here, with weights, test sets and logs in
[`revision/` on Hugging Face](https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion/tree/main/revision).
NCM trained on our data to its full schedule, test sets at NCM's own clue counts,
measured FLOPs, second seeds, and our model on the RRN benchmark.

## Check every number in one command

```bash
pip install -r requirements.txt
python reproduce.py
```

Downloads the test set and checkpoints if they are not already present, then
measures each system on the same 1,000 puzzles and prints what it found beside
what this README claims. Nothing is trained. About ten minutes on CPU, ninety
seconds with `--device cuda`, or `--quick` for a 200-puzzle smoke test.

```
  ok  constraint propagation, no search       42.90%   reported  42.90%
  ok  greedy MRV, one sweep                    5.90%   reported   5.90%
  ok  full backtracking search               100.00%   reported 100.00%   423 nodes/puzzle
  ok  ours, 1 pass                            97.30%   reported  97.35%   212k params
  ok  ours, 61 passes                         99.50%   reported  99.60%   212k params
  ok  NCM sudoku-hard                         30.50%   reported  30.40%   12 levels

  6 of 6 measurements matched the reported figures within 1.0 points.
```

The classical solvers are deterministic and match exactly. The diffusion
decoders commit sampled tokens rather than the argmax, so they move by a few
tenths between runs.

## 1. Benchmark

Generated, not downloaded, because the standard split is saturated: **plain
constraint propagation solves 1000/1000 of the SATNet split** (Wang et al., 2019),
so nothing measured there discriminates between methods.

| property | value |
|---|---|
| test puzzles | 1,000 held out |
| training puzzles | 100,000 |
| clues per puzzle | 20–30 (mean 24.4) |
| uniqueness | verified by exhaustive counter **after every cell removal** |
| train/test overlap | 0, including up to digit relabelling |
| metric | **board accuracy** — all 81 cells correct |

Generation: `src/gen_hard_sudoku.py`. An earlier generator applied the Sudoku
symmetry group to one seed grid, which confined every puzzle to a single
equivalence class and leaked **767/1000** test solutions into training; the
assertion caught it before any model trained on it. Solutions now come from a
randomised backtracking fill of an empty grid, reaching the full ≈6.7×10²¹ space
(verified: 2000/2000 distinct up to relabelling).

## 2. Main result

![passes](figures/sud_fig1_passes.png)

| method | params | 1 pass | 61 passes | n | per-seed at 61 |
|---|---|---|---|---|---|
| constraint propagation (no search) | – | – | **42.90%** | – | measured |
| greedy MRV, one sweep | – | – | 5.90% | – | measured |
| autoregressive prefix-LM ¹ | 2.4M | – | 0.15% | 2 | 0.3, 0.0 |
| direct recurrent classifier ¹ | 212k | 14.30% | 11.72% | 4 | 45.2, 1.4, 0.3, 0.0 |
| feed-forward diffusion, MDLM | 37.9M | 4.40% | 87.60% | 2 | 87.9, 87.3 |
| feed-forward diffusion, schedule-matched | 37.9M | 40.10% | 88.35% | 2 | 88.3, 88.4 |
| feed-forward, **32 distinct layers** @bs256 ³ | 6.34M | 72.05% | 92.30% | 2 | 92.8, 91.8 |
| feed-forward, **32 distinct layers** @bs64 ² | 6.34M | 6.20% | 81.70% | 1 | 81.7 |
| recurrent, **no input injection** @bs64 ² | 212k | 75.15% | 93.45% | 2 | 94.4, 92.5 |
| recurrent diffusion, MDLM | 212k | 87.35% | 95.30% | 2 | 95.9, 94.7 |
| recurrent, **no deep supervision** | 212k | 93.35% | 97.30% | 2 | 97.0, 97.6 |
| **recurrent diffusion, full method** | **212k** | **97.35%** | **99.60%** | 2 | 99.5, 99.7 |
| full backtracking search | – | – | 100% | – | 423 nodes mean |

³ Seed 1 trained in the revision ([revision §4b](revision/README.md#4b-32-distinct-layers-at-batch-256)); 1 pass 70.2 and 73.9.

**Every learned figure on this page is quoted at one decoding setting fixed in
advance — 61 denoising passes — and averaged over seeds.** Earlier versions
headlined the best of a seventeen-configuration sweep selected on the test set,
which is not defensible: it put us at 99.70% rather than 99.60%, and it
flattered the baselines more than it flattered us. Where a best-of-sweep number
still appears it is labelled as one.

² The `@bs64` rows are a **separate training budget** and must not be compared
against the `@bs256` rows. Comparing across them is exactly the error that
produced the retracted +5.60 (§2b) and the false "depth is worthless" claim (§4).

¹ Both are **our reimplementations of other people's methods, and both failed to
reproduce their published results** — the recurrent classifier averages 11.72%
at the fixed setting against a reported 99.5%, and is wildly unstable across
runs (45.2, 1.4, 0.3, 0.0). These are reported as our implementation failing, **not
as comparisons we won**, and they are excluded from the margin table below.

### Comparison against the state of the art (R-MDM)

The relevant SOTA is R-MDM ([arXiv:2606.18022](https://arxiv.org/html/2606.18022v1)).
Because their benchmark differs from ours, we compare **architectures on our
benchmark** rather than quoting their number against ours.

Dr. Ayhan's instruction was to *ensure our claims hold against a baseline and the
state of the art*. We ran that test. **One of our claims did not hold**, and this
section reports it rather than the number it replaces.

#### 2b. The matched test — and the retraction of "+5.60"

The earlier version of this section claimed input injection was worth **+5.60
points** over an R-MDM-style arm. That comparison was invalid on two counts:

1. the injection-ON arm trained at **batch 256 for 120k steps**, the injection-OFF
   arm at **batch 64 for 110k steps** — a 4× difference in batch size;
2. neither arm had R-MDM's per-loop step embedding `f(h, ℓ, L)`, so the
   "R-MDM-style" baseline was a **weakened** version of their architecture.

We re-ran the comparison properly: identical architecture, identical
hyperparameters, identical batch size, identical step count, **step embedding on
both sides**, one component different.

| NFE | injection OFF (n=2) | OFF seed range | injection ON (n=1) | delta | ON vs OFF range |
|---|---|---|---|---|---|
| 1 | 42.00% | [8.30, 75.70] | 89.00% | +47.00 | **outside** |
| 4 | 89.30% | [84.60, 94.00] | 93.10% | +3.80 | inside |
| 8 | 93.25% | [91.70, 94.80] | 94.00% | +0.75 | inside |
| 16 | 94.50% | [93.00, 96.00] | 95.90% | +1.40 | inside |
| 32 | 96.20% | [95.30, 97.10] | 96.40% | +0.20 | inside |
| 61 | **96.85%** | [96.60, 97.10] | **96.90%** | **+0.05** | inside |

![rmdm](figures/sud_fig9_rmdm.png)

**At the operating point, input injection is worth +0.05 points — nothing.** With
one seed on the ON side, the only defensible test is whether it lands outside the
range spanned by the two OFF seeds. **At five of six budgets it does not.** Two
seeds of the *identical* injection-OFF configuration differ by 67.4 points at
NFE 1 and by 0.5 at NFE 61, and the ON run sits inside that band everywhere
except NFE 1.

The single-pass result (89.00% against an OFF range of [8.30, 75.70]) is the one
place any signal appears, and one seed cannot establish it. It is plausible that
injection matters most when nothing else refreshes the input — at NFE 1 the clues
must survive all 64 recurrences unaided, whereas multi-pass decoding re-feeds
committed tokens each pass. **We are not claiming that**; it is a hypothesis the
data hints at and our compute cannot test.

The likeliest reading of the headline result is that **input injection and R-MDM's
step embedding are redundant**: both supply a per-loop signal anchoring the
recurrence to its input, and once you have one the other adds nothing. Our
original measurement compared injection against an arm that had *neither*, and
credited injection with the difference.

**Caveats, stated plainly.** All three arms stopped at **step 80,000 of 110,000**
(wall-clock limit), so they are matched to each other but undertrained relative to
the headline runs. The injection-ON side has **n=1**. We could not add seeds: the
class allocation had 3,030 billing-minutes left and one training run at this
configuration costs ~3,600. This does not rescue the +5.60 — an underpowered test
is a reason to withdraw a claim, not to keep it.

**Update: a second injection-ON seed.** Trained afterwards on rented compute with
the same code, data and stopping point ([revision §4a](revision/README.md#4a-input-injection-matched-test-readme-2b-now-n--2-on-both-sides)),
it brings both arms to n = 2:

| NFE | injection OFF (s0, s1) | injection ON (s0, s1) | OFF mean | ON mean | delta |
|---|---|---|---|---|---|
| 1 | 75.7, 8.3 | 89.0, **82.7** | 42.00% | 85.85% | +43.85 |
| 61 | 97.1, 96.6 | 96.9, **94.9** | 96.85% | 95.90% | **−0.95** |

At the operating point the effect moves from +0.05 to −0.95, inside the seed
ranges, so the retraction stands. At NFE 1 both ON seeds lie above both OFF seeds,
which is the pattern described above. Two seeds per arm make it a consistent
observation, not an established effect.

#### What does survive

Recursion substituting for parameters — R-MDM's central claim — reproduces
cleanly, at **two independent training budgets**, with the comparison matched
inside each:

| budget | 32-layer feed-forward, 6.34M | recurrent 1 layer × 32, 212k | gain |
|---|---|---|---|
| batch 256, 120k steps | 92.30% (n=2) | **99.60%** (n=2) | **+7.30** at 30× fewer params |
| batch 64, 110k steps, injection off both sides | 81.70% (n=1) | **93.45%** (n=2) | **+11.75** at 30× fewer params |

### The state of the art, measured on our benchmark

[NCM](https://arxiv.org/abs/2610.14162) (Kumbong, Khare et al., 2026) reaches a
board in 12 function evaluations by generating a learned coarse-to-fine hierarchy
of discrete codes rather than by adding depth. Its Sudoku checkpoints are
published, so unlike R-MDM it can be *measured* here instead of cited.

| system | params | passes | board accuracy |
|---|---|---|---|
| **this work** | **212k** | 61 | **99.60%** |
| constraint propagation, corrected | – | – | 42.90% |
| NCM `sudoku-hard`, published checkpoint | 25M | 12 | **30.40%** |
| greedy MRV | – | – | 5.90% |
| NCM, **trained on our training split** (50,000 updates) | 25.5M + 14.9M codec | 12 | **3.90%** |

All five on the same 1,000 puzzles. The harness is in [`ncm/`](ncm/), and it
verifies the published export against its own fixtures before scoring anything.

#### NCM trained on our data

The published checkpoints never saw puzzles like ours, so we also trained NCM on
our split: the official modules (HazyResearch/ncm @ `af2cf6f`), randomly
initialised, trained by [`ncm/train_same_data.py`](ncm/train_same_data.py) on our
100,000 training puzzles. The first run stopped at 22,405 of 50,000 generator
updates; it was resumed from its saved model, optimizer and RNG state to the full
50,000, at batch 256 against the paper's 1,024. Full write-up:
[revision §1](revision/README.md#1-ncm-trained-on-our-data).

| test set | clues | published NCM | NCM on our data, 22,405 updates | NCM on our data, 50,000 updates | ours, 1 pass | ours, 61 passes |
|---|---|---|---|---|---|---|
| NCM `sudoku-easy` level | 40 | 99.1% | 94.2% | 96.3% | 100.0% | 100.0% |
| NCM `sudoku-medium` level | 35 | 96.1% | 71.2% | 79.8% | 100.0% | 99.9% |
| NCM `sudoku-hard` level | 30 | 86.6% | 26.7% | 36.6% | 99.9% | 99.9% |
| **our benchmark** | 21–28 | 30.4% | 2.2% | **3.9%** | 97.3% | **99.7%** |

The 40/35/30-clue sets are 1,000 puzzles each, made by
[`ncm/make_clue_sets.py`](ncm/make_clue_sets.py) with our sampler and uniqueness
check and disjoint from our training split. The published checkpoints reproduce
their paper's numbers on them (99.5 / 96.5 / 86.1 reported). Our model scores
99.9–100% at every NCM level, including NCM's own training distribution at
30 clues, from one pass.

Compute did not favour us. Measured with `torch.utils.flop_counter`
([`ncm/count_flops.py`](ncm/count_flops.py)), NCM trained on our data used
**0.94 EFLOP**, 4.5× our 0.21 EFLOP; the paper's batch-1,024 budget would be 18×.
At inference NCM costs 22.4 GFLOP per puzzle, ours 2.3 at one pass and 27.2 at
12 ([revision §3](revision/README.md#3-compute-measured)).

**What this does not show.** It is our training loop around the official modules,
not the authors' trainer, at a quarter of their batch size and one seed. It
removes the different-training-data confound, not every difference, and it does
not establish what NCM reaches with its authors' own recipe.

**This is not a claim to beat NCM.** Their checkpoints were trained on 30–40 clue
puzzles and ours carry 21–28, so they are evaluated well outside their training
distribution, at 25M parameters against our 212k. The reading that survives is
narrower and more useful: a published state-of-the-art model scores *below a
correct classical solver* on this benchmark, which is the strongest evidence we
have that the benchmark is hard rather than merely unfamiliar.

One architectural difference is worth noting. NCM overwrote a given clue on
**0.9%** of puzzles; ours cannot, because clue positions are excluded from the
set the decoder may fill.

### Margin over every measured baseline

| beaten | their score | ours | margin |
|---|---|---|---|
| constraint propagation (no search) | 42.90% | 99.60% | **2.3×** |
| greedy MRV | 5.90% | 99.60% | **17×** |
| feed-forward diffusion, 37.9M params | 88.35% | 99.60% | **+11.25 pts, 180× fewer params** |
| feed-forward, 32 distinct layers, 6.34M | 92.30% | 99.60% | **+7.30 pts, 30× fewer params** |

Every baseline in this table was **measured on our own test set**, not cited, and
every neural row was trained at **batch 256**, the same budget as the 99.60%.

#### A correction to the classical baseline

An earlier version of this table put constraint propagation at **3.00%** and the
margin over it at **33×**. That number was wrong, and the fault was ours.

Our propagation routine applied every hidden single it found against a single
candidate set. After the first write that set is stale, so the sweep could place
two of a digit in one unit; the next `candidates()` call then reported the
contradiction and the solver returned `None`, which the caller scored as a
failure. On this test set that happened on **875 of 1,000 puzzles**.

Fixed to commit one hidden single per sweep, the same routine solves **429/1000
= 42.90%**, and the margin is **2.3×** rather than 33×. The corrected solver
writes no cell that disagrees with the solution, repeats no digit in any unit
and overwrites no given clue anywhere in the test set. Two independent
implementations agree on 42.90%.

The saturation finding is unaffected — a strictly stronger solver still finishes
the SATNet split it already solved completely — and no neural number moves.

**Deliberately excluded:** our autoregressive prefix-LM (0.15%) and direct
recurrent classifier (11.72%). Both are **our** reimplementations of other
people's methods and both failed to reproduce their published results (footnote
¹). A "665× margin" over our own broken code would measure our implementation,
not our method, so it is not claimed. They remain in the results table above so
the failure is visible.

The only thing not beaten is full backtracking search (100%), which is exact
search rather than a learned model and needs 423 search nodes per puzzle on
average.

Against published specialised solvers the position is **comparable, not
superior**: 99.60% at 212k parameters against the Recurrent Transformer's 99.5%
at 211k — but on a clue distribution that excludes the hardest 17-clue instances
(§8). Same league, different test set.

## 3. Parameters against accuracy

![params](figures/sud_fig2_params.png)

The gap was never capacity. The 37.9M-parameter feed-forward denoiser has **180×
more parameters** than the recurrent model and scores **10.8 points worse**.
Solving a hard Sudoku takes tens of rounds of eliminate-propagate-repeat, and a
fixed 12-layer network cannot express thirty rounds at any width.

## 4. Ablation — what each ingredient is worth

![ablation](figures/sud_fig4_ablation.png)

**Compare only within a batch size.** An earlier version of this table pooled a
32-layer run at batch 256 with one at batch 64 into a single number that
belonged to neither — on the best-of-sweep figures then in use, 94.50% and
83.40% pooled to "88.95%", and then read the ladder off that number. Two
published conclusions came out of that artefact and both were wrong. They are
corrected below.

### At batch 256 (120k–150k steps)

| step | configuration | params | board | gain |
|---|---|---|---|---|
| baseline | feed-forward, d=512, 12 layers, 150k steps | 37.9M | 88.35% (n=2) | – |
| + depth, − width | feed-forward, d=128, 32 layers, 120k steps | 6.34M | 92.30% (n=2) | **+3.95** |
| + weight sharing | recurrent, d=128, 1 layer × 32, 120k steps | **212k** | **99.60%** (n=2) | **+7.30** |

**Parameters fall monotonically and accuracy rises monotonically**: 37.9M →
6.34M → 212k against 88.35% → 92.30% → 99.60%. The deeper model even trained for
*fewer* steps than the baseline it beats. Capacity was never the bottleneck;
iteration count is.

### At batch 64 (110k steps), injection off on both sides

| step | configuration | params | board | gain |
|---|---|---|---|---|
| baseline | feed-forward, d=128, 32 layers | 6.34M | 81.70% (n=1) | – |
| + weight sharing | recurrent, d=128, 1 layer × 32 | **212k** | **93.45%** (n=2) | **+11.75** |

### Two corrections to earlier versions of this table

- ~~"Depth alone is worth nothing — 12 to 32 layers gains 0.05 points."~~
  **Wrong, and backwards.** That 0.05 came from comparing against the pooled
  88.95%. At matched batch size the deeper, *narrower*, 6× smaller model gains
  **+5.60**.
- ~~"Input injection is worth +5.60."~~ **Retracted** — see §2b. In a matched test
  with R-MDM's step embedding present it is worth **+0.05**.

Both errors had the same cause: treating runs at different training budgets as
interchangeable seeds. `cfg_label` in `src/plot_sudoku.py` now makes batch size
part of a configuration's identity so the two cannot be pooled again.

Two further ablations on the full method:

| ingredient removed | board | cost |
|---|---|---|
| deep supervision (supervise only the last recurrence) | 97.30% | **−2.30** |
| schedule matching (plain MDLM objective) | 95.30% | **−4.30** |

At one pass each component is worth considerably more — deep supervision
**−4.00**, schedule matching **−10.00**, weight sharing **−25.30** — because
iteration at inference partly compensates for a weaker training signal, so a
61-pass comparison understates every ingredient.

Note the variance: at batch 256 the 32-layer row is **92.8 / 91.8** and the full
method **99.5 / 99.7**, the most stable configuration tested. The genuinely
unstable arm is the direct classifier, which spans 45.2 to 0.0.

## 5. Recurrence extrapolates past its training depth

![rsweep](figures/sud_fig3_rsweep.png)

Trained at R = 32, evaluated elsewhere with no retraining:

| R at inference | 1 | 2 | 4 | 8 | 16 | **32** | **64** | 128 |
|---|---|---|---|---|---|---|---|---|
| board accuracy | 0.10% | 5.40% | 48.40% | 82.00% | 92.40% | **98.30%** | **99.40%** | 99.10% / 39.70% |

Accuracy **improves past the depth it was trained at**, which is what deep
supervision predicts: each application is a valid one-step refinement, so the map
is iterable beyond where it was fit. Honest limit — **2× extrapolation is
reliable, 4× is not**: one seed holds 99.10% at R = 128, the other collapses to
39.70%.

## 5b. The model solving, and why the benchmark was rebuilt

![grids](figures/sud_fig5_grids.png)

Real model output on the three hardest held-out puzzles, at 1, 4, 16 and 61
denoising passes. Grey cells are given clues, red cells are wrong.

![recurrence](figures/sud_fig6_recurrence.png)

The same board as the shared block is applied more times. This is the iterative
refinement the method is built around, made visible rather than asserted.

![difficulty](figures/sud_fig7_difficulty.png)

Accuracy against puzzle difficulty, with sample size per point. **The curve is
flat at 99–100% across the whole 22–27 clue range**, against 42.9% for constraint
propagation on the same set. Two things follow, and the second is a limitation:
the model is uniformly strong across the difficulty range this benchmark spans,
and **the benchmark does not stress it** — we would need 17–21 clue puzzles, where
minimal-puzzle generation gets sharply more expensive, to find where it breaks.

![saturation](figures/sud_fig8_saturation.png)

Why the benchmark was generated rather than downloaded: search-free constraint
propagation solves **100%** of the standard SATNet split and **43%** of ours.
Published Sudoku results are hard to read without that figure: Ye et al. (2025)
report **100%** with 6M parameters on a split from Park's one-million-game
collection, giving neither its clue counts nor what a classical solver scores on
it.

## 6. The instructive failure: low loss, no capability

| baseline | final training loss | board accuracy |
|---|---|---|
| autoregressive prefix-LM | **0.0486** | 0.15% |
| direct classifier, all-cell supervision | **0.0722** | 11.72% |
| **recurrent diffusion (ours)** | 0.15 | **99.60%** |

Both non-diffusion baselines reach **lower training loss than our method and
solve almost nothing.** Autoregressive errors compound unrecoverably — it cannot
revise, and one wrong cell destroys the board. All-cell supervision is dominated
by copying the 24 given clues, so the loss looks excellent while the 57 blanks
stay unlearned. This is why board accuracy, not loss, is the metric.

## 7. Method

```
h ← E(x)                            token embedding
repeat R times:
    h ← h + E(x)                    input injection
    h ← Block(h)                    ONE weight-shared block
    record logits(h)                every application is supervised
loss = Σ_r w_r · CE(logits_r, x₀),  w_r = r/R
```

Implementation: `RecurrentDenoiser` in `src/model.py`, `recurrent_cond_loss` in
`src/diffusion.py`. Configuration d=128, 1 layer, 4 heads, R=32 training / 64
inference, chosen to match Yang et al. so the comparison isolates the diffusion
framing rather than scale.

**Schedule matching** (`--mode full`, the "full method" and "schedule-matched"
rows) changes only how the mask ratio is drawn. A *K*-pass decode queries the
model at mask ratios `{1, (K−1)/K, …, 1/K}` and always starts from the fully
masked board, `t = 1`. The standard MDLM objective draws `t ~ U(0,1)`, which puts
probability zero on `t = 1`. We draw `t` from that discrete set (`K = 8`) and add a
second, also deep-supervised, loss term at `t = 1` with weight `λ = 1`, so the
state every decode begins from is trained directly (cf. MDPO on the
training–inference divide). Replacing it with the plain MDLM objective costs
3.15 points (§4).

**Input injection** re-adds the token embedding at every recursion, on the
reasoning that the clue signal would otherwise decay through thirty applications
of the same block. **That reasoning is not supported by our own measurement**: in
a matched test it is worth +0.05 points once R-MDM's step embedding is present
(§2b). It is retained in the default configuration because the headline runs used
it, not because we can show it helps. **Deep supervision** forces each application
to be a valid one-step refinement rather than letting the stack learn one
entangled R-step function, and it is what makes R = 64 inference work after
R = 32 training (§5); unlike injection, it is load-bearing — removing it costs
2.30 points (99.60% → 97.30%, both n=2 at batch 256).

## 8. Published results and their distributions

| system | accuracy | puzzle distribution | params | reference |
|---|---|---|---|---|
| SATNet | 98.3% | SATNet split, ~36 clues | 618k | Wang et al., ICML 2019 |
| SATNet | 6.1% | RRN hard, 17 clues | 618k | via Yang et al. 2023 |
| RRN | 96.7% | RRN hard, 17 clues | 201k | Palm et al., NeurIPS 2018 |
| Recurrent Transformer | 99.5% | RRN, 17–34 clues | 211k | Yang et al., 2023 |
| Recurrent Transformer | 96.7% | RRN hardest, 17 clues | 211k | Yang et al., 2023 |
| **this work** | **99.60%** | **ours, 20–30 clues** | **212k** | — |
| **this work, zero-shot** | **99.91%** | RRN, 17–34 clues (18,000 test puzzles) | 212k | [revision §5](revision/README.md#5-the-rrn-benchmark) |
| **this work, zero-shot** | **99.30%** | RRN hardest, 17 clues (1,000) | 212k | [revision §5](revision/README.md#5-the-rrn-benchmark) |
| this work, trained on RRN | 99.88% | RRN, 17–34 clues (18,000 test puzzles) | 212k | [revision §5](revision/README.md#5-the-rrn-benchmark) |
| this work, trained on RRN | 98.80% | RRN hardest, 17 clues (1,000) | 212k | [revision §5](revision/README.md#5-the-rrn-benchmark) |
| HRM / TRM, trained on 1k Sudoku-Extreme | 55.0% / 87.4% | Sudoku-Extreme (423k) | 27M / 5M | Wang et al. 2025; Jolicoeur-Martineau 2025 |
| recurrent diffusion with persistent state | 99.90% | Sudoku-Extreme, full train split | – | Drozdova et al. 2026 |
| **this work, zero-shot** | **40.25%** | Sudoku-Extreme (10,000 sampled) | 212k | [revision §5b](revision/README.md#5b-sudoku-extreme-zero-shot) |

**Not directly comparable.** Our 20–30 clue range sits inside the Recurrent
Transformer's 17–34 range but excludes the hardest 17-clue instances. At matched
parameter count (212k vs 211k) the result is *competitive*. The SATNet split is
not used because constraint propagation alone solves 100% of it.

**On RRN's own test split** the comparison is closer. The `rec1-full-s0`
checkpoint, trained only on our 20–30 clue puzzles and never shown an RRN puzzle,
solves 99.91% of the 18,000 RRN test boards at 61 passes and 99.69% at one, and
99.30% of the 17-clue boards. Retrained on RRN's own 180k training puzzles with
the same recipe, it solves 99.88% and 98.80%: 22 failures against 16, no gain
from training on the benchmark's distribution (one seed each). Those are our
measurements set against their reported numbers; we did not rerun their models.

**On Sudoku-Extreme**, the benchmark HRM, TRM and the 2026 recursive-reasoning
work report on, the same checkpoint solves **40.25%** zero-shot (31.24% at one
pass). Most of those puzzles need backtracking search and none resemble our
training data; every published row there trained on Sudoku-Extreme. That is the
comparison that would place this method, and it has not been run. Scored with
[`ncm/eval_ours.py`](ncm/eval_ours.py) on arrays built by
[`ncm/convert_rrn.py`](ncm/convert_rrn.py).

## 9. Limitations

- **The recursive architecture is not our contribution.** It is established in
  [arXiv:2606.18022](https://arxiv.org/html/2606.18022v1). We reproduce it
  independently and extend it with input injection; the framing throughout
  reflects that.
- **No like-for-like comparison with R-MDM.** They evaluate on Shah et al.
  (2024); we generate our own minimal puzzles. The two numbers are not
  comparable and we do not compare them.

- **Distribution mismatch** with all published numbers (§8). Not a SOTA claim.
  Narrowed since: our model on RRN's own test split, and test sets at NCM's own
  clue counts ([revision §2, §5](revision/README.md)). Neither published model was
  rerun by us.
- **NCM trained on our data is our training loop** around the official modules,
  at batch 256 rather than the paper's 1,024, with one seed. It removes the
  training-data confound, not every difference.
- ~~Input injection is not separated from weight sharing.~~ ~~**Closed**: injection
  is worth +5.60.~~ **Reopened, then resolved against us.** The matched test (§2b)
  puts input injection at **+0.05** once R-MDM's step embedding is present, and
  at **−0.95** with a second seed per arm. The +5.60 was an artefact of a 4×
  batch-size difference between the two arms. The claim is withdrawn.
- **The direct-classifier reproduction failed** (31% vs 99.5% published). Not
  used as evidence; reported so the gap is visible. It is still unexplained; the
  comparison with the Recurrent Transformer now rests on its own benchmark instead
  (§8).
- ~~`feed-forward 32L` is n = 2 but highly unstable (94.5 / 83.4).~~ **Not a seed
  effect at all**: 94.5 is batch 256 and 83.4 is batch 64. They are two budgets,
  not two seeds, and pooling them produced the false "depth is worth nothing"
  conclusion (§4). At batch 256 it is now n = 2 (94.5, 94.5); at batch 64, n = 1.
- **Several arms are n = 1.** The injection-ON arm of §2b and the 32-layer @bs256
  arm now have second seeds ([revision §4](revision/README.md#4-additional-seeds));
  the second 32-layer seed reproduces the first seed's best-of-sweep 94.50%
  exactly, and the two agree to 92.8 / 91.8 at the fixed setting. Two seeds of one
  configuration differ by up to 67 points at NFE 1 and 0.5 at NFE 61, so low-NFE
  numbers in this report carry little information.
- **Compute exhausted.** 3,030 of 3,000,000 billing-minutes remained at the end;
  one further training run costs ~3,600. The revision experiments in
  [`revision/`](revision/README.md) ran afterwards on one rented A100, capped at
  $50.
- **Weights for 16 baseline and ablation runs no longer exist**, including both
  seeds of the 37.9M feed-forward baseline (`sudh-full-s0/s1`). They were deleted
  from scratch on 18 September; result files and training logs survive and are
  published ([revision §6](revision/README.md#6-weights-that-no-longer-exist)).
  The numbers stand, but these baselines cannot be scored on new test sets, which
  is why none of them appears on the RRN or clue-count sets.
- **Not trained on Sudoku-Extreme**, the benchmark current recursive reasoners
  (HRM, TRM) and diffusion solvers report on. Zero-shot the model solves 40.25%
  of a 10,000-puzzle sample, against 87.4% (TRM) to 99.90% (Drozdova et al.)
  for models trained on it ([revision §5b](revision/README.md#5b-sudoku-extreme-zero-shot)).
- Sudoku only. Whether recurrence transfers to other constraint families is
  untested here.

## Built from scratch — how to verify it in under a minute

Every model in this repository is randomly initialised and trained from zero.
No pretrained weights, no pretrained tokenizer, no pretrained embeddings, no
distillation from a pretrained teacher, at any stage. This is a hard constraint
on the project, so it is stated here in checkable form rather than as an
assurance.

| what | where | how to check |
|---|---|---|
| **Weights** are random, always | `src/model.py` — `self.apply(self._init)` | every `nn.Linear`/`nn.Embedding` gets `N(0, 0.02²)`; there is no other initialisation path |
| **No pretrained loader exists** | whole tree | `grep -rn "from_pretrained\|AutoModel\|AutoTokenizer\|torch.hub\|timm" src/` returns **nothing** |
| **The tokenizer is hand-written** | `src/sudoku.py` | `grep -n "class .*Tokenizer" src/*.py` — a literal symbol list built in-repo |
| **The Sudoku vocabulary is 10 symbols** | `src/sudoku.py:32` | digits `1`–`9` plus `[MASK]`; no vendored vocab file |
| **Downloads are data, never weights** | `src/sudoku.py` | the only URL in `src/` is the SATNet zip, a raw dataset |
| **The primary benchmark is generated** | `src/gen_hard_sudoku.py` | nothing is downloaded at all; puzzles come from a randomised backtracking fill |

The largest model here is 37.9M parameters and the headline model is **212k** —
small enough that from-scratch training is the only sensible choice, and small
enough to retrain end to end on one MIG slice of an A100.

## Datasets

**Primary — generated, not downloaded.** The standard split is saturated, so it
cannot discriminate between methods.

| dataset | role | source | size |
|---|---|---|---|
| **Hard Sudoku (this work)** | train + test | generated by `src/gen_hard_sudoku.py` | 100,000 train / 1,000 test, 20–30 clues |
| SATNet Sudoku | rejected after measurement | `https://powei.tw/sudoku.zip` (Wang et al., ICML 2019) | 9,000 / 1,000, 31–42 clues |
| Fixed-clue sets (revision) | test only | generated by `ncm/make_clue_sets.py` at 40 / 35 / 30 clues | 1,000 each |
| RRN `sudoku-hard` (revision) | zero-shot test, and retraining | Palm et al., NeurIPS 2018; link in `ncm/convert_rrn.py` | 180,000 / 18,000, 17–34 clues |

The SATNet split was downloaded, verified (all labels valid Sudoku, all clues
consistent, zero train/test overlap) and then **rejected**: search-free
constraint propagation solves **1000/1000** of its test set, so every competent
method scores ~100% and the benchmark measures nothing. That measurement is in
`src/sudoku_validate.py` and is the reason the hard benchmark exists.

Hard-Sudoku generation is fully specified: solutions come from a randomised
backtracking fill of an empty grid (≈6.7×10²¹ space), cells are removed in random
order, and a removal is kept **only if an exhaustive counter confirms the solution
is still unique**. Train and test solutions are disjoint even up to digit
relabelling. Training uses digit-relabelling augmentation, a genuine Sudoku
symmetry that leaves the constraint structure untouched.

## References

- *Recursive Scaling in Masked Diffusion Models (R-MDM).*
  [arXiv:2606.18022](https://arxiv.org/html/2606.18022v1) — **establishes the
  recursive weight-shared architecture with all-steps loss that this work
  reproduces.**
- Shah et al., 2024 — the 1.8M-board Sudoku dataset R-MDM evaluates on.
- Wang, Donti, Wilder, Kolter. *SATNet: Bridging deep learning and logical
  reasoning with a differentiable satisfiability solver.* ICML 2019.
- Palm, Paquet, Winther. *Recurrent Relational Networks.* NeurIPS 2018.
- Yang, Ishay, Lee. *Learning to Solve Constraint Satisfaction Problems with
  Recurrent Transformer.* ICLR 2023. [arXiv:2307.04895](https://arxiv.org/abs/2307.04895)
- Wang et al. *Hierarchical Reasoning Model.* 2025 — introduces Sudoku-Extreme.
- Jolicoeur-Martineau. *Less is More: Recursive Reasoning with Tiny Networks.*
  2025. [arXiv:2510.04871](https://arxiv.org/abs/2510.04871)
- Ye, Gong, Chen et al. *Beyond Autoregression: Discrete Diffusion for Complex
  Reasoning and Planning.* ICLR 2025.
  [arXiv:2410.14157](https://arxiv.org/abs/2410.14157) — 100% on Sudoku with 6M
  parameters, on a 100k/1k split from Park's one-million-game collection; clue
  counts are not stated and no search-free baseline is reported, so it is not
  comparable to the numbers here.
- Kim, Shah, Kontonis, Kakade, Chen. *Train for the Worst, Plan for the Best:
  Understanding Token Ordering in Masked Diffusions.* ICML 2025, PMLR
  267:30749-30768. [arXiv:2502.06768](https://arxiv.org/abs/2502.06768) —
  adaptive decoding order moves a pretrained MDM on Sudoku from under 7% to
  about 90%, which is why this repository fixes one decoding setting in advance.
- Drozdova et al. *Diffusion as a Training Curriculum for Timestep-Free Iterative
  Reasoning.* 2026. [arXiv:2609.01449](https://arxiv.org/abs/2609.01449)
- Casado Noguerales et al. *Binary Discrete Diffusion: Candidate-Set Diffusion for
  Logic and Planning Tasks.* 2026. [arXiv:2610.28543](https://arxiv.org/abs/2610.28543)
- Austin, Johnson, Ho, Tarlow, van den Berg. *Structured Denoising Diffusion
  Models in Discrete State-Spaces.* NeurIPS 2021.
- Sahoo et al. *Simple and Effective Masked Diffusion Language Models.* NeurIPS 2024.
- *MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language
  Models.* [arXiv:2508.13148](https://arxiv.org/html/2508.13148v1)

## 10. Reproducing

### Without retraining anything

`python reproduce.py` does all of the following in one run and checks the
results against this README. The individual commands are below for when only
one of them is wanted. `pip install -r requirements.txt` covers everything
either path needs.

```bash
curl -L -o forsai.tgz https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion/resolve/main/forsai.tgz
tar xzf forsai.tgz                      # -> data/sudoku_hard/ and runs/*/

# our model on the test set (seed 0 alone; 99.60% is the two-seed mean) -> 99.50%
python ncm/eval_ours.py --run runs/rec1-full-s0 --data data/sudoku_hard --passes 61     --out ncm/results/ours_rec_full_61.json

# the classical solvers on the same boards     -> 42.90%, 5.90%, 100%
python src/sudoku_compare.py --hard data/sudoku_hard --runs runs --pattern 'rec1-*'

# the published state of the art, checked against its own fixtures first
python ncm/verify_export.py sudoku-hard                       # -> VERIFIED
python ncm/run_ncm.py sudoku-hard --data data/sudoku_hard     --out ncm/results/ncm_hard_ours.json                      # -> 30.40%

# the figures, rebuilt from runs/*/result.json rather than hand-entered
python src/plot_sudoku.py
python ncm/difficulty_curve.py --set data/sudoku_hard     --result ncm/results/ncm_hard_ours.json     --ours ncm/results/ours_rec_full_61.json --same-set
```

A single puzzle, solved three ways side by side, is `python ncm/demo.py
--data data/sudoku_hard --run runs/rec1-full-s0 --ncm sudoku-hard --index 578`.

Two things to expect. The bundle ships one checkpoint per configuration, so
`sudoku_compare.py` re-decodes seed 0 and reports the rest from their result
files. And a fresh decode will not reproduce a published per-pass number to the
decimal: the decoder commits sampled tokens rather than argmax, and its commit
schedule depends on the evaluation batch size. The classical baselines are
deterministic and do reproduce exactly.

### From scratch

```bash
python src/gen_hard_sudoku.py --n_train 100000 --n_test 1000 --out data/sudoku_hard
python src/train_sudoku.py --recurrent --R 32 --R_infer 64 --mode full \
    --hard data/sudoku_hard --augment --d 128 --layers 1 --heads 4 \
    --bs 256 --steps 120000 --lr 3e-4 --out runs/rec
python src/sudoku_compare.py --hard data/sudoku_hard --runs runs --pattern 'rec*'
python src/plot_sudoku.py
```

**The matched R-MDM comparison of §2b.** Three arms differing in one component,
with their step embedding on both sides. `--step_embed` is R-MDM's per-loop
conditioning `f(h, ℓ, L)`; `--no_inject` turns off the component we tested:

```bash
for cfg in "--step_embed --no_inject --seed 0:rmdm-faithful-s0" \
           "--step_embed --no_inject --seed 1:rmdm-faithful-s1" \
           "--step_embed --seed 0:rmdm-both-s0"; do
  python src/train_sudoku.py ${cfg%%:*} --recurrent --R 32 --R_infer 64 \
      --mode full --hard data/sudoku_hard --augment --d 128 --layers 1 --heads 4 \
      --bs 64 --steps 110000 --lr 3e-4 --ckpt_every 8000 --out runs/${cfg##*:}
done
python src/eval_ckpt.py --hard data/sudoku_hard --runs runs   # reads ckpt.pt
python src/plot_rmdm.py                                       # -> sud_fig9_rmdm.png
```

`eval_ckpt.py` evaluates from `ckpt.pt` rather than `model.pt` because all three
of our runs hit the wall clock at step 80,000 and never reached the trainer's
evaluation block. **Keep the batch size identical across arms** — the retracted
+5.60 came from comparing arms trained at batch 256 and batch 64 (§4).

**The revision experiments** ([`revision/README.md`](revision/README.md)). NCM's
modules come from [HazyResearch/ncm](https://github.com/HazyResearch/ncm) at
`af2cf6f`; the RRN zip is linked in [`ncm/convert_rrn.py`](ncm/convert_rrn.py).

```bash
# NCM trained on our split (add --resume-from <run> to continue a stopped run)
python ncm/train_same_data.py --upstream ../ncm --data data/sudoku_hard \
    --out runs/ncm-same-data-s0 --batch 256 --micro-batch 64 --train-until "$DEADLINE"
for c in 40 35 30; do                                   # test sets at NCM's clue counts
  python ncm/make_clue_sets.py --clues $c --n 1000 --out data/sudoku_c$c \
      --train_sol data/sudoku_hard/train_sol.npy
  python ncm/eval_same_data.py --upstream ../ncm --run runs/ncm-same-data-s0 \
      --data data/sudoku_c$c --out revision/clue_sets/results/ncm_same_data_c$c.json
  python ncm/eval_ours.py --run runs/rec1-full-s0 --data data/sudoku_c$c --passes 61 --device cuda
done
python ncm/count_flops.py --upstream ../ncm --ours runs/rec1-full-s0 \
    --ncm-config runs/ncm-same-data-s0/config.yaml --data data/sudoku_hard \
    --out revision/compute/compute_flops.json
# RRN benchmark: zero-shot, then trained on RRN's split
python ncm/convert_rrn.py --src sudoku-hard --out data/rrn
python ncm/eval_ours.py --run runs/rec1-full-s0 --data data/rrn --passes 61 --device cuda
python src/train_sudoku.py --recurrent --R 32 --R_infer 64 --mode full --pe ape \
    --hard data/rrn --augment --d 128 --layers 1 --heads 4 --bs 256 --steps 120000 \
    --lr 3e-4 --warmup 3000 --K 8 --lam 1.0 --seed 0 --skip_final_eval --out runs/rrn-rec1-full-s0
python ncm/eval_ours.py --run runs/rrn-rec1-full-s0 --data data/rrn --passes 61 --device cuda
# Sudoku-Extreme, zero-shot (download line in ncm/convert_sudoku_extreme.py)
python ncm/convert_sudoku_extreme.py ext/sudoku-extreme/test.csv data/sx10k 10000
python ncm/eval_ours.py --run runs/rec1-full-s0 --data data/sx10k --passes 61 --device cuda
python revision/build_readme.py revision                # tables, from the JSON files
```
