---
license: apache-2.0
tags:
  - masked-diffusion
  - discrete-diffusion
  - constraint-satisfaction
  - sudoku
  - recurrent-transformer
  - from-scratch
---

# Recursive Masked Diffusion on Sudoku

**Constraint propagation is an iterative algorithm; masked diffusion models are
trained as fixed-depth denoisers. Making the denoiser recurrent — one
weight-shared block applied many times, supervised at every application —
reaches 99.60% on hard Sudoku with 212k parameters, where a 37.9M-parameter
feed-forward denoiser reaches 88.35%.**

Every learned figure here is quoted at one decoding setting fixed in advance,
61 denoising passes, averaged over seeds — not at the best of a sweep chosen on
the test set, which is how earlier versions reached 99.70%.

Trained from scratch. No pretrained weights, no pretrained tokenizer.

Code: https://github.com/GIND123/MSML612

## Revision experiments (December 2026)

Run in response to reviewer comments; full write-up, weights, test sets and logs
in [`revision/`](https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion/tree/main/revision)
([README](https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion/blob/main/revision/README.md)).

| question | result |
|---|---|
| NCM **trained on our data**, to its full 50,000 generator updates | **3.9%** on our test set, against our 99.60%, with 4.5× our training compute |
| Published NCM at its **own** clue counts (40 / 35 / 30) | 99.1 / 96.1 / 86.6%; ours 100.0 / 99.9 / 99.9% |
| Our model **zero-shot on the RRN benchmark** (18,000 puzzles, 17–34 clues) | **99.91%** at 61 passes, 99.69% at one; retrained on RRN, 99.88%. Recurrent Transformer reports 99.5% trained on RRN |
| Second seed of the injection-ON arm | injection worth −0.95 at the operating point (was +0.05 at n=1); retraction stands |
| Second seed of the 32-layer feed-forward arm | 92.30% at the fixed setting (n=2) |
| Our model **zero-shot on Sudoku-Extreme** (10,000 sampled puzzles) | 40.25%; models trained on it report 87.4% (TRM) to 99.90% (Drozdova et al., 2026). Not trained on it here |

## Benchmark

1,000 held-out minimal Sudoku puzzles, 20–30 clues (mean 24.4). Uniqueness
verified after **every** cell removal; train/test solutions disjoint even up to
digit relabelling. Metric: board accuracy, all 81 cells correct.

## Results

| method | params | 1 pass | best |
|---|---|---|---|
| constraint propagation (no search)† | – | – | 42.90% |
| greedy MRV | – | – | 5.90% |
| autoregressive prefix-LM | 2.4M | – | 0.15% |
| direct recurrent classifier* | 212k | 14.30% | 11.72% |
| recurrent, no input injection (batch 64) | 212k | – | 94.10% |
| feed-forward diffusion, MDLM | 37.9M | 4.40% | 88.15% |
| feed-forward diffusion, schedule-matched | 37.9M | 40.10% | 88.35% |
| 32 distinct layers, no weight sharing (n=2) | 6.34M | 72.05% | 92.30% |
| recurrent diffusion, MDLM | 212k | 87.35% | 95.30% |
| recurrent, no deep supervision | 212k | 93.35% | 97.30% |
| **recurrent diffusion, full method** | **212k** | **97.35%** | **99.60%** |
| full backtracking search | – | – | 100% (423 nodes) |

\* Our reimplementation of the published recurrent classifier reaches 11.72%
against their reported 99.5%. **That is a failed reproduction on our side, not
evidence against their method**, and it is not used as a comparison.

† An earlier version of this card gave 3.00%. Our solver had a bug (it could place
a digit twice in one unit); fixed, it solves 42.90%. See the GitHub README §2.

## Ablations

**Compare only within a batch size.** An earlier version of this card pooled a
32-layer run at batch 256 with one at batch 64, which on the best-of-sweep
figures then in use were 94.50% and 83.40%, into a single
"88.95%", and drew two conclusions from the artefact. Both were wrong and are
corrected here.

**At batch 256:**

| step | params | board | gain |
|---|---|---|---|
| feed-forward, d=512, 12 layers | 37.9M | 88.35% (n=2) | – |
| feed-forward, d=128, 32 layers | 6.34M | 92.30% (n=2) | **+3.95** |
| + weight sharing, d=128, 1 layer × 32 | **212k** | **99.60%** (n=2) | **+7.30** |

Parameters fall monotonically, accuracy rises monotonically: 37.9M → 6.34M →
212k against 88.35% → 92.30% → 99.60%.

**At batch 64, injection off on both sides:**

| step | params | board | gain |
|---|---|---|---|
| feed-forward, d=128, 32 layers | 6.34M | 83.40% (n=1) | – |
| + weight sharing | **212k** | **94.10%** (n=2) | **+10.70** |

**Corrections.** ~~"Depth alone is worth nothing (+0.05)"~~ — wrong and backwards;
at matched batch size the deeper, narrower, 6× smaller model gains **+5.60**.
~~"Input injection is worth +5.60"~~ — **retracted**, see below.

Removing either from the full method: deep supervision **−1.95**, schedule
matching **−3.15**.

## Recurrence extrapolates past its training depth

Trained at R = 32, evaluated elsewhere without retraining:

| R | 1 | 4 | 8 | 16 | **32** | **64** | 128 |
|---|---|---|---|---|---|---|---|
| board | 0.10% | 48.40% | 82.00% | 92.40% | **98.30%** | **99.40%** | 99.10% / 39.70% |

2× extrapolation is reliable; 4× collapses on one seed.

## The instructive failure

Both non-diffusion baselines reach **lower training loss** than our method and
solve almost nothing — AR at 0.0486 loss gives 0.15% boards, direct all-cell
supervision at 0.0722 gives 55%. AR's errors compound unrecoverably; all-cell
supervision is dominated by copying the given clues. Low loss, no capability.

## Honest limits

- Published comparison is across **different puzzle distributions**: our 20–30
  clue range sits inside the Recurrent Transformer's 17–34 but excludes the
  hardest 17-clue instances, so 99.60% at 212k reads as *competitive with* their
  99.5% at 211k, not better. On RRN's own test split, zero-shot, the same
  checkpoint scores 99.91% (`revision/`); that is our measurement against their
  reported number, not a rerun of their model.
- **Input injection is retracted as a contribution.** In a matched test —
  identical architecture, batch, and step count, with R-MDM's step embedding on
  both sides — it is worth **+0.05 points** (96.85% → 96.90%, best decode). The
  previously claimed +5.60 compared an injection-ON arm at batch 256 against an
  injection-OFF arm at batch 64; it measured batch size. The single injection-ON
  seed lands inside the two-seed injection-OFF range at five of six decoding
  budgets. All three arms stopped at step 80k of 110k on a wall-clock limit, and
  the ON side is n=1; we could not add seeds, as the allocation had 3,030
  billing-minutes left against ~3,600 for one run. A second ON seed, trained
  later on rented compute (`revision/`), moves the effect to −0.95.
- **Not trained on Sudoku-Extreme**, the benchmark HRM, TRM and current diffusion
  solvers use. Zero-shot it solves 40.25%, far below models trained on it.
- The SATNet split is not used: constraint propagation alone solves 100% of it.

## Verification

`python reproduce.py` downloads the test set and checkpoints and re-measures every
system on the same 1,000 puzzles, printing each result beside the reported one:

```
  ok  constraint propagation, no search       42.90%   reported  42.90%
  ok  greedy MRV, one sweep                    5.90%   reported   5.90%
  ok  full backtracking search               100.00%   reported 100.00%   423 nodes/puzzle
  ok  ours, 1 pass                            97.30%   reported  97.35%   212k params
  ok  ours, 61 passes                         99.50%   reported  99.60%   212k params
  ok  NCM sudoku-hard                         30.50%   reported  30.40%   12 levels

  6 of 6 measurements matched the reported figures within 1.0 points.
```

The diffusion decoders commit sampled tokens rather than the argmax, so they move
by a few tenths between runs; the classical solvers are deterministic.
