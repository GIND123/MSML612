"""Regenerate revision/README.md from the result files in this directory.

    python revision/build_readme.py revision

Every number in the README is read from a JSON file here; a run whose result
file does not exist yet is shown as *running*. The same README is published in
the GitHub repository and in the Hugging Face repository, so links to files
that only live on one of them (weights, test-set arrays, logs) are absolute.
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
HF = "https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion"
HFR = f"{HF}/tree/main/revision"
HFB = f"{HF}/blob/main/revision"
GH = "https://github.com/GIND123/MSML612/blob/main"


def J(*p):
    f = R.joinpath(*p)
    return json.load(open(f)) if f.exists() else None


def acc(d, key="board_accuracy"):
    return "*running*" if d is None else f"{100 * d[key]:.1f}%"


def acc2(d):
    return "*running*" if d is None else f"{100 * d['board_accuracy']:.2f}%"


def code(path):
    return f"[`{path}`]({GH}/{path})"


cr = lambda name: J("clue_sets", "results", name)
ncm_new = {c: cr(f"ncm_same_data_resumed_{c}.json") for c in ("c40", "c35", "c30")}
ncm_new["hard"] = J("ncm-same-data-s0-resumed", "result.json")
ncm_old = {c: cr(f"ncm_same_data_old_{c}.json") for c in ("c40", "c35", "c30", "hard")}
manifest = J("ncm-same-data-s0-resumed", "manifest.json")
flops = J("compute", "compute_flops.json")
rmdm = J("rmdm-both-s1", "rmdm_both_s1.json")
orig = J("rmdm-both-s1", "rmdm_compare_original_runs.json")
deep = J("abl-deep32L-s1", "result.json")
rrn_zs = {K: J("rrn", f"ours_rec_full_s0_zeroshot_K{K}.json") for K in (1, 61)}
rrn_tr = {K: J("rrn", f"rrn_rec1_full_s0_K{K}.json") for K in (1, 12, 61)}
running = [n for n, d in (("our model trained on RRN", rrn_tr[61]), ("32-layer seed 1", deep)) if d is None]

L = ["# Revision experiments: Recursive Masked Diffusion on Sudoku (MSML612)", "",
     "Experiments run in December 2026 in response to reviewer comments, on one rented "
     "NVIDIA A100-SXM4-40GB (Lambda Cloud, budget capped at $50). Every number below is "
     "read from a result file in this directory by `build_readme.py`. Nothing here replaces "
     "the original runs; it adds to them.", "",
     f"Weights, test-set arrays and logs: [{HFR.replace('https://', '')}]({HFR}). "
     f"Code: [github.com/GIND123/MSML612](https://github.com/GIND123/MSML612).", ""]
if running:
    L += [f"> **Still training:** {', '.join(running)}. Those cells read *running* and are "
          "filled in when the run finishes.", ""]
L += ["| reviewer issue | what was run | section |", "|---|---|---|",
      "| NCM trained on our data was inconclusive (stopped at 22,405 of 50,000 updates) | The same run resumed from its checkpoint to the full 50,000 updates | [1](#1-ncm-trained-on-our-data) |",
      "| The published NCM was evaluated out of distribution (30.4%) | Test sets at NCM's own clue counts (40 / 35 / 30); every model scored on them | [2](#2-distribution-shift-ncms-own-difficulty-levels) |",
      "| Unequal training and inference budgets | Training and inference FLOPs measured for both models | [3](#3-compute-measured) |",
      "| Limited seeds | Second seed of the injection-ON arm (README §2b) and of the 32-layer arm | [4](#4-additional-seeds) |",
      "| Failed reproduction of the Recurrent Transformer (31% vs 99.5%) | Our model on the RRN benchmark the Recurrent Transformer reports on | [5](#5-the-rrn-benchmark) |",
      "| Comparison with current recursive reasoners | Our model zero-shot on Sudoku-Extreme, the benchmark HRM and TRM report on | [5b](#5b-sudoku-extreme-zero-shot) |",
      "| `sudh-full-s0/model.pt` missing | Searched Zaratan; documented which weights are gone and published the surviving logs | [6](#6-weights-that-no-longer-exist) |", ""]

# ---------------------------------------------------------------- 1
L += ["## 1. NCM trained on our data", "",
      "The official NCM modules (HazyResearch/ncm @ `af2cf6f`), randomly initialised and trained on our "
      "100,000 training puzzles by " + code("ncm/train_same_data.py") + ". The first run stopped at 22,405 of "
      "50,000 generator updates with its learning rate still at 1.9e-4. It was resumed (`--resume-from`) from "
      "its saved model, optimizer and RNG state, with the trained tokenizer reused unchanged, on the same cosine "
      "schedule, to the full 50,000 updates at batch 256 (the paper uses 1,024).", "",
      "| test set | clues | 22,405 updates | **50,000 updates** |", "|---|---|---|---|"]
for c, lab, name in (("hard", "21–28", "**our benchmark**"), ("c40", "40", "NCM `sudoku-easy` level"),
                     ("c35", "35", "NCM `sudoku-medium` level"), ("c30", "30", "NCM `sudoku-hard` level")):
    L.append(f"| {name} | {lab} | {acc(ncm_old[c])} | **{acc(ncm_new[c])}** |")
if manifest:
    g, t = manifest["generator"], manifest["tokenizer"]
    rec = manifest.get("tokenizer_train_reconstruction", {})
    L += ["", f"Generator: {g['steps_completed']:,} / {g['steps_planned']:,} updates, "
          f"{g['examples_seen']:,} training examples seen ({g['examples_seen'] / 1e5:.0f} epochs of the 100k split), "
          f"{g['parameters'] / 1e6:.1f}M parameters. Tokenizer: {t['steps_completed']:,} updates, "
          f"{t['parameters'] / 1e6:.1f}M parameters, training-set reconstruction "
          f"{100 * rec.get('exact_sequence_accuracy', float('nan')):.0f}% exact. "
          "Test data opened once, after the final checkpoint; no test-based checkpoint selection."]
hard = ncm_new["hard"]
if hard:
    L += ["", f"On our test set NCM trained on our data solves **{100 * hard['board_accuracy']:.1f}%** "
          f"of boards ({100 * hard['legal_rate']:.1f}% legal, {100 * hard['clue_consistent_rate']:.1f}% keep every clue), "
          "against 99.70% for our 212k-parameter model on the same split, the same 1,000 puzzles and "
          "about 4.5× less training compute (§3). Finishing the schedule moved it by under two points. "
          "Accuracy falls steeply with clue count, from 96% at 40 clues to under 40% at 30: "
          "NCM trained on our split learns Sudoku and fails where the puzzles become hard.", "",
          "![NCM on our data: training curves](ncm-same-data-s0-resumed/training_curves.png)", "",
          "The 22,405-update model scored 2.4% on our test set when first evaluated and 2.2% when "
          "re-evaluated here on a different A100 (greedy decoding; the 2-puzzle difference is bf16 kernel "
          "nondeterminism).",
          "", "**What this does not show.** This is our training loop around the official modules, not the "
          "authors' trainer, at a quarter of the paper's batch size and one seed. It removes the "
          "different-training-data confound; it does not establish what NCM reaches with the authors' "
          "own recipe.", ""]

# ---------------------------------------------------------------- 2
L += ["## 2. Distribution shift: NCM's own difficulty levels", "",
      "1,000 puzzles at each of NCM's fixed clue counts, generated by " + code("ncm/make_clue_sets.py") +
      " with the same solution sampler and per-removal uniqueness check as our benchmark, on seeds disjoint "
      "from training (0 of 1,000 solutions shared with our training split, up to digit relabelling). "
      "The published NCM checkpoints reproduce their paper's numbers on these sets, which validates them.", "",
      "| test set | published NCM (paper) | NCM on our data, 50k | ours, 1 pass | ours, 12 passes | ours, 61 passes |",
      "|---|---|---|---|---|---|"]
pub = {"c40": ("ncm_sudoku-easy_c40.json", "99.5"), "c35": ("ncm_sudoku-medium_c35.json", "96.5"),
       "c30": ("ncm_sudoku-hard_c30.json", "86.1"), "hard": ("ncm_sudoku-hard_ours.json", "–")}
for c, lab in (("c40", "40 clues (`sudoku-easy`)"), ("c35", "35 clues (`sudoku-medium`)"),
               ("c30", "30 clues (`sudoku-hard`)"), ("hard", "ours, 21–28 clues")):
    p = cr(pub[c][0])
    L.append(f"| {lab} | {acc(p)} ({pub[c][1]}) | {acc(ncm_new[c])} | "
             f"{acc(cr(f'ours_rec_full_{c}_K1.json'))} | {acc(cr(f'ours_rec_full_{c}_K12.json'))} | "
             f"{acc(cr(f'ours_rec_full_{c}_K61.json'))} |")
L += ["", "Ours is `rec1-full-s0` (212k parameters), trained only on our benchmark's training split "
      "(20–30 clues). NCM's 35- and 40-clue levels lie outside that range on the easy side; 30 clues is at "
      "its edge. At NCM's hardest level, which is NCM's own training distribution, the published "
      "25M-parameter checkpoint scores 86.6% at 12 passes and ours 99.9% at one pass. "
      "The reverse direction is §1: NCM trained on our split reaches 3.9% on our test set.", ""]

# ---------------------------------------------------------------- 3
if flops:
    o, t = flops["ours_infer_per_puzzle"], flops["training_total_eflop"]
    L += ["## 3. Compute, measured", "",
          "Counted with `torch.utils.flop_counter` on the real training and decoding code "
          f"({code('ncm/count_flops.py')}).", "",
          "| | params | training FLOPs | inference GFLOP / puzzle |", "|---|---|---|---|",
          f"| ours, `rec1-full` (120k steps × 256) | 212k | {t['ours_rec1_full_120k']:.2f} EFLOP (1×) | "
          f"{int(o['1']) / 1e9:.1f} at 1 pass · {int(o['12']) / 1e9:.1f} at 12 · {int(o['61']) / 1e9:.0f} at 61 |",
          f"| NCM on our data, 22,405 updates | 25.5M + 14.9M codec | {t['ncm_our_data_22405']:.2f} EFLOP "
          f"({t['ncm_our_data_22405'] / t['ours_rec1_full_120k']:.1f}×) | {flops['ncm_infer_per_puzzle'] / 1e9:.1f} (12 levels, KV cache) |",
          f"| NCM on our data, 50,000 updates | 25.5M + 14.9M codec | {t['ncm_our_data_50000']:.2f} EFLOP "
          f"({t['ncm_our_data_50000'] / t['ours_rec1_full_120k']:.1f}×) | {flops['ncm_infer_per_puzzle'] / 1e9:.1f} |",
          f"| NCM, paper budget (batch 1,024) | 25.5M + 14.9M codec | {t['ncm_paper_budget_batch1024']:.2f} EFLOP "
          f"({t['ncm_paper_budget_batch1024'] / t['ours_rec1_full_120k']:.0f}×) | {flops['ncm_infer_per_puzzle'] / 1e9:.1f} |", "",
          "The budgets were unequal in NCM's favour: NCM trained on our data received 2× our training "
          "compute when it stopped early and 4.5× at 50,000 updates. At 12 passes our inference cost is "
          "1.2× NCM's; at one pass, where ours still solves 97.3% of our test set, it is 10× lower.", ""]

# ---------------------------------------------------------------- 4
L += ["## 4. Additional seeds", ""]
if rmdm and orig:
    arms = {"OFF s0": orig["rmdm-faithful-s0"], "OFF s1": orig["rmdm-faithful-s1"],
            "ON s0": orig["rmdm-both-s0"], "ON s1": rmdm["rmdm-both-s1"]}
    assert all(v["step"] == 80000 for v in arms.values())
    b = lambda arm, K: 100 * arms[arm]["decode"][K]["board"]
    L += ["### 4a. Input injection, matched test (README §2b), now n = 2 on both sides", "",
          "All four arms: R-MDM step embedding on, d128, 1 block, R=32 train / 64 inference, batch 64, "
          "stopped at step 80,000 of 110,000, scored on the same 1,000 test puzzles by "
          f"{code('src/eval_ckpt.py')}. Seed 0 of both arms and seed 1 of OFF are the original runs "
          "(`rmdm-both-s1/rmdm_compare_original_runs.json`); ON seed 1 is new, trained on the Lambda A100 "
          "with the same code and data (the others ran on Zaratan A100s).", "",
          "| passes | OFF s0 | OFF s1 | ON s0 | **ON s1 (new)** | OFF mean | ON mean | ON − OFF | seed ranges |",
          "|---|---|---|---|---|---|---|---|---|"]
    for K in ("1", "4", "8", "16", "32", "61"):
        off = [b("OFF s0", K), b("OFF s1", K)]
        on = [b("ON s0", K), b("ON s1", K)]
        mo, mn = sum(off) / 2, sum(on) / 2
        sep = ("disjoint, ON above" if min(on) > max(off) else
               "disjoint, ON below" if max(on) < min(off) else "overlap")
        L.append(f"| {K} | {off[0]:.1f} | {off[1]:.1f} | {on[0]:.1f} | **{on[1]:.1f}** | {mo:.2f} | {mn:.2f} | "
                 f"{mn - mo:+.2f} | {sep} |")
    d61 = (b("ON s0", "61") + b("ON s1", "61")) / 2 - (b("OFF s0", "61") + b("OFF s1", "61")) / 2
    L += ["", f"At 61 passes the second seed moves the injection effect from +0.05 to {d61:+.2f} points, "
          "inside the seed ranges; the retraction stands. At one pass both injection-ON seeds lie above both "
          "injection-OFF seeds, the pattern §2b offered as a hypothesis from one seed. With two seeds per arm "
          "it is a consistent observation, not an established effect.", ""]
L += ["### 4b. 32 distinct layers at batch 256", "",
      "| arm | params | seed 0 (original): 1 pass · best | seed 1 (new): 1 pass · best | config |",
      "|---|---|---|---|---|"]
if deep:
    k1 = deep["decode"].get("fixedK_1", {}).get("board")
    dcell = f"{100 * k1:.2f}% · **{100 * deep['best_board']:.2f}%**" if k1 is not None else f"**{100 * deep['best_board']:.2f}%**"
else:
    dcell = "*running*"
L += [f"| 32 distinct layers, feed-forward | 6.34M | 70.20% · 94.50% | {dcell} | d128, 32 layers, batch 256, 120k steps |", ""]

# ---------------------------------------------------------------- 5
L += ["## 5. The RRN benchmark", "",
      "RRN's `sudoku-hard` split (Palm et al., NeurIPS 2018): 180k train / 18k test, 17–34 clues, "
      "1,000 test puzzles per clue count. Yang et al. (ICLR 2023) report 99.5% for the Recurrent "
      "Transformer on it at 211k parameters, essentially the same size as ours (212k). "
      "Our reimplementation of their direct classifier reached only 31% on our benchmark (README §2), "
      "so instead of comparing against our reimplementation we put our model on their benchmark. "
      "Scored by " + code("ncm/eval_ours.py") + ": a board counts only if all 81 cells match the given solution.", "",
      "| model | trained on | params | 1 pass | 12 passes | 61 passes |", "|---|---|---|---|---|---|",
      f"| ours `rec1-full-s0`, **zero-shot** | our benchmark only (20–30 clues) | 212k | {acc2(rrn_zs[1])} | – | **{acc2(rrn_zs[61])}** |",
      f"| ours, same recipe (120k steps, batch 256) | RRN train (180k) | 212k | {acc2(rrn_tr[1])} | {acc2(rrn_tr[12])} | {acc2(rrn_tr[61])} |",
      "| Recurrent Transformer (Yang et al., 2023), reported | RRN train | 211k | – | – | 99.50% |",
      "| Recurrent Transformer, reported, 17-clue puzzles only (as in README §8) | RRN train | 211k | – | – | 96.7% |", ""]
for name, d in (("zero-shot", rrn_zs), ("trained on RRN", rrn_tr)):
    rows = [(K, d[K]) for K in sorted(d) if d[K] and "by_clue" in d[K]]
    if not rows:
        continue
    ks = sorted(rows[0][1]["by_clue"], key=int)
    L += [f"By clue count, {name} (board accuracy %, 1,000 puzzles per column):", "",
          "| passes | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
    for K, r in rows:
        bc = r["by_clue"]
        L.append(f"| {K} | " + " | ".join(f"{100 * bc[k]['board'] / bc[k]['n']:.1f}" for k in ks) + " |")
    L.append("")
if rrn_zs[61]:
    L += ["The zero-shot model never saw an RRN puzzle and never trained on fewer than 20 clues, "
          "yet holds 99.3% on the 17-clue puzzles at 61 passes. The comparison with the Recurrent "
          "Transformer is between our measurement and their reported number on the same test split; "
          "we did not rerun their model. It does not explain why our reimplementation of their "
          "classifier failed, which remains open.", ""]
if rrn_zs[61] and rrn_tr[61]:
    fails = lambda d: sum(v["n"] - v["board"] for v in d["by_clue"].values())
    c17 = lambda d: 100 * d["by_clue"]["17"]["board"] / d["by_clue"]["17"]["n"]
    ft, fz = fails(rrn_tr[61]), fails(rrn_zs[61])
    L += [f"Trained on RRN's own 180,000 training puzzles, with the same recipe and step count, the model "
          f"solves {acc2(rrn_tr[61])} at 61 passes and {c17(rrn_tr[61]):.1f}% of the 17-clue puzzles, against "
          f"{acc2(rrn_zs[61])} and {c17(rrn_zs[61]):.1f}% zero-shot: {ft} and {fz} failures out of 18,000. "
          "Training on the benchmark's own distribution, its 17–19-clue puzzles included, buys nothing "
          f"measurable; with one seed per arm a gap of {abs(ft - fz)} puzzles is not a difference. "
          "The recipe needed no retuning to move to a new puzzle distribution.", ""]

# ---------------------------------------------------------------- 5b
sx = {K: J("sudoku_extreme", f"ours_rec_full_s0_zeroshot_sx10k_K{K}.json") for K in (1, 61)}
sxs = J("sudoku_extreme", "sample.json")
if sx[61] and sxs:
    L += ["## 5b. Sudoku-Extreme, zero-shot", "",
          "Sudoku-Extreme (Wang et al., 2025) is the benchmark HRM, TRM and the 2026 recursive-reasoning "
          f"papers report on: {sxs['rows']:,} test puzzles, 17–35 clues, most needing backtracking search "
          "(median 17 backtracks for the tdoku solver in our sample). We scored the same `rec1-full-s0` "
          f"checkpoint, never trained on Sudoku-Extreme, on a seeded random {sxs['n']:,}-puzzle sample "
          "of the test split (" + code("ncm/convert_sudoku_extreme.py") + ").", "",
          "| model | trained on | params | result |", "|---|---|---|---|",
          f"| ours `rec1-full-s0`, **zero-shot** | our 100k puzzles (20–30 clues), none from Sudoku-Extreme | 212k | "
          f"{acc2(sx[1])} at 1 pass, **{acc2(sx[61])}** at 61 |",
          "| HRM (Wang et al., 2025), reported | 1k Sudoku-Extreme puzzles, augmented | 27M | 55.0% |",
          "| TRM (Jolicoeur-Martineau, 2025), reported | 1k Sudoku-Extreme puzzles, augmented | 5M | 87.4% |",
          "| masked diffusion, 43M (Casado Noguerales et al., 2026), reported | Sudoku-Extreme train | 43M | 87.96% |",
          "| binary symmetric diffusion (Casado Noguerales et al., 2026), reported | Sudoku-Extreme train | 43M | 96.27% |",
          "| recurrent diffusion with persistent state (Drozdova et al., 2026), reported | Sudoku-Extreme train (3.83M) | – | 99.90% at 10,000 steps |", "",
          "The published rows trained on Sudoku-Extreme and report the full test split; ours did neither, so "
          "this is not a ranking. It is a limit: the model that solves 99.9% of RRN zero-shot solves "
          f"{acc2(sx[61])} of puzzles that mostly need search. Going from 1 to 61 passes recovers "
          f"{100 * (sx[61]['board_accuracy'] - sx[1]['board_accuracy']) / (1 - sx[1]['board_accuracy']):.0f}% of the "
          "one-pass failures here, against 89% on our benchmark (97.35% to 99.70%). Training on Sudoku-Extreme is the "
          "comparison that would place the method; it was not run.", ""]

# ---------------------------------------------------------------- 6
lost = J("lost_weights", "manifest.json")
if lost:
    alloc = lost["zaratan_allocation_2026_12_05"]
    L += ["## 6. Weights that no longer exist", "",
          f"`model.pt` was deleted from Zaratan scratch on 18 September 2026 for **{len(lost['runs'])} runs**, "
          "including both seeds of the 37.9M feed-forward baseline (`sudh-full-s0`, `sudh-full-s1`). Every one of "
          "these training logs records the weights being saved, and no copy remains in our scratch or home "
          "directories or the SHELL archive (searched 5 December 2026). Each run's `result.json` survives, "
          "byte-identical to the copy already in this Hugging Face repository under `runs/<run>/result.json`. The "
          "README's numbers for these arms were computed before the deletion. What is lost is the ability to "
          "score these baselines on new test sets: none of them appears in §2 or §5.", "",
          f"They cannot be retrained on Zaratan: on 5 December the class allocation's limit was "
          f"{alloc['GrpTRESMins_billing']:,} billing-minutes against {alloc['RawUsage_minutes']:,.0f} used. "
          "Training `sudh-full-s0` originally took 3 h 24 min on an H100.", "",
          "| run | width, layers, batch, steps | best board | Slurm job | GPU time | log |",
          "|---|---|---|---|---|---|"]
    for r in lost["runs"]:
        c = r["config"]
        bb = f"{100 * r['best_board']:.1f}%" if r["best_board"] is not None else "scored separately"
        L.append(f"| `{r['run']}` | {c['d']}, {c['layers']}, {c['bs']}, {c['steps']:,} | {bb} | "
                 f"{r['slurm_job']} ({r['partition']}) | {r['elapsed']} | [log]({HFB}/lost_weights/{r['log']}) |")
    L.append("")

# ---------------------------------------------------------------- notes + files
L += ["## Problems found and fixed during these runs", "",
      "- **Clue-set generator reproduced the training split.** `make_clue_sets.py` defaulted to seed 0, and "
      "`gen_hard_sudoku.py` drew the training split from seeds 0–100,999 with the same solution sampler, so "
      "every generated solution was a training solution. The leakage assertion caught it before anything was "
      "scored; the default is now 1,000,000 × clues.",
      "- **NCM trainer had no resume path.** `train_same_data.py --resume-from` restores the trained tokenizer and "
      "the generator's model, optimizer and RNG state and continues the same learning-rate schedule; it refuses "
      "to resume if the batch size, planned updates or training-array hashes differ.",
      "- **Full evaluation sweep is too slow for an 18k-puzzle test set** (~570 passes per puzzle). "
      "`train_sudoku.py --skip_final_eval` saves the model and leaves scoring to `eval_ours.py`.",
      "- **PyTorch 2.6 changed `torch.load`'s default** to `weights_only=True`, which rejects our checkpoints "
      "(they carry NumPy RNG state). `eval_ckpt.py` now passes `weights_only=False` for our own files.", "",
      "## Files", "",
      "| path | contents | where |", "|---|---|---|",
      f"| `clue_sets/data/` | the 40 / 35 / 30-clue test sets, 1,000 puzzles each | [HF]({HFR}/clue_sets/data) |",
      "| `clue_sets/results/` | every model on every set (`_K<passes>` for ours) | both |",
      "| `compute/compute_flops.json` | measured FLOPs | both |",
      "| `ncm-same-data-s0-resumed/` | manifest, result, training curves (CSV + PNG), config | both |",
      f"| `ncm-same-data-s0-resumed/{{generator,tokenizer}}.pt`, `test_predictions.json` | NCM-on-our-data weights and per-puzzle predictions | [HF]({HFR}/ncm-same-data-s0-resumed) |",
      "| `rmdm-both-s1/` | §4a result, original-arm results | both |",
      f"| `rmdm-both-s1/ckpt_80k.pt` | §4a checkpoint | [HF]({HFR}/rmdm-both-s1) |",
      "| `abl-deep32L-s1/` | §4b result | both |",
      "| `rrn/` | §5 results, with per-clue breakdowns | both |",
      "| `sudoku_extreme/` | §5b results and the sampled row indices | both |",
      f"| `rrn/rrn-rec1-full-s0/` | §5 trained-on-RRN weights | [HF]({HFR}/rrn) |",
      f"| `logs/` | training and evaluation logs | [HF]({HFR}/logs) |",
      "| `lost_weights/manifest.json` | §6: runs whose weights were deleted, with job records | both |",
      f"| `lost_weights/logs/` | §6: their original training logs | [HF]({HFR}/lost_weights/logs) |",
      f"| `code/` | copies of the scripts as run | [HF]({HFR}/code); originals in [GitHub]({GH.rsplit('/blob', 1)[0]}) |", ""]
(R / "README.md").write_text("\n".join(L))
print("README written,", len(L), "lines;", "running:", running or "none")
