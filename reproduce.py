"""Reproduce every number this project reports, in one run.

Downloads the published test set and checkpoints if they are not already here,
then measures each system on the same 1,000 puzzles and prints what it found
beside what the report claims, so the two can be compared line by line.

    python reproduce.py                 # everything, about 10 minutes on CPU
    python reproduce.py --quick         # 200 puzzles, about 2 minutes
    python reproduce.py --skip-ncm      # ours and the classical solvers only
    python reproduce.py --device cuda   # our model on a GPU, about 90 seconds

Nothing here trains. Every model is loaded from a checkpoint, and the only
weights downloaded besides our own are the published baseline being compared
against. A line is marked ok when it lands within --tol of the reported figure;
the classical solvers are deterministic and should match exactly, while the
diffusion decoders commit sampled tokens and will move by a few tenths.
"""
import argparse
import json
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "ncm"))

BUNDLE = ("https://huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion"
          "/resolve/main/forsai.tgz")

# what the report claims, as (label, value). Measured values are compared to these.
REPORTED = {
    "propagation": 42.90,
    "mrv": 5.90,
    "backtracking": 100.00,
    # Two-seed means at a decoding setting fixed in advance, not a maximum over
    # the sweep: 99.70 was the best of seventeen configurations chosen on the
    # test set, which is not a defensible headline.
    "ours_1": 97.35,
    "ours_61": 99.60,
    "ncm": 30.40,
}


def rule(title=""):
    print("\n" + "=" * 74)
    if title:
        print(title)
        print("=" * 74)


def fetch_bundle(root):
    """Pull the test set and checkpoints once, if they are not already present."""
    data, runs = root / "data" / "sudoku_hard", root / "runs"
    if (data / "test_puz.npy").exists() and (runs / "rec1-full-s0" / "model.pt").exists():
        print("  test set and checkpoints already present")
        return True
    tgz = root / "forsai.tgz"
    if not tgz.exists():
        print(f"  downloading {BUNDLE.rsplit('/', 1)[-1]} (about 10 MB) ...")
        try:
            urllib.request.urlretrieve(BUNDLE, tgz)
        except Exception as e:
            print(f"  could not download the bundle: {type(e).__name__}: {e}")
            return False
    print("  extracting ...")
    with tarfile.open(tgz) as t:
        t.extractall(root)
    return (data / "test_puz.npy").exists()


def classical(P, S):
    """Constraint propagation, greedy MRV and full backtracking on the same boards."""
    from gen_hard_sudoku import candidates, CELLS, GRID
    src = (HERE / "src" / "sudoku_compare.py").read_text(encoding="utf8")
    ns = {"candidates": candidates, "CELLS": CELLS, "GRID": GRID, "np": np}
    exec(src[src.index("def units()"):src.index("p = argparse.ArgumentParser()")], ns)
    propagate, mrv, cost = ns["propagate"], ns["greedy_mrv"], ns["backtrack_cost"]

    def solved(r, sol):
        return bool(r is not None and all(v > 0 for v in r) and np.array_equal(r, sol))

    hits = {"propagation": 0, "mrv": 0, "backtracking": 0}
    nodes = []
    for i in range(len(P)):
        p, s = P[i].reshape(-1), S[i].reshape(-1)
        hits["propagation"] += solved(propagate(p), s)
        hits["mrv"] += solved(mrv(p), s)
        r, n = cost(p)
        hits["backtracking"] += solved(r, s)
        nodes.append(n)
    out = {k: 100.0 * v / len(P) for k, v in hits.items()}
    out["_nodes"] = float(np.mean(nodes))
    return out


def ours(P, S, run_dir, device, passes=(1, 4, 16, 61)):
    """Our recurrent denoiser, decoded at several pass counts."""
    import torch
    import diffusion as dfn
    from demo import load_ours

    model, tok, cfg = load_ours(run_dir, device)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(0)
    out = {}
    with torch.no_grad():
        for k in passes:
            ok = np.zeros(len(P), dtype=bool)
            for i in range(0, len(P), 250):
                puz = torch.from_numpy(P[i:i + 250].astype(np.int64)).to(device)
                sol = torch.from_numpy(S[i:i + 250].astype(np.int64)).to(device)
                blank = puz == 0
                x = torch.where(blank, torch.full_like(puz, tok.mask), puz - 1)
                y, _ = dfn.fixed_k_decode(model, x, tok, device, k, fillable=blank)
                ok[i:i + 250] = ((y + 1) == sol).all(1).cpu().numpy()
            out[k] = 100.0 * ok.mean()
            print(f"    {k:>3} pass{'es' if k > 1 else ' '}: {out[k]:6.2f}%", flush=True)
    return out, n_params


def ncm(P, S, device):
    """The published Next-Concept Modeling checkpoint, on the same boards."""
    from ncm_encoding import encode_board, decode_cells, levels_from_output
    from verify_export import load_session

    sess, meta = load_session("sudoku-hard", device=device)
    name = sess.get_inputs()[0].name
    ok = kept = 0
    t0 = time.time()
    for i in range(len(P)):
        p, s = P[i].reshape(-1), S[i].reshape(-1)
        feed = {name: np.asarray(encode_board(p.tolist()), dtype=np.int64).reshape(1, -1)}
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
        cells = np.asarray(decode_cells(levels_from_output(outs["tokens"])[-1]))
        ok += bool((cells == s).all())
        kept += bool(all(c == 0 or c == v for c, v in zip(p, cells)))
        if (i + 1) % 200 == 0:
            print(f"    {i + 1}/{len(P)}  {100.0 * ok / (i + 1):.2f}%  "
                  f"({(i + 1) / (time.time() - t0):.1f}/s)", flush=True)
    return 100.0 * ok / len(P), 100.0 * kept / len(P), len(meta["levels"])


def line(label, measured, key, tol, extra="", compare=True):
    """Print a measurement beside the reported figure, when the two are comparable."""
    if not compare:
        print(f"      {label:<38}{measured:7.2f}%   (subset, not compared)   {extra}")
        return None
    want = REPORTED[key]
    ok = abs(measured - want) <= tol
    print(f"  {'ok ' if ok else '   '} {label:<38}{measured:7.2f}%   "
          f"reported {want:6.2f}%   {extra}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "sudoku_hard"))
    ap.add_argument("--run", default=str(HERE / "runs" / "rec1-full-s0"))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--quick", action="store_true", help="first 200 puzzles only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-ncm", action="store_true", help="skip the 152 MB baseline download")
    ap.add_argument("--tol", type=float, default=1.0, help="tolerance in points")
    ap.add_argument("--out", default="", help="write the measurements as JSON")
    a = ap.parse_args()

    rule("MSML 612 - Recursive Masked Diffusion for Constraint Satisfaction")
    print("Reproducing every reported number. Nothing is trained here.")

    rule("1. Test set and checkpoints")
    if not fetch_bundle(HERE):
        raise SystemExit("  could not obtain the test set; see the README for manual steps")
    P = np.load(Path(a.data) / "test_puz.npy")
    S = np.load(Path(a.data) / "test_sol.npy")
    n = a.limit or (200 if a.quick else len(P))
    P, S = P[:n], S[:n]
    clues = (P > 0).sum(1)
    print(f"  {len(P)} puzzles, {clues.min()}-{clues.max()} clues (mean {clues.mean():.1f})")
    full = len(P) >= 1000
    if not full:
        print("  note: a subset, so the reported full-set figures are not compared against")

    results, checks = {}, []

    rule("2. Classical solvers (deterministic, no learning)")
    t0 = time.time()
    c = classical(P, S)
    results["classical"] = c
    checks.append(line("constraint propagation, no search", c["propagation"], "propagation",
                       a.tol, compare=full))
    checks.append(line("greedy MRV, one sweep", c["mrv"], "mrv", a.tol, compare=full))
    checks.append(line("full backtracking search", c["backtracking"], "backtracking", a.tol,
                       f"{c['_nodes']:.0f} nodes/puzzle", compare=full))
    print(f"  ({time.time() - t0:.0f}s)")

    rule("3. Ours: one shared block, applied 64 times")
    if not (Path(a.run) / "model.pt").exists():
        print(f"  no checkpoint at {a.run}, skipping")
    else:
        o, n_params = ours(P, S, a.run, a.device)
        results["ours"] = o
        print()
        checks.append(line("ours, 1 pass", o[1], "ours_1", a.tol,
                           f"{n_params/1e3:.0f}k params", compare=full))
        checks.append(line("ours, 61 passes", o[61], "ours_61", a.tol,
                           f"{n_params/1e3:.0f}k params", compare=full))

    if not a.skip_ncm:
        rule("4. Published state of the art (NCM, 25M parameters, 12 passes)")
        acc, kept, levels = ncm(P, S, a.device)
        results["ncm"] = {"board": acc, "clues_kept": kept, "levels": levels}
        print()
        checks.append(line("NCM sudoku-hard", acc, "ncm", a.tol, f"{levels} levels",
                           compare=full))
        print(f"      given clues preserved: {kept:.1f}%  (ours cannot overwrite a clue)")

    rule("Summary")
    done = [c for c in checks if c is not None]
    if done:
        print(f"  {sum(done)} of {len(done)} measurements matched the reported figures "
              f"within {a.tol:.1f} points.")
    else:
        print("  Ran on a subset, so nothing was compared against the reported figures.")
        print("  Run without --quick or --limit for the numbers the report states.")
    print("  The classical solvers are deterministic. The diffusion decoders commit")
    print("  sampled tokens, so they move by a few tenths between runs.")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"n": len(P), "device": a.device, "results": results,
                   "reported": REPORTED}, open(a.out, "w"), indent=2)
        print(f"\n  measurements written to {a.out}")


if __name__ == "__main__":
    main()
