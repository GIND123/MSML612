"""Live demo: one held-out puzzle, solved three ways, side by side.

Shows what the project is actually about - a fixed-depth solver stalls, an
iterative one does not - on a single puzzle, in about forty seconds:

  1. constraint propagation, no search: fills what is forced and stops
  2. our recurrent denoiser, shown after 1, 4, 16 and 61 passes
  3. the published NCM checkpoint, shown across its 12 coarse-to-fine levels

Any stage whose inputs are missing is skipped with a note, so the demo still
runs when a checkpoint has not been copied down yet.

    python ncm/demo.py --data data/sudoku_hard --run runs/rec1-full-s0 --ncm sudoku-hard
    python ncm/demo.py --data data/sudoku_hard --ncm sudoku-hard        # no checkpoint
    python ncm/demo.py --data data/sudoku_hard --clues 21 --pause       # pick a hard one
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from gen_hard_sudoku import candidates  # noqa: E402

GRID, CELLS = 9, 81
DIM, RED, BOLD, OFF = "\033[90m", "\033[91m", "\033[1m", "\033[0m"


def paint(cells, puzzle, solution=None, color=True):
    """Render a board: clues dim, wrong cells red, blanks as dots."""
    d, r, b, o = (DIM, RED, BOLD, OFF) if color else ("", "", "", "")
    out = []
    for row in range(GRID):
        if row and row % 3 == 0:
            out.append("  " + "-" * 21)
        line = []
        for col in range(GRID):
            i = row * GRID + col
            v = int(cells[i])
            if col and col % 3 == 0:
                line.append("|")
            if v == 0:
                line.append(f"{d}.{o}")
            elif puzzle[i]:
                line.append(f"{d}{v}{o}")
            elif solution is not None and v != int(solution[i]):
                line.append(f"{r}{b}{v}{o}")
            else:
                line.append(str(v))
        out.append("  " + " ".join(line))
    return "\n".join(out)


def propagate(grid):
    """Naked and hidden singles to a fixpoint. No search, no backtracking."""
    g = np.asarray(grid, dtype=int).copy()
    while True:
        cand = candidates(g)
        if cand is None:
            return g, False
        moved = False
        for i in range(CELLS):
            c = int(cand[i])
            if g[i] == 0 and bin(c).count("1") == 1:
                g[i] = c.bit_length()
                moved = True
        if moved:
            continue
        # One hidden single at a time: writing several against the same
        # candidate set uses stale information and can place two of a digit
        # in one unit.
        for unit in _units():
            for d in range(9):
                spots = [i for i in unit if g[i] == 0 and int(cand[i]) >> d & 1]
                if len(spots) == 1:
                    g[spots[0]] = d + 1
                    moved = True
                    break
            if moved:
                break
        if not moved:
            return g, bool((g > 0).all())


def _units():
    u = [[r * GRID + c for c in range(GRID)] for r in range(GRID)]
    u += [[r * GRID + c for r in range(GRID)] for c in range(GRID)]
    u += [[(br + dr) * GRID + bc + dc for dr in range(3) for dc in range(3)]
          for br in (0, 3, 6) for bc in (0, 3, 6)]
    return u


def load_ours(run_dir, device="cpu"):
    """Rebuild the trained denoiser from the configuration it was trained with.

    The architecture flags live in the run's result.json, so a checkpoint
    trained with the step embedding or without input injection reloads as the
    model it actually was rather than as the default.
    """
    import torch
    from model import RecurrentDenoiser, Transformer
    from sudoku import SudokuTokenizer

    cfg = json.load(open(Path(run_dir) / "result.json"))["args"]
    tok = SudokuTokenizer()
    if cfg.get("recurrent"):
        m = RecurrentDenoiser(len(tok), cfg["d"], cfg["layers"], cfg["heads"], cfg["pe"],
                              max_len=CELLS + 8,
                              recurrences=cfg.get("R_infer") or cfg["R"],
                              inject=not cfg.get("no_inject"),
                              step_embed=bool(cfg.get("step_embed")))
    else:
        m = Transformer(len(tok), cfg["d"], cfg["layers"], cfg["heads"], cfg["pe"],
                        causal=False, max_len=CELLS + 8)
    m.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device))
    m.to(device).eval()
    return m, tok, cfg


def solve_ours(model, tok, puzzle, passes, device="cpu"):
    """Decode one puzzle at a fixed number of passes. Returns 1-9 cells."""
    import torch
    import diffusion as dfn

    x0 = torch.from_numpy(np.asarray(puzzle, dtype=np.int64)).view(1, -1).to(device)
    blank = x0 == 0
    x = torch.where(blank, torch.full_like(x0, tok.mask), x0 - 1)
    with torch.no_grad():
        y, nfe = dfn.fixed_k_decode(model, x, tok, device, passes, fillable=blank)
    return (y.cpu().numpy().reshape(-1) + 1), nfe


def main():
    ap = argparse.ArgumentParser()
    # Defaults are the layout a fresh clone has after reproduce.py has fetched the
    # bundle, so the short form in the write-ups runs as printed.
    ap.add_argument("--data", default="data/sudoku_hard",
                    help="directory with test_puz.npy / test_sol.npy")
    ap.add_argument("--run", default="runs/rec1-full-s0",
                    help="run directory holding model.pt and result.json; '' to skip")
    ap.add_argument("--ncm", default="sudoku-hard",
                    help="NCM task to compare against; '' to skip")
    ap.add_argument("--index", type=int, default=-1, help="puzzle index; -1 picks the hardest")
    ap.add_argument("--clues", type=int, default=0, help="pick the first puzzle with this many clues")
    ap.add_argument("--passes", default="1,4,16,61")
    ap.add_argument("--pause", action="store_true", help="wait for a key between stages")
    ap.add_argument("--no-color", action="store_true")
    a = ap.parse_args()
    color = not a.no_color

    P = np.load(Path(a.data) / "test_puz.npy")
    S = np.load(Path(a.data) / "test_sol.npy")
    counts = (P > 0).sum(1)

    if a.clues:
        hits = np.flatnonzero(counts == a.clues)
        if not len(hits):
            raise SystemExit(f"no puzzle with {a.clues} clues; range is {counts.min()}-{counts.max()}")
        idx = int(hits[0])
    else:
        idx = int(np.argmin(counts)) if a.index < 0 else a.index

    puzzle, solution = P[idx].reshape(-1), S[idx].reshape(-1)
    step = (lambda: input("\n  [enter] ")) if a.pause else (lambda: None)

    print(f"\n{BOLD if color else ''}Puzzle {idx} of {len(P)} - {int(counts[idx])} clues{OFF if color else ''}")
    print(paint(puzzle, puzzle, color=color))
    step()

    print(f"\n{BOLD if color else ''}1. Constraint propagation (no search){OFF if color else ''}")
    t0 = time.time()
    filled, done = propagate(puzzle)
    left = int((filled == 0).sum())
    print(paint(filled, puzzle, solution, color=color))
    print(f"  {'solved' if done else f'stalled with {left} cells unfilled'} in {time.time() - t0:.3f}s")
    step()

    if a.run and (Path(a.run) / "model.pt").exists():
        model, tok, cfg = load_ours(a.run)
        n_params = sum(p.numel() for p in model.parameters())
        label = "recurrent" if cfg.get("recurrent") else f"{cfg['layers']}-layer feed-forward"
        print(f"\n{BOLD if color else ''}2. Ours - {label}, {n_params / 1e3:.0f}k parameters"
              f"{OFF if color else ''}")
        for p in [int(x) for x in a.passes.split(",")]:
            t0 = time.time()
            cells, _ = solve_ours(model, tok, puzzle, p)
            wrong = int((cells != solution).sum())
            print(f"\n  after {p} pass{'es' if p > 1 else ''} "
                  f"({time.time() - t0:.2f}s, {wrong} wrong)")
            print(paint(cells, puzzle, solution, color=color))
            step()
    else:
        print(f"\n{BOLD if color else ''}2. Ours - skipped{OFF if color else ''}")
        print("  no checkpoint: pass --run <dir containing model.pt and result.json>")

    if a.ncm:
        from ncm_encoding import encode_board, decode_cells, levels_from_output
        from verify_export import load_session

        sess, meta = load_session(a.ncm)
        name = sess.get_inputs()[0].name
        print(f"\n{BOLD if color else ''}3. Published NCM checkpoint ({a.ncm}), "
              f"{len(meta['levels'])} levels{OFF if color else ''}")
        t0 = time.time()
        feed = {name: np.asarray(encode_board(puzzle.tolist()), dtype=np.int64).reshape(1, -1)}
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
        levels = levels_from_output(outs["tokens"])
        secs = time.time() - t0
        for k in (0, len(levels) // 2, len(levels) - 1):
            cells = decode_cells(levels[k])
            wrong = int((np.asarray(cells) != solution).sum())
            print(f"\n  level {k + 1} of {len(levels)} ({wrong} wrong)")
            print(paint(cells, puzzle, solution, color=color))
            step()
        print(f"  {len(levels)} levels in {secs:.2f}s")

    print()


if __name__ == "__main__":
    main()
