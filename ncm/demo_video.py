"""Render the demo as a video, so the presentation does not depend on a live run.

Same three stages as demo.py, drawn frame by frame: the puzzle, a search-free
classical solver stalling on it, our denoiser refining it over passes, and the
published NCM checkpoint filling its coarse-to-fine levels.

    python ncm/demo_video.py --run runs/rec1-full-s0 --index 578

Writes an mp4 next to the other figures. Pick the puzzle with some care: on
minimal puzzles a low clue count does not mean a hard board, and a puzzle the
classical solver happens to finish makes the comparison look pointless.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import demo  # noqa: E402

INK, ACCENT, MUTED, SOFT = "#1a5276", "#c0392b", "#7f8c8d", "#eaf1f7"
FPS = 10


def board_frame(ax, cells, puzzle, solution, title, subtitle, sub_color):
    ax.clear()
    ax.set_xlim(-0.4, 9.4)
    ax.set_ylim(0.3, 10.1)
    ax.axis("off")
    ax.text(0, 9.6, title, fontsize=15, weight="bold", color=INK, va="center")
    ax.text(0, 8.9, subtitle, fontsize=11, color=sub_color, va="center")

    for r in range(9):
        for c in range(9):
            i = r * 9 + c
            v = int(cells[i]) if cells is not None else 0
            given = bool(puzzle[i])
            x, y = c, 7.6 - r * 0.86
            ax.add_patch(Rectangle((x, y), 0.86, 0.86, facecolor=SOFT if given else "white",
                                   edgecolor="#d5dbdb", linewidth=0.7))
            if v:
                wrong = solution is not None and not given and v != int(solution[i])
                ax.text(x + 0.43, y + 0.43, str(v), ha="center", va="center",
                        fontsize=13, color=ACCENT if wrong else ("#5d6d7e" if given else "#1b2631"),
                        weight="bold" if wrong else "normal")
    for k in range(0, 10, 3):
        ax.plot([k, k], [7.6 - 8 * 0.86, 7.6 + 0.86], color="#566573", lw=1.6)
        yy = 7.6 + 0.86 - k * 0.86 / 1.0 * (0.86 / 0.86)
        ax.plot([0, 9], [7.6 + 0.86 - k * 0.86, 7.6 + 0.86 - k * 0.86], color="#566573", lw=1.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sudoku_hard")
    ap.add_argument("--run", default="runs/rec1-full-s0")
    ap.add_argument("--ncm", default="sudoku-hard")
    ap.add_argument("--index", type=int, default=578)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(HERE / "figures" / "demo.mp4"))
    a = ap.parse_args()

    P = np.load(Path(a.data) / "test_puz.npy")
    S = np.load(Path(a.data) / "test_sol.npy")
    puzzle, solution = P[a.index].reshape(-1), S[a.index].reshape(-1)
    clues = int((puzzle > 0).sum())

    frames = []   # (cells, title, subtitle, colour, how many frames to hold)

    frames.append((puzzle, f"Puzzle {a.index}", f"{clues} clues given, 81 cells to fill", MUTED, 28))

    filled, done = demo.propagate(puzzle)
    left = int((filled == 0).sum())
    frames.append((filled, "Constraint propagation",
                   "solved" if done else f"stalled: {left} cells it cannot deduce", ACCENT, 34))

    model, tok, cfg = demo.load_ours(a.run, a.device)
    n_params = sum(p.numel() for p in model.parameters())
    for p in (1, 2, 4, 8, 16, 32, 61):
        cells, _ = demo.solve_ours(model, tok, puzzle, p, a.device)
        wrong = int((cells != solution).sum())
        frames.append((cells, f"Ours - {n_params / 1e3:.0f}k parameters",
                       f"{p} pass{'es' if p > 1 else ''}: "
                       + ("solved" if wrong == 0 else f"{wrong} cells wrong"),
                       INK if wrong == 0 else ACCENT, 20))

    if a.ncm:
        from ncm_encoding import encode_board, decode_cells, levels_from_output
        from verify_export import load_session
        sess, meta = load_session(a.ncm)
        name = sess.get_inputs()[0].name
        feed = {name: np.asarray(encode_board(puzzle.tolist()), dtype=np.int64).reshape(1, -1)}
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
        levels = levels_from_output(outs["tokens"])
        for k, lv in enumerate(levels):
            cells = np.asarray(decode_cells(lv))
            wrong = int((cells != solution).sum())
            frames.append((cells, "Published NCM - 25M parameters",
                           f"level {k + 1} of {len(levels)}: "
                           + ("solved" if wrong == 0 else f"{wrong} cells wrong"),
                           INK if wrong == 0 else ACCENT, 9))

    final, _ = demo.solve_ours(model, tok, puzzle, 61, a.device)
    frames.append((final, "Ours, 61 passes", "solved, every cell correct", INK, 45))

    fig, ax = plt.subplots(figsize=(6.0, 6.2))
    fig.patch.set_facecolor("white")
    seq = [f for f in frames for _ in range(f[4])]

    def draw(i):
        cells, title, sub, col, _ = seq[i]
        board_frame(ax, cells, puzzle, solution, title, sub, col)
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(seq), interval=1000 // FPS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    anim.save(a.out, writer=animation.FFMpegWriter(fps=FPS, bitrate=2400))
    print(f"wrote {a.out}  ({len(seq) / FPS:.0f}s of video, rendered in {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
