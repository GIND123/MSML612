"""Small figures drawn specifically for the slides.

The result figures in figures/ are built for a report page and carry more
detail than a projected slide can hold. These are the stripped-down versions.

    python ncm/slide_assets.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

INK, SOFT, MUTED = "#1a5276", "#eaf1f7", "#7f8c8d"


def draw_board(ax, cells, puzzle, label, dim_clues=True):
    ax.set_xlim(-0.2, 9.2)
    ax.set_ylim(-0.9, 9.4)
    ax.axis("off")
    ax.text(4.5, 9.1, label, ha="center", fontsize=11, color=INK, weight="bold")
    for r in range(9):
        for c in range(9):
            i = r * 9 + c
            v = int(cells[i])
            given = bool(puzzle[i])
            ax.add_patch(Rectangle((c, 8 - r), 1, 1, facecolor=SOFT if given else "white",
                                   edgecolor="#d5dbdb", linewidth=0.6))
            if v:
                ax.text(c + 0.5, 8.5 - r, str(v), ha="center", va="center", fontsize=10.5,
                        color="#5d6d7e" if (given and dim_clues) else "#1b2631")
    for k in range(0, 10, 3):
        ax.plot([k, k], [0, 9], color="#566573", lw=1.5)
        ax.plot([0, 9], [k, k], color="#566573", lw=1.5)


def main():
    P = np.load(HERE.parent / "data" / "sudoku_hard" / "test_puz.npy")
    S = np.load(HERE.parent / "data" / "sudoku_hard" / "test_sol.npy")
    i = 578
    puzzle, solution = P[i].reshape(-1), S[i].reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0))
    draw_board(axes[0], puzzle, puzzle, f"given: {int((puzzle > 0).sum())} clues",
               dim_clues=False)
    draw_board(axes[1], solution, puzzle, "the one valid completion")
    fig.tight_layout()
    out = HERE / "figures" / "puzzle_and_solution.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
