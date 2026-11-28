"""Draw the architecture figure: one shared block, applied many times.

Matches the look of the other figures in figures/ (same palette, same dpi) so
the slides and the report read as one set.

    python ncm/arch_figure.py            # -> ncm/figures/architecture.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#1a5276"      # the headline colour used across the other figures
ACCENT = "#c0392b"
MUTED = "#7f8c8d"
SOFT = "#eaf1f7"

BOARD = [
    "..5...9..", "..98...23", ".........", "78.6....9",
    "....3.8..", ".5.2..6..", "....8....", "....4.35.", "674.5..1.",
]


def box(ax, x, y, w, h, label, *, face="white", edge=INK, lw=1.4, size=9,
        weight="normal", color="#1b2631", style="round,pad=0.25", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=lw,
                                edgecolor=edge, facecolor=face, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=size, weight=weight, color=color, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, *, color=INK, lw=1.4, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=12, linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def solve(board):
    """Backtracking fill, so the solved board in the figure is the real answer."""
    g = [0 if ch == "." else int(ch) for row in board for ch in row]

    def ok(i, v):
        r, c = divmod(i, 9)
        br, bc = 3 * (r // 3), 3 * (c // 3)
        if any(g[r * 9 + k] == v or g[k * 9 + c] == v for k in range(9)):
            return False
        return not any(g[(br + dr) * 9 + bc + dc] == v for dr in range(3) for dc in range(3))

    def rec():
        try:
            i = g.index(0)
        except ValueError:
            return True
        for v in range(1, 10):
            if ok(i, v):
                g[i] = v
                if rec():
                    return True
                g[i] = 0
        return False

    rec()
    return g


def grid(ax, x, y, cell, solved=False):
    """A small 9x9 board: given clues dark, cells the model filled in lighter."""
    answer = solve(BOARD) if solved else None
    for r in range(9):
        for c in range(9):
            given = BOARD[r][c] != "."
            face = "white" if given or not solved else SOFT
            ax.add_patch(Rectangle((x + c * cell, y - (r + 1) * cell), cell, cell,
                                   facecolor=face, edgecolor="#d5dbdb", linewidth=0.4))
            if given:
                ch, col = BOARD[r][c], "#1b2631"
            elif solved:
                ch, col = str(answer[r * 9 + c]), INK
            else:
                continue
            ax.text(x + (c + 0.5) * cell, y - (r + 0.5) * cell, ch, ha="center",
                    va="center", fontsize=5.0, color=col)
    for k in (0, 3, 6, 9):
        ax.plot([x + k * cell] * 2, [y, y - 9 * cell], color="#85929e", lw=0.9)
        ax.plot([x, x + 9 * cell], [y - k * cell] * 2, color="#85929e", lw=0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures" / "architecture.png"))
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10.6, 6.6))
    ax.set_xlim(0, 104)
    ax.set_ylim(7.6, 64)
    ax.axis("off")

    # ---------------- training -------------------------------------------
    ax.text(1, 61.0, "Training", fontsize=12, weight="bold", color=INK)
    ax.text(11.0, 61.1, "loss after every application of the block", fontsize=9, color=MUTED)

    grid(ax, 2.5, 57.5, 1.5)
    ax.text(9.2, 40.4, "puzzle\n24 clues, 57 blanks", ha="center", fontsize=8, color=MUTED)

    arrow(ax, 16.6, 50.8, 20.4, 50.8)
    box(ax, 20.6, 47.4, 12.4, 6.8, "token +\nposition\nembedding", size=8.5)

    arrow(ax, 33.4, 50.8, 37.2, 50.8)

    # the shared block and its loop
    box(ax, 37.4, 42.6, 28.0, 15.0, "", face="#fbfcfd", edge=INK, lw=1.2, ls="--",
        style="round,pad=0.3")
    ax.text(51.4, 58.9, "one shared block, applied R = 32 times",
            ha="center", fontsize=9.5, weight="bold", color=INK)
    box(ax, 42.2, 46.6, 18.4, 7.0,
        "self-attention + MLP\nd = 128, 4 heads, 1 layer", size=8.5)
    ax.text(51.4, 44.4, r"$h \leftarrow \mathrm{Block}(h + E(x))$",
            ha="center", fontsize=9, color="#1b2631")
    arrow(ax, 60.8, 50.1, 63.0, 50.1)
    arrow(ax, 63.0, 50.1, 63.0, 55.2, style="-")
    arrow(ax, 63.0, 55.2, 39.8, 55.2, style="-")
    arrow(ax, 39.8, 55.2, 39.8, 50.1, style="-")
    arrow(ax, 39.8, 50.1, 42.0, 50.1)
    ax.text(51.4, 56.1, "32x", ha="center", fontsize=8.5, color=MUTED)

    # deep supervision
    for dy in (0, 2.4, 4.8):
        arrow(ax, 65.8, 47.2 + dy, 75.6, 47.2 + dy, color=MUTED, lw=1.0)
    ax.text(89.0, 55.8, "logits after every application", ha="center", fontsize=8, color=MUTED)
    box(ax, 76.0, 45.0, 26.0, 9.0,
        "deep supervision\n" + r"$\mathcal{L} = \sum_r w_r\,\mathrm{CE}(\mathrm{logits}_r,\,x_0)$"
        + "\n" + r"$w_r = r/R$", size=8.5, edge=ACCENT)

    ax.text(89.0, 40.8, "212k parameters in total:\none layer of weights, 32 applications of depth",
            ha="center", fontsize=8, color=MUTED)

    # ---------------- inference ------------------------------------------
    ax.plot([1, 103], [37.4, 37.4], color="#d5dbdb", lw=1.0)
    ax.text(1, 33.6, "Inference", fontsize=12, weight="bold", color=INK)
    ax.text(14.0, 33.7, "R = 64 applications per pass, a few passes per board",
            fontsize=9, color=MUTED)

    box(ax, 2.5, 17.0, 13.4, 9.6, "masked\nboard", size=8.5)
    arrow(ax, 16.1, 21.8, 20.2, 21.8)
    box(ax, 20.4, 16.2, 17.6, 11.2, "the same block,\napplied 64 times", size=8.5)
    arrow(ax, 38.2, 21.8, 42.4, 21.8)
    box(ax, 42.6, 16.2, 20.2, 11.2, "commit the most\nconfident cells", size=8.5, edge=ACCENT)

    # feedback loop
    arrow(ax, 52.7, 15.9, 52.7, 11.0, style="-", color=ACCENT)
    arrow(ax, 52.7, 11.0, 29.2, 11.0, style="-", color=ACCENT)
    arrow(ax, 29.2, 11.0, 29.2, 15.9, color=ACCENT)
    ax.text(41.0, 9.4, "feed the partly filled board back in", ha="center",
            fontsize=8, color=ACCENT)

    arrow(ax, 62.9, 21.8, 67.2, 21.8)
    grid(ax, 67.6, 28.4, 1.5, solved=True)
    ax.text(74.3, 13.2, "solved board", ha="center", fontsize=8, color=MUTED)

    box(ax, 83.0, 16.6, 19.0, 10.4,
        "given clues are never\nmasked, never supervised\nand cannot be overwritten",
        size=8.2, face=SOFT, edge=MUTED, lw=1.0)

    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
