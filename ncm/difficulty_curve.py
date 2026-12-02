"""Accuracy against clue count, for every solver we can measure.

Three curves on one axis, which is the comparison the project has been missing:

  constraint propagation   no learning at all, the floor
  NCM (published, 25M)     measured here, stratified by clue count
  ours (212k)              read from figures/sud_by_clue.json

Both the puzzles here and the project's own test set are *minimal*: cells were
removed until no further removal keeps the solution unique. That matters more
than the clue count does. A 24-clue puzzle built by stopping at 24 is a much
easier object than a 24-clue minimal puzzle, and mixing the two would make the
curves meaningless.

The instances still differ: ours was measured on the project's test set, the
other two on puzzles generated here the same way. Pass --same-set once every
curve comes from the same boards.

    python ncm/difficulty_curve.py --set ncm/.work/minimal --result ncm/results/ncm_minimal.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from demo import propagate  # noqa: E402

INK, ACCENT, MUTED = "#1a5276", "#c0392b", "#7f8c8d"
MIN_N = 10          # strata thinner than this are too noisy to plot


def propagation_by_clue(set_dir):
    """Share of puzzles a search-free classical solver finishes, per clue count."""
    P = np.load(os.path.join(set_dir, "test_puz.npy"))
    S = np.load(os.path.join(set_dir, "test_sol.npy"))
    hit, tot = {}, {}
    for i in range(len(P)):
        puzzle, sol = P[i].reshape(-1), S[i].reshape(-1)
        k = int((puzzle > 0).sum())
        g, done = propagate(puzzle)
        tot[k] = tot.get(k, 0) + 1
        hit[k] = hit.get(k, 0) + bool(done and (g == sol).all())
    return {k: (100.0 * hit[k] / tot[k], tot[k]) for k in sorted(tot)}


def ncm_by_clue(path):
    """{clue count: (accuracy %, n)} from the stratification run_ncm.py writes."""
    if not path or not os.path.exists(path):
        return {}
    r = json.load(open(path))
    return {int(k): (100.0 * v["board"] / v["n"], v["n"])
            for k, v in r.get("by_clue", {}).items() if v["n"]}


def ours_by_clue(path):
    """{clue count: (accuracy %, n)} for our model.

    Accepts either an eval_ours.py result, which carries counts per stratum and
    is measured on whichever boards it was run over, or the project's own
    figures/sud_by_clue.json, which stores percentages and counts separately.
    """
    if not path or not os.path.exists(path):
        return {}
    d = json.load(open(path))
    by = d.get("by_clue", {})
    if by and isinstance(next(iter(by.values())), dict):
        return {int(k): (100.0 * v["board"] / v["n"], v["n"]) for k, v in by.items() if v["n"]}
    n = d.get("n_by_clue", {})
    return {int(k): (float(v), int(n.get(k, 0))) for k, v in by.items()}


def thin(pts):
    return {k: v for k, v in pts.items() if v[1] >= MIN_N}


def draw(series, out, same_set):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for label, pts, col, mk, lw in series:
        pts = thin(pts)
        if not pts:
            continue
        xs = sorted(pts)
        ax.plot(xs, [pts[x][0] for x in xs], marker=mk, color=col,
                linewidth=lw, markersize=6, label=label)
        for x in xs:
            ax.annotate(f"n={pts[x][1]}", (x, pts[x][0]), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=6.5, color=MUTED)

    ax.set_xlabel("clues given")
    ax.set_ylabel("board accuracy (%)")
    ax.set_ylim(-4, 104)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.01, 0.84))
    ax.set_title("Board accuracy by clue count, on minimal puzzles",
                 fontsize=11, color=INK, loc="left")
    note = ("every curve measured on the same boards" if same_set else
            "ours on the project test set; the others on minimal puzzles generated the same way")
    ax.text(0, -0.17, note, transform=ax.transAxes, fontsize=7.5, color=MUTED)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="set_dir", default=str(HERE / ".work" / "minimal"),
                    help="a minimal puzzle set, used for the propagation curve")
    ap.add_argument("--result", default="", help="run_ncm.py JSON for the same set")
    ap.add_argument("--ours", default=str(HERE.parent / "figures" / "sud_by_clue.json"))
    ap.add_argument("--out", default=str(HERE / "figures" / "difficulty_curve.png"))
    ap.add_argument("--same-set", action="store_true")
    ap.add_argument("--no-propagation", action="store_true")
    a = ap.parse_args()

    prop = {}
    if not a.no_propagation and os.path.exists(os.path.join(a.set_dir, "test_puz.npy")):
        prop = propagation_by_clue(a.set_dir)
        for k, (acc, n) in prop.items():
            print(f"  propagation, {k} clues: {acc:5.1f}%  (n={n})")

    ncm, ours = ncm_by_clue(a.result), ours_by_clue(a.ours)
    print(f"NCM strata: {sorted(thin(ncm)) or 'none'}   ours: {sorted(thin(ours)) or 'none'}")

    draw([("ours, 212k parameters", ours, INK, "o", 2.2),
          ("NCM, 25M parameters, 12 passes", ncm, ACCENT, "^", 1.8),
          ("constraint propagation, no search", prop, MUTED, "s", 1.4)],
         a.out, a.same_set)


if __name__ == "__main__":
    main()
