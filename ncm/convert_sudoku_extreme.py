"""A seeded random sample of the Sudoku-Extreme test split, in this repository's array layout.

Sudoku-Extreme (Wang et al., 2025, the HRM paper) is the benchmark HRM, TRM and later recursive
reasoners report on: 3.83M train / 423k test puzzles, each with a `rating`, the number of
backtracks the tdoku solver needed. `.` marks a blank.

    python -c "from huggingface_hub import hf_hub_download as d; d('sapientinc/sudoku-extreme', 'test.csv', repo_type='dataset', local_dir='ext/sudoku-extreme')"
    python ncm/convert_sudoku_extreme.py ext/sudoku-extreme/test.csv data/sx10k 10000
    python ncm/eval_ours.py --run runs/rec1-full-s0 --data data/sx10k --passes 61 --device cuda

Writes test_puz.npy / test_sol.npy (int64, N x 81), test_rating.npy and sample.json (the row
indices drawn, numpy default_rng(0)).
"""
import csv, json, sys
from pathlib import Path
import numpy as np
src, out = Path(sys.argv[1]), Path(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
rows = list(csv.DictReader(open(src)))
idx = np.sort(np.random.default_rng(0).choice(len(rows), n, replace=False))
enc = lambda s: [0 if c == "." else int(c) for c in s]
puz = np.array([enc(rows[i]["question"]) for i in idx], dtype=np.int64)
sol = np.array([enc(rows[i]["answer"]) for i in idx], dtype=np.int64)
assert puz.shape == sol.shape == (n, 81) and sol.min() >= 1
assert ((puz == 0) | (puz == sol)).all()
out.mkdir(parents=True, exist_ok=True)
np.save(out / "test_puz.npy", puz); np.save(out / "test_sol.npy", sol)
rating = np.array([int(rows[i]["rating"]) for i in idx]); np.save(out / "test_rating.npy", rating)
json.dump({"source": "sapientinc/sudoku-extreme test.csv", "rows": len(rows), "n": n, "rng": "numpy default_rng(0).choice, sorted",
           "indices": idx.tolist()}, open(out / "sample.json", "w"))
c = (puz > 0).sum(1)
print(f"{n} of {len(rows)}; clues {c.min()}-{c.max()} mean {c.mean():.1f}; rating 0: {(rating==0).mean():.1%}, median {np.median(rating):.0f}, max {rating.max()}")
