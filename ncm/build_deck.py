"""Build the final presentation.

Follows the look of the paper-review deck: Georgia titles, Calibri body, one
accent colour, a figure on most slides, slide numbers bottom left and the
university mark bottom right. Speaker notes carry the timing and who talks.

    python ncm/build_deck.py --out "E:/MS Sem 3/DL/Project Submission/MSML612_Project_Presentation.pptx"
"""
import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

TITLE_FONT, BODY_FONT = "Georgia", "Calibri"
INK = RGBColor(0x1A, 0x1A, 0x1A)
BODY = RGBColor(0x33, 0x33, 0x33)
STRONG = RGBColor(0x11, 0x11, 0x11)
RED = RGBColor(0xC8, 0x10, 0x2E)
GREY = RGBColor(0x6B, 0x6B, 0x6B)

W, H = Inches(10), Inches(5.625)
LOGO = HERE / ".assets_umd.png"


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def run(p, text, *, size=13, bold=False, color=BODY, font=BODY_FONT, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = font
    return r


def title(slide, text, sub=None):
    tf = textbox(slide, Inches(0.55), Inches(0.42), Inches(8.9), Inches(0.8))
    p = tf.paragraphs[0]
    run(p, text, size=26, bold=True, color=INK, font=TITLE_FONT)
    if sub:
        p2 = tf.add_paragraph()
        p2.space_before = Pt(4)
        run(p2, sub, size=11, color=GREY)


def bullets(slide, items, x=Inches(0.6), y=Inches(1.5), w=Inches(5.3), h=Inches(3.6), size=13):
    """items: list of (lead, rest) or (lead, rest, 'sub') for an indented line."""
    tf = textbox(slide, x, y, w, h)
    first = True
    for item in items:
        lead, rest = item[0], item[1]
        sub = len(item) > 2 and item[2] == "sub"
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(7 if not sub else 4)
        p.space_before = Pt(0 if sub else 3)
        if sub:
            p.level = 1
        if lead:
            run(p, lead + " ", size=size - (1 if sub else 0), bold=True, color=STRONG)
        for seg in rest if isinstance(rest, list) else [rest]:
            if isinstance(seg, tuple):
                run(p, seg[0], size=size - (1 if sub else 0), bold=True, color=RED)
            else:
                run(p, seg, size=size - (1 if sub else 0), color=BODY)
    return tf


def picture(slide, path, x, y, w=None, h=None, caption=None):
    pic = slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    if caption:
        tf = textbox(slide, x, y + pic.height + Emu(60000), pic.width, Inches(0.35))
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, caption, size=9, italic=True, color=GREY)
    return pic


def _plain(tbl):
    """Strip the banded blue default: borders only, nothing filled."""
    from pptx.oxml.ns import qn
    tbl._tbl.tblPr.set("firstRow", "0")
    tbl._tbl.tblPr.set("bandRow", "0")
    for r, row in enumerate(tbl.rows):
        for cell in row.cells:
            cell.fill.background()
            tcPr = cell._tc.get_or_add_tcPr()
            for tag, w in (("a:lnB", 12700 if r == 0 else 6350),):
                ln = tcPr.makeelement(qn(tag), {"w": str(w), "cap": "flat",
                                                "cmpd": "sng", "algn": "ctr"})
                fill = ln.makeelement(qn("a:solidFill"), {})
                clr = ln.makeelement(qn("a:srgbClr"),
                                     {"val": "595959" if r == 0 else "D9D9D9"})
                fill.append(clr)
                ln.append(fill)
                tcPr.append(ln)


def table(slide, rows, x, y, w, col_w=None, size=11, header=True):
    nrows, ncols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrows, ncols, x, y, w, Inches(0.32 * nrows))
    tbl = shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = cw
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(0.29)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if c > 0:
                p.alignment = PP_ALIGN.RIGHT
            emph = isinstance(val, tuple)
            text = val[0] if emph else str(val)
            run(p, text, size=size, bold=(header and r == 0) or emph,
                color=RED if emph else (STRONG if r == 0 else BODY))
    _plain(tbl)
    return tbl


def chrome(slide, n):
    tf = textbox(slide, Inches(0.55), Inches(5.12), Inches(1.0), Inches(0.3))
    run(tf.paragraphs[0], str(n), size=9, color=GREY)
    if LOGO.exists():
        slide.shapes.add_picture(str(LOGO), Inches(8.28), Inches(4.98), width=Inches(1.18))


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build(out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    fig, ncmfig = ROOT / "figures", HERE / "figures"
    n = 1

    # ---- 1 title -------------------------------------------------------
    s = blank(prs)
    tf = textbox(s, Inches(0.8), Inches(1.5), Inches(8.4), Inches(2.2))
    p = tf.paragraphs[0]
    run(p, "Recursive Masked Diffusion for", size=28, bold=True, color=INK, font=TITLE_FONT)
    p2 = tf.add_paragraph()
    run(p2, "Constraint Satisfaction", size=28, bold=True, color=INK, font=TITLE_FONT)
    p3 = tf.add_paragraph()
    p3.space_before = Pt(10)
    run(p3, "Solving hard Sudoku with 212,000 parameters", size=14, color=GREY)
    p4 = tf.add_paragraph()
    p4.space_before = Pt(26)
    run(p4, "Sai Rahul Meda  ·  Govind Arun Kumar", size=13, bold=True, color=STRONG)
    p5 = tf.add_paragraph()
    p5.space_before = Pt(3)
    run(p5, "MSML 612, Section PCS1  ·  Dr. Samet Ayhan  ·  December 2026", size=11, color=GREY)
    chrome(s, "")
    notes(s, "0:30 - Sai Rahul. Name the project and the headline: a model small "
             "enough to fit in a spreadsheet solves 99.7% of puzzles a classical "
             "solver mostly cannot. Then hand to the problem slide.")

    # ---- 2 problem -----------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "The Problem", "Sudoku as a constraint satisfaction task")
    bullets(s, [
        ("A board is a sequence.", "81 symbols over nine digits plus a mask. Each cell is "
         "constrained directly by 20 others, through its row, column and box."),
        ("Solving is iterative.", ["Eliminate candidates, propagate the consequences, repeat. "
         "Hard puzzles need ", ("tens of rounds",), "."]),
        ("Networks are not.", "A denoiser with 12 layers performs 12 rounds, however wide "
         "those layers are. Depth, not capacity, is the bottleneck."),
        ("Our question.", "Can one small block applied many times beat a much larger "
         "network applied once?"),
    ], w=Inches(5.2))
    picture(s, ncmfig / "puzzle_and_solution.png", Inches(5.85), Inches(1.75), w=Inches(3.75),
            caption="A held-out puzzle and its one valid completion")
    chrome(s, n)
    notes(s, "1:15 - Sai Rahul. Lead with the mismatch: constraint propagation is a loop, "
             "a fixed-depth network is not. Everything else follows from that one sentence.")

    # ---- 3 approach ----------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Proposed Solution", "Masked diffusion with a recurrent denoiser")
    bullets(s, [
        ("Masked diffusion.", "Every blank starts masked. A bidirectional transformer "
         "predicts all cells at once, the most confident are committed, and the partly "
         "filled board is fed back."),
        ("Recurrence.", ["One transformer block applied ", ("32 times",), " with shared "
         "weights. Effective depth 32 at the parameter cost of a single layer."]),
        ("Deep supervision.", "Every application is supervised, so each one must be a "
         "valid refinement rather than one step of an entangled function."),
        ("Schedule matching.", "Training mask ratios are drawn from the set the decoder "
         "actually visits, not from a continuous uniform that never sees a full mask."),
    ], w=Inches(9.0), h=Inches(3.2))
    chrome(s, n)
    notes(s, "1:15 - Govind. Three design choices; say plainly that recurrence is prior "
             "work (R-MDM) and that deep supervision is what lets us run 64 applications "
             "at inference after training on 32.")

    # ---- 4 architecture ------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Architecture")
    picture(s, ncmfig / "architecture.png", Inches(0.42), Inches(1.26), w=Inches(9.16))
    chrome(s, n)
    notes(s, "1:30 - Govind. Walk the top row left to right, then the bottom row. Two "
             "things to land: the same weights run 32 times, and the given clues are "
             "excluded from what the decoder may write.")

    # ---- 5 data --------------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Data Preparation", "The benchmark had to be built, not downloaded")
    bullets(s, [
        ("The standard split is saturated.", ["Constraint propagation alone solves ",
         ("1000/1000",), " of the SATNet test set, so it cannot separate methods."]),
        ("So we generate our own.", "100,000 train / 1,000 test. Cells are removed from a "
         "random solved grid one at a time, and a removal is kept only if an exhaustive "
         "counter confirms the solution is still unique."),
        ("Every puzzle is minimal.", "21-28 clues, mean 24.3. No clue can be removed "
         "without making the answer ambiguous."),
        ("A leak we caught.", ["Our first generator reused one solved grid, and ",
         ("767 of 1,000",), " test solutions also appeared in training. An assertion "
         "caught it before any model trained on it."]),
    ], w=Inches(5.5))
    table(s, [["", "SATNet", "Ours"],
              ["train / test", "9,000 / 1,000", "100k / 1,000"],
              ["clues", "32-41", "21-28"],
              ["propagation solves", "100%", ("42.9%",)]],
          Inches(6.25), Inches(1.75), Inches(3.3),
          col_w=[Inches(1.42), Inches(0.94), Inches(0.94)], size=10)
    chrome(s, n)
    notes(s, "1:15 - Sai Rahul. The leak story is worth ten seconds: it shows the "
             "assertions are real. Do not rush the uniqueness check, it is what makes "
             "exact-match accuracy meaningful.")

    # ---- 6 tools -------------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Tools and Technologies")
    bullets(s, [
        ("Model and training.", "PyTorch 2.6, AdamW with cosine decay and warmup, "
         "bfloat16, gradient clipping, batch 256, 120,000 steps."),
        ("Compute.", "NVIDIA A100 and H100 nodes on UMD's Zaratan cluster through SLURM "
         "job arrays; evaluation runs on a laptop GPU in 78 seconds."),
        ("Data and figures.", "NumPy for the puzzle arrays and the classical solvers, "
         "Matplotlib for every figure."),
        ("Baseline comparison.", "ONNX Runtime to execute the published Next-Concept "
         "Modeling checkpoints, with Hugging Face Hub for the weights."),
        ("Written from scratch.", ["No pretrained weights, checkpoints or tokenizers at "
         "any stage. The vocabulary is ", ("ten symbols",), ", written by hand."]),
    ], w=Inches(9.0), h=Inches(3.3))
    chrome(s, n)
    notes(s, "0:30 - Govind. Keep this one quick, it is a checklist slide. The last "
             "bullet is the one that matters to the grader.")

    # ---- 7 evaluation --------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Evaluation", "What we measure, and against what")
    bullets(s, [
        ("Board accuracy.", ["All ", ("81 of 81",), " cells must match the unique "
         "solution. Nothing partial counts."]),
        ("Why not per-cell.", "About 24 cells are given, so copying the clues already "
         "scores well while solving nothing."),
        ("Classical baselines, measured here.", "Constraint propagation with no search, "
         "greedy most-constrained-variable, and full backtracking as the ceiling."),
        ("Neural baselines, same objective.", "A 12-layer and a 32-layer feed-forward "
         "denoiser, plus an autoregressive control."),
        ("State of the art.", "The published NCM checkpoints, scored on our own boards."),
    ], w=Inches(9.0), h=Inches(3.3))
    chrome(s, n)
    notes(s, "1:00 - Sai Rahul. Stress that every baseline number on the next slide was "
             "measured by us on the same thousand puzzles, not quoted from a paper.")

    # ---- 8 results -----------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Results", "1,000 held-out puzzles, all 81 cells correct")
    table(s, [["method", "params", "1 pass", "best"],
              ["constraint propagation", "-", "-", "42.90%"],
              ["greedy MRV", "-", "-", "5.90%"],
              ["feed-forward, 12 layers", "37.9M", "40.10%", "88.90%"],
              ["feed-forward, 32 layers", "6.34M", "70.20%", "94.50%"],
              ["recurrent, ours", ("212k",), ("97.35%",), ("99.70%",)],
              ["full backtracking search", "-", "-", "100%"]],
          Inches(0.6), Inches(1.6), Inches(5.0),
          col_w=[Inches(2.1), Inches(0.98), Inches(0.96), Inches(0.96)], size=10)
    tf = textbox(s, Inches(0.6), Inches(4.17), Inches(5.0), Inches(0.9))
    p = tf.paragraphs[0]
    run(p, "Parameters fall, accuracy rises: ", size=12, bold=True, color=STRONG)
    run(p, "37.9M to 6.34M to 212k against 88.9%, 94.5%, 99.7%. Capacity was never "
           "the bottleneck.", size=12)
    picture(s, fig / "sud_fig1_passes.png", Inches(5.9), Inches(1.52), w=Inches(3.8),
            caption="Accuracy against denoising passes; dotted lines are the classical solvers")
    chrome(s, n)
    notes(s, "1:30 - Sai Rahul. This is the core slide. Say the monotone line out loud: "
             "parameters down, accuracy up. Backtracking gets 100% but it is exact "
             "search, 423 nodes per puzzle, not a learned model.")

    # ---- 9 ablations ---------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "What Each Ingredient Is Worth", "Removing one piece at a time, two seeds each")
    table(s, [["configuration", "board accuracy", "cost"],
              ["full method", "99.70%", "-"],
              ["without deep supervision", "97.75%", ("-1.95",)],
              ["plain objective, no schedule matching", "96.55%", ("-3.15",)]],
          Inches(0.6), Inches(1.62), Inches(5.1),
          col_w=[Inches(2.76), Inches(1.22), Inches(1.12)], size=10)
    bullets(s, [
        ("Recurrence extrapolates.", ["Trained at 32 applications, evaluated at 64 "
         "without retraining: ", ("98.3% to 99.4%",), ". At 128 it becomes unstable."]),
    ], x=Inches(0.6), y=Inches(3.25), w=Inches(5.1), h=Inches(1.3), size=12)
    picture(s, fig / "sud_fig3_rsweep.png", Inches(6.05), Inches(1.5), w=Inches(3.6),
            caption="Accuracy against applications at inference")
    chrome(s, n)
    notes(s, "1:00 - Govind. Deep supervision is the load-bearing piece and it is also "
             "what makes the extrapolation work, so connect the table to the figure.")

    # ---- 10 demo -------------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Live Demo", "One puzzle, three solvers, side by side")
    bullets(s, [
        ("Constraint propagation", ["stalls with ", ("37 cells",), " it cannot deduce."]),
        ("Ours", [" starts 14 cells wrong at one pass and is ", ("solved by 61",), "."]),
        ("NCM", [" fills its twelve levels and finishes ", ("12 cells short",), "."]),
    ], x=Inches(0.6), y=Inches(1.55), w=Inches(4.3), h=Inches(2.2), size=13)
    tf = textbox(s, Inches(0.6), Inches(3.6), Inches(4.3), Inches(1.4))
    p = tf.paragraphs[0]
    run(p, "python ncm/demo.py --index 578", size=11, bold=True, color=STRONG,
        font="Consolas")
    p2 = tf.add_paragraph()
    p2.space_before = Pt(6)
    run(p2, "Runs on a laptop in about four seconds. The still on the right is the final "
            "board; the recording beneath it plays the whole solve.", size=11, color=GREY)
    movie, poster = ncmfig / "demo.mp4", ncmfig / "demo_poster.png"
    if movie.exists() and poster.exists():
        # the poster is 600x620, so keep that aspect inside the space available
        s.shapes.add_movie(str(movie), Inches(6.01), Inches(1.48), Inches(2.82), Inches(2.91),
                           poster_frame_image=str(poster), mime_type="video/mp4")
        cap = textbox(s, Inches(5.2), Inches(4.52), Inches(4.4), Inches(0.4))
        pc = cap.paragraphs[0]
        pc.alignment = PP_ALIGN.CENTER
        run(pc, "Recorded run. Click to play in PowerPoint; in a PDF copy the same clip "
                "loops at github.com/GIND123/MSML612", size=9, italic=True, color=GREY)
    else:
        picture(s, fig / "sud_fig5_grids.png", Inches(5.2), Inches(1.55), w=Inches(4.4),
                caption="Model output after 1, 4, 16 and 61 passes; red is wrong")
    chrome(s, n)
    notes(s, "2:00 - Govind runs it live. Open the terminal before the talk starts and "
             "leave it on this command. If anything stalls, play demo.mp4 from this "
             "slide instead and keep talking.")

    # ---- 11 state of the art -------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Against the State of the Art", "Next-Concept Modeling, measured on our benchmark")
    bullets(s, [
        ("Published checkpoints, our puzzles.", ["NCM reaches a board in 12 passes using "
         "a learned coarse-to-fine code hierarchy. We verified the export against its "
         "own fixtures, then scored it on the ", ("same 1,000 boards",), "."]),
        ("", [("30.40%",), " for NCM at 25M parameters, against ", ("99.70%",),
              " for ours at 212k."], "sub"),
        ("Read it carefully.", "Their models were trained on 30-40 clue puzzles; ours "
         "carry 21-28. This is out of distribution for them, so it is not a claim to "
         "beat NCM."),
        ("What does follow.", "A state-of-the-art model scores below a correct classical "
         "solver here, which is the strongest evidence that the benchmark is hard."),
    ], w=Inches(4.9))
    picture(s, ncmfig / "difficulty_curve.png", Inches(5.55), Inches(1.5), w=Inches(4.1),
            caption="All three solvers, same boards, by clue count")
    chrome(s, n)
    notes(s, "1:30 - Sai Rahul. Be scrupulous about the distribution caveat; if you are "
             "asked, the honest answer is that a like-for-like comparison needs their "
             "benchmark too, which we did not have compute for.")

    # ---- 12 corrections -------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Two Things We Got Wrong", "Both found by checking our own work")
    bullets(s, [
        ("A claim we withdrew.", ["We reported that re-injecting the input at every "
         "application was worth 5.6 points. The two runs had different batch sizes, so "
         "it was measuring batch size. Matched properly it is worth ", ("0.05 points",),
         ", and the claim is gone."]),
        ("A baseline we had handicapped.", ["Our propagation solver wrote several "
         "deductions against one stale candidate set, so it contradicted itself and gave "
         "up on ", ("875 of 1,000",), " puzzles. Fixed, it solves ", ("42.9%",),
         ", not 3.0%."]),
        ("What that costs us.", "The margin over a classical solver drops from 33x to "
         "2.3x. We report the corrected number."),
    ], w=Inches(9.0), h=Inches(3.3))
    chrome(s, n)
    notes(s, "1:15 - Govind. Do not apologise, state it. Finding a bug that makes your "
             "own result look weaker is the strongest evidence that the rest was checked.")

    # ---- 13 limitations -------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "Limitations and Future Scope")
    bullets(s, [
        ("The architecture is not ours.", "Recursive masked diffusion is established "
         "work (R-MDM, 2026). We reproduce it independently at a much smaller scale."),
        ("Selection on the test set.", "The best column is a maximum over decoding "
         "settings chosen on the test set. A validation split is the first fix."),
        ("Thin seeds.", "Several configurations have a single seed, and seeds vary "
         "widely at low pass counts."),
        ("The benchmark no longer stresses the model.", "Accuracy is flat at 99-100% "
         "across 22-27 clues. Harder instances, 17-21 clues, are the next step."),
        ("Next.", "A like-for-like run on NCM's own benchmark, and whether recurrence "
         "transfers to other constraint families."),
    ], w=Inches(9.0), h=Inches(3.4))
    chrome(s, n)
    notes(s, "0:45 - Sai Rahul. Keep it brisk and do not editorialise. These are the "
             "questions you want asked, because you have answers for all of them.")

    # ---- 14 references --------------------------------------------------
    n += 1
    s = blank(prs)
    title(s, "References")

    REFS = [
        ("Carballo-Castro, A., Piskorz, J., Rauba, P., van der Schaar, M., Frossard, P. ",
         "Recursive Scaling in Masked Diffusion Models.", " Preprint, 2026. arXiv:2606.18022."),
        ("Kumbong, H., Khare, I. S., Mlauzi, I., Woen, A., Ding, C., Buchanan, E. K., "
         "Arora, S., Mirhoseini, A., Ré, C. ",
         "Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation.",
         " Preprint, 2026. arXiv:2610.14162."),
        ("Sahoo, S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J., "
         "Rush, A., Kuleshov, V. ",
         "Simple and Effective Masked Diffusion Language Models.", " NeurIPS, 2024."),
        ("Austin, J., Johnson, D. D., Ho, J., Tarlow, D., van den Berg, R. ",
         "Structured Denoising Diffusion Models in Discrete State-Spaces.", " NeurIPS, 2021."),
        ("Wang, P.-W., Donti, P., Wilder, B., Kolter, Z. ",
         "SATNet: Bridging Deep Learning and Logical Reasoning with a Differentiable "
         "Satisfiability Solver.", " ICML, 2019."),
        ("Yang, Z., Ishay, A., Lee, J. ",
         "Learning to Solve Constraint Satisfaction Problems with Recurrent Transformer.",
         " ICLR, 2023. arXiv:2307.04895."),
        ("Palm, R., Paquet, U., Winther, O. ",
         "Recurrent Relational Networks.", " NeurIPS, 2018."),
        ("Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., "
         "Kaiser, Ł., Polosukhin, I. ",
         "Attention Is All You Need.", " NeurIPS, 2017."),
    ]

    tf = textbox(s, Inches(0.6), Inches(1.32), Inches(8.9), Inches(3.3))
    for i, (authors, work, venue) in enumerate(REFS, 1):
        p = tf.paragraphs[0] if i == 1 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 0.95
        run(p, f"[{i}]  ", size=9.5, bold=True, color=STRONG)
        run(p, authors, size=9.5)
        run(p, work, size=9.5, italic=True, color=STRONG)
        run(p, venue, size=9.5)

    bar = textbox(s, Inches(0.6), Inches(4.18), Inches(8.9), Inches(0.6))
    p = bar.paragraphs[0]
    run(p, "Code  ", size=10.5, bold=True, color=STRONG)
    run(p, "github.com/GIND123/MSML612", size=10.5)
    run(p, "        Data and checkpoints  ", size=10.5, bold=True, color=STRONG)
    run(p, "huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion", size=10.5)
    p2 = bar.add_paragraph()
    p2.space_before = Pt(5)
    run(p2, "Every number in this deck is reproduced by ", size=10.5, color=GREY)
    run(p2, "python reproduce.py", size=10.5, bold=True, color=STRONG, font="Consolas")
    run(p2, "  —  six of six matched.", size=10.5, color=GREY)
    chrome(s, n)
    notes(s, "0:15 - leave this up for the five minutes of questions. If asked how a "
             "claim can be checked, the answer is the last line: one command, no training.")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"wrote {out}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "Project Submission" /
                                         "MSML612_Project_Presentation.pptx"))
    build(ap.parse_args().out)
