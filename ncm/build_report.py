"""Build the final report.

Same house style as the rest of the coursework: US Letter, Calibri, a centred
title with a rule under it, numbered black headings, grey table headers, page
numbers in the footer. Figures come from the repository, so the document cannot
drift from what was measured.

    python ncm/build_report.py --out "E:/MS Sem 3/DL/Project Submission/MSML612_Project_Report.docx"
"""
import argparse
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

BODY_PT, SMALL_PT = Pt(11), Pt(10)
INK = RGBColor(0x00, 0x00, 0x00)
GREY = RGBColor(0x59, 0x59, 0x59)


# ----------------------------------------------------------------- helpers ---
def _border(p, edge="bottom", sz=6, color="000000"):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:space"), "4")
    e.set(qn("w:color"), color)
    bdr.append(e)
    pPr.append(bdr)


def _shade(cell, fill="D9D9D9"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _page_numbers(section):
    """A real PAGE field: begin / instrText / separate / result / end, each its own run."""
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def _run(child):
        r = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        for tag, val in (("w:rFonts", None), ("w:sz", "18"), ("w:color", "595959")):
            e = OxmlElement(tag)
            if tag == "w:rFonts":
                e.set(qn("w:ascii"), "Calibri")
                e.set(qn("w:hAnsi"), "Calibri")
            else:
                e.set(qn("w:val"), val)
            rPr.append(e)
        r.append(rPr)
        r.append(child)
        p._p.append(r)

    for kind in ("begin",):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        _run(e)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    _run(instr)
    for kind in ("separate", "end"):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        _run(e)


def para(doc, text="", *, size=BODY_PT, bold=False, italic=False, color=INK,
         align=None, after=8, before=0, line=1.15):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.line_spacing = line
    if align:
        p.alignment = align
    if text:
        r = p.add_run(text)
        r.font.size = size
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = color
        r.font.name = "Calibri"
    return p


def rich(doc, parts, *, size=BODY_PT, after=8, line=1.15, bullet=False):
    """parts: list of str or (str, 'b'|'i') for bold / italic runs."""
    p = doc.add_paragraph(style="List Bullet" if bullet else None)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line
    for part in parts:
        text, style = (part, "") if isinstance(part, str) else part
        r = p.add_run(text)
        r.font.size = size
        r.bold = "b" in style
        r.italic = "i" in style
        r.font.color.rgb = INK
        r.font.name = "Calibri"
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(13 if level == 1 else 11.5)
    r.font.color.rgb = INK
    r.font.name = "Calibri"
    return p


def table(doc, rows, widths=None, *, size=SMALL_PT, caption=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    trPr.append(hdr)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            if widths:
                cell.width = widths[c]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            if c and r:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            emph = isinstance(val, tuple)
            run = p.add_run(val[0] if emph else str(val))
            run.font.size = size
            run.font.name = "Calibri"
            run.bold = r == 0 or emph
            run.font.color.rgb = INK
            if r == 0:
                _shade(cell)
    if caption:
        para(doc, caption, size=Pt(9), italic=True, color=GREY,
             align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=10)
    return t


def figure(doc, path, width, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(str(path), width=width)
    para(doc, caption, size=Pt(9), italic=True, color=GREY,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=10)


# -------------------------------------------------------------------- build ---
def build(out):
    doc = docx.Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = BODY_PT

    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.top_margin, s.bottom_margin = Inches(0.8), Inches(0.8)
    s.left_margin, s.right_margin = Inches(0.85), Inches(0.85)
    _page_numbers(s)

    fig, ncmfig = ROOT / "figures", HERE / "figures"
    FULL = Inches(6.3)

    # ---- title block --------------------------------------------------
    t = para(doc, "Recursive Masked Diffusion for Constraint Satisfaction",
             size=Pt(17), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    sub = para(doc, "Solving Hard Sudoku with 212,000 Parameters",
               size=Pt(13), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    _border(sub)
    para(doc, "Sai Rahul Meda  ·  Govind Arun Kumar", size=Pt(11), bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=1, before=6)
    para(doc, "MSML 612 Deep Learning, Section PCS1  ·  Dr. Samet Ayhan  ·  December 2026",
         size=Pt(10), color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "Source code: github.com/GIND123/MSML612", size=Pt(10), color=GREY,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=12)

    # ---- 1 abstract ----------------------------------------------------
    heading(doc, "1.  Abstract")
    para(doc, "Constraint propagation is an iterative algorithm, while a masked diffusion "
              "denoiser is a fixed-depth network: it performs as many rounds of reasoning as "
              "it has layers, however wide those layers are. We make the denoiser recurrent. "
              "A single transformer block is applied thirty-two times with shared weights and "
              "supervised after every application, giving an effective depth of thirty-two at "
              "the parameter cost of one layer. On a Sudoku benchmark we generate ourselves, "
              "in which every puzzle is minimal and verified to have exactly one solution, "
              "this 212,000-parameter model solves 99.60% of held-out boards exactly at a "
              "single decoding setting fixed in advance for every system. A "
              "37.9M-parameter feed-forward denoiser trained on the same data and objective "
              "reaches 88.35%, and a 6.34M-parameter model with thirty-two unshared layers "
              "reaches 92.30%. Parameters fall by a factor of 180 while accuracy rises, and "
              "the gap widens as the inference budget shrinks: restricted to one pass the "
              "same two models score 97.35% and 40.10%. We "
              "measure classical solvers that this literature usually omits, and we evaluate "
              "the published Next-Concept Modeling checkpoints on our own boards as a "
              "state-of-the-art reference; trained from scratch on our own training split "
              "with 4.5x our training compute, that architecture reaches 3.90%. The model "
              "transfers without retuning: scored zero-shot on the Recurrent Relational "
              "Network benchmark it solves 99.91% of 18,000 puzzles, against the 99.50% "
              "reported by a 211,000-parameter Recurrent Transformer trained on that split. "
              "We also report two corrections to our own earlier results, one of which "
              "reduces our reported margin over a classical solver from 33x to 2.3x, and one "
              "of which withdraws a component we had claimed.")
    # ---- 2 problem -----------------------------------------------------
    heading(doc, "2.  Problem Statement")
    para(doc, "A Sudoku board is a sequence of 81 symbols drawn from a vocabulary of nine "
              "digits plus a mask token. Each cell is constrained directly by twenty others, "
              "through its row, its column and its three-by-three box, and indirectly by the "
              "remaining sixty through chains of implication. Given a puzzle with a unique "
              "solution and roughly twenty-four clues, the task is to fill every remaining "
              "cell so that all eighty-one match that solution. Nothing partial counts.")
    para(doc, "The difficulty is depth rather than capacity. Solving a hard puzzle means "
              "repeating one loop many times: eliminate the candidates a clue rules out, "
              "propagate the consequences, repeat. A denoiser with twelve layers can perform "
              "twelve such rounds and no more. Widening those layers does not add rounds, and "
              "our measurements bear this out directly: the largest model we trained is also "
              "among the weakest.")
    para(doc, "Two properties make this a good testbed for a deep learning project. The "
              "ground truth is exact, because a puzzle with a verified unique solution has "
              "precisely one correct output and needs no evaluator model or human judgement. "
              "And the task is small enough to train end to end many times, which makes "
              "ablations affordable: our main model fits in 212,000 parameters and is scored "
              "on a thousand puzzles in seventy-eight seconds on a laptop GPU.")
    figure(doc, ncmfig / "puzzle_and_solution.png", Inches(5.4),
           "Figure 1. A held-out puzzle from our test set with twenty-three clues, and its "
           "one valid completion. Shaded cells are given.")

    heading(doc, "2.1  Contributions", 2)
    para(doc, "This work takes an established architecture, reproduces it at a much smaller "
              "scale, and tests it against baselines the surrounding literature does not "
              "report. Its contributions are:", after=6)
    for item in [
        "A Sudoku benchmark that discriminates. 100,000 training and 1,000 test puzzles, "
        "every one minimal, with uniqueness re-verified after each cell removal and "
        "train/test solutions disjoint even under digit relabelling. A search-free classical "
        "solver finishes 42.9% of it, against 100% of the standard SATNet split.",
        "An independent reproduction, at 212,000 parameters, of the finding that recursive "
        "depth substitutes for parameter count: 99.60% board accuracy, against 88.35% for a "
        "37.9M-parameter feed-forward denoiser trained on the same objective and data.",
        "Classical solver baselines measured on the same boards as every learned model: "
        "constraint propagation, greedy most-constrained-variable, and full backtracking "
        "with its search cost. This comparison is usually omitted.",
        "A measured comparison against the published state of the art rather than a cited "
        "one, scoring the released Next-Concept Modeling checkpoints on our benchmark after "
        "verifying the export against its own fixtures, and then training that same "
        "architecture from scratch on our own training split to remove the data confound.",
        "External validation on a benchmark we did not build. Scored zero-shot on the "
        "Recurrent Relational Network split, the model solves 99.91% of 18,000 puzzles and "
        "99.3% of the hardest 17-clue ones, having never seen a puzzle with fewer than "
        "twenty clues.",
        "Training and inference cost measured rather than argued, with a per-run record of "
        "steps, epochs, hardware and wall-clock time, and published training logs.",
        "Two corrections against our own earlier results, one of which reduces the reported "
        "margin over a classical solver from 33x to 2.3x, and a single command that "
        "re-measures every number in this report.",
    ]:
        p = rich(doc, [(item, "")], size=Pt(10.5), after=5, bullet=True)
        p.paragraph_format.left_indent = Inches(0.42)

    para(doc, "Both authors contributed equally. Sai Rahul Meda built the benchmark and its "
              "verification, the classical baselines and the evaluation harness; Govind Arun "
              "Kumar built the recurrent denoiser and the training objective and ran the "
              "experiments. The design, the correctness audit and the write-up were joint.",
         size=Pt(10.5), before=6)

    heading(doc, "2.2  Results at a glance", 2)
    para(doc, "Every row is measured by us on the stated test set. Our figures are the mean "
              "of two seeds at one decoding setting fixed in advance; rows marked reported "
              "are the comparison system's own published figure on the same split, which we "
              "did not rerun. Where a p-value is given it is a one-sided binomial test of "
              "our count against that published rate held fixed, which is the strongest test "
              "available without the other system's per-puzzle outputs.", size=Pt(10.5),
         after=6)
    table(doc, [["test", "ours", "best comparison", "margin"],
                ["our benchmark, 61 passes", "99.60%",
                 "88.35%, 37.9M denoiser, same data and objective", "+11.25 pts, 180x fewer params"],
                ["our benchmark, 1 pass", "97.35%", "40.10%, the same 37.9M model", "+57.25 pts"],
                ["our benchmark, against search-free solving", "99.60%",
                 "42.90%, constraint propagation", "2.3x"],
                ["our benchmark, against the published NCM checkpoint", "99.60%",
                 "30.40%, NCM, 25M", "+69.2 pts"],
                ["NCM's hardest level, 30 clues", "99.9% at 1 pass",
                 "86.6%, NCM, 25M, 12 passes", "+13.3 pts, 120x fewer params"],
                ["RRN test split, 18,000 puzzles, zero-shot", "99.91%",
                 "99.5% reported, Recurrent Transformer, 211k", "p < 1e-12"],
                ["RRN, 1 pass, nearest to matched depth", "99.69%",
                 "99.5% reported, same system", "p = 0.002"],
                ["RRN, 17-clue column, 1,000 puzzles", "99.30%",
                 "96.7% reported, Recurrent Transformer and RRN; 6.1% SATNet",
                 "p < 1e-7"],
                ["Sudoku-Extreme, zero-shot", "40.25%",
                 "87.4% reported, TRM, 5M, trained on it", "-47.2 pts, see 7.5"]],
          widths=[Inches(2.08), Inches(0.82), Inches(2.0), Inches(1.4)],
          caption="Table 2. Summary of every comparison in this report, including the one we "
                  "lose. Sections 7.2 to 7.5 give the measurements and their caveats.")

    # ---- 3 related work -------------------------------------------------
    heading(doc, "3.  Related Work")
    rich(doc, [("Masked diffusion language models. ", "b"),
               "Discrete diffusion over an absorbing state was introduced by Austin et al. "
               "(2021) and simplified by Sahoo et al. (2024), whose MDLM objective we adopt. "
               "These models begin from a fully masked sequence, predict every position in "
               "parallel with a bidirectional transformer, commit the most confident "
               "predictions and feed the partially filled sequence back. Their appeal is "
               "parallel generation; their weakness is that quality degrades as more "
               "positions are committed per pass."])
    rich(doc, [("Recurrent and weight-shared depth. ", "b"),
               "Applying one block repeatedly is an old idea, from Universal Transformers "
               "(Dehghani et al., 2019) onwards. Yang, Ishay and Lee (2023) apply a recurrent "
               "transformer to constraint satisfaction directly, reaching 99.5% on Sudoku "
               "with 211,000 parameters, and we match their width, depth and recurrence count "
               "so that our comparison isolates the diffusion framing rather than scale."])
    rich(doc, [("Recursion inside diffusion. ", "b"),
               "Carballo-Castro et al. (2026) introduce Recursive Masked Diffusion Models, "
               "which apply a shared block repeatedly inside each denoising step and "
               "supervise every application. ", ("This is the mechanism our model uses, and "
               "it is their contribution, not ours.", "b"), " We arrived at the architecture "
               "independently, identified their work afterwards, and reproduce their central "
               "finding — that recursive depth substitutes for parameter count — at two "
               "independent training budgets and at a far smaller scale."])
    rich(doc, [("Coarse-to-fine generation. ", "b"),
               "Kumbong, Khare et al. (2026) take a different route to the same goal with "
               "Next-Concept Modeling, which encodes a sequence into a hierarchy of discrete "
               "codes and generates them from coarse to fine in twelve function evaluations. "
               "Because their Sudoku checkpoints are published, we are able to measure them "
               "on our benchmark rather than cite them, which is the state-of-the-art "
               "comparison reported in Section 7.4."])
    rich(doc, [("Learned Sudoku solvers, and where deep supervision comes from. ", "b"),
               "SATNet (Wang et al., 2019) reports 98.3% on its own split, and Recurrent "
               "Relational Networks (Palm et al., 2018) report 96.7% on seventeen-clue "
               "puzzles. We use the SATNet split only as a sanity check, for the reason "
               "given in Section 4. Supervising every iteration rather than only the last "
               "is not our idea either: Palm et al. take a loss at every message-passing "
               "step, and Yang et al. (2023) do the same across their recurrences. We adopt "
               "the device and measure what it is worth inside a diffusion objective "
               "(Table 8), which is the part that was open."])
    rich(doc, [("Discrete diffusion on Sudoku, and why the split matters. ", "b"),
               "Ye et al. (2025) reach 100% on Sudoku with a 6M-parameter multi-granularity "
               "diffusion model, against 20.7% for their autoregressive comparison. Their "
               "split is 100,000 training and 1,000 test puzzles drawn from Park's "
               "one-million-game collection; the paper does not state the clue counts and "
               "reports no search-free classical baseline on it. We therefore cannot place "
               "our 99.60% beside their 100%, and we do not. The point is the one Section "
               "4.1 makes: a Sudoku result is uninterpretable without knowing what a "
               "forty-line solver scores on the same boards, and that figure is almost "
               "never reported."])
    rich(doc, [("Decoding order is a first-class variable. ", "b"),
               "Kim et al. (2025) show that on Sudoku the order in which a masked diffusion "
               "model commits cells dominates its accuracy: adaptive decoding takes a "
               "pretrained model from under 7% to roughly 90%, beating autoregressive "
               "models seven times larger. Our confidence-threshold and entropy-budget "
               "decoders are instances of the adaptive family they analyse, and their "
               "result is the reason Section 7.2 fixes one decoding setting in advance "
               "rather than reporting the best of a sweep. When the decoder is that "
               "sensitive, a maximum over seventeen configurations is reporting the search, "
               "not the model."])
    rich(doc, [("Current recursive reasoners. ", "b"),
               "A 2025 to 2026 line of work reports on Sudoku-Extreme, a harder benchmark "
               "whose puzzles mostly require search: the Hierarchical Reasoning Model (Wang "
               "et al., 2025) at 55.0%, TRM (Jolicoeur-Martineau, 2025) at 87.4% with 5M "
               "parameters, a binary discrete diffusion solver (Casado Noguerales et al., "
               "2026) at 96.27%, and a recurrent diffusion model with persistent state "
               "(Drozdova et al., 2026) at 99.90%. These systems train on that benchmark "
               "and we do not, so they are not a like-for-like comparison; Section 7.5 "
               "reports where our model lands against them zero-shot, which is well behind."])

    # ---- 4 data ---------------------------------------------------------
    heading(doc, "4.  Data Preparation and Curation")
    heading(doc, "4.1  Why the standard benchmark was rejected", 2)
    para(doc, "We began with the Sudoku split released with SATNet: 9,000 training and 1,000 "
              "test puzzles. We verified it first, confirming that every label is a valid "
              "solution, that every clue agrees with its solution and that no test puzzle "
              "appears in training. We then measured how hard it is. A search-free "
              "constraint-propagation routine of about forty lines, using only naked and "
              "hidden singles, solves all 1,000 of its test puzzles. Its clue counts explain "
              "why: 32 to 41 per puzzle, mean 36.2. Published accuracies on that split, "
              "including SATNet's own 98.3%, therefore sit below what a classical solver "
              "achieves in milliseconds, and the split cannot separate one method from "
              "another.")
    heading(doc, "4.2  The benchmark we generated", 2)
    para(doc, "Our primary dataset is 100,000 training and 1,000 test puzzles produced by "
              "src/gen_hard_sudoku.py. Generation proceeds in two stages. A complete grid "
              "comes from a randomised backtracking fill of an empty board, which reaches the "
              "full space of roughly 6.7 x 10^21 valid grids. Cells are then removed in a "
              "random order, and a removal is kept only if an exhaustive counter confirms the "
              "puzzle still has exactly one solution. The result is a minimal puzzle: no clue "
              "can be removed without making the answer ambiguous. Because uniqueness is "
              "re-verified after every single removal, exact-match accuracy remains a "
              "well-defined quantity throughout.")
    para(doc, "Minimality matters more than clue count does. A twenty-four clue puzzle built "
              "by stopping at twenty-four clues is a far easier object than a twenty-four "
              "clue minimal puzzle; we measured 45.8% against 42.9% for constraint "
              "propagation on the two constructions. All reported numbers use minimal "
              "puzzles.")
    heading(doc, "4.3  A leak we caught before training", 2)
    para(doc, "This is the second generator we wrote. The first applied the Sudoku symmetry "
              "group to a single solved grid, which was far faster and entirely wrong: every "
              "puzzle lay in one equivalence class, and 767 of the 1,000 test solutions also "
              "appeared in the training set. An assertion that canonicalises each solution "
              "under digit relabelling and checks for overlap caught this before any model "
              "was trained on the data. The assertion was kept, and the slower generator with "
              "it. Training uses digit relabelling as augmentation, a genuine Sudoku symmetry "
              "that leaves the constraint structure untouched, which is exactly why the "
              "leakage check quotients by it.")
    table(doc, [["property", "SATNet split", "ours (generated)"],
                ["training / test puzzles", "9,000 / 1,000", "100,000 / 1,000"],
                ["clues per test puzzle", "32–41 (mean 36.2)", "21–28 (mean 24.3)"],
                ["every puzzle minimal", "not by construction", "yes"],
                ["uniqueness verified", "not reported", "after every removal"],
                ["train/test solution overlap", "0", "0, including under relabelling"],
                ["solved by propagation alone", "1,000 / 1,000 (100%)", ("429 / 1,000 (42.9%)",)]],
          widths=[Inches(1.9), Inches(2.0), Inches(2.4)],
          caption="Table 1. The public split against the benchmark we generated.")

    # ---- 5 architecture --------------------------------------------------
    heading(doc, "5.  Architecture and Its Significance")
    para(doc, "The model is a single pre-norm transformer block — multi-head self-attention "
              "with four heads at width 128, followed by a feed-forward layer with the usual "
              "four-times expansion — applied thirty-two times with shared weights. Attention "
              "is fully bidirectional, position is encoded by learned absolute embeddings, "
              "and the vocabulary is ten symbols. The total is 211,968 parameters, which is "
              "one layer's worth of weights carrying thirty-two applications of depth.")
    figure(doc, ncmfig / "architecture.png", FULL,
           "Figure 2. Training above, inference below. The same weights run thirty-two times, "
           "every application is supervised, and the given clues are excluded from the cells "
           "the decoder may write.")
    rich(doc, [("Deep supervision. ", "b"),
               "Every one of the thirty-two applications produces logits, and all of them "
               "enter the loss with a linear ramp weight. This forces each application to be "
               "a valid one-step refinement rather than one step of a single entangled "
               "thirty-two-step function. It is the load-bearing component: removing it costs "
               "2.30 points at sixty-one passes and 4.00 at one, and it is what makes the extrapolation in Section 7.3 possible."])
    rich(doc, [("Input injection. ", "b"),
               "The token embedding is re-added before each application, on the reasoning "
               "that the clue signal would otherwise decay through thirty-two repetitions of "
               "the same block. Our own matched measurement does not support that reasoning "
               "(Section 7.5), and we no longer claim it helps."])
    rich(doc, [("Schedule matching. ", "b"),
               "Standard masked diffusion draws the masking ratio from a continuous uniform "
               "distribution, which assigns probability zero to the fully masked state that "
               "every decode actually starts from. We draw instead from the discrete set of "
               "ratios the decoder visits, and add an explicit fully-masked term. This is "
               "worth 4.30 points at sixty-one passes and 10.00 at one."])
    rich(doc, [("A structural guarantee. ", "b"),
               "Given clues are never masked, never supervised and excluded from the set of "
               "positions the decoder may fill. The model therefore cannot contradict the "
               "puzzle it was given. This is enforced by construction rather than learned, "
               "and it is a property the published NCM checkpoints do not have: they "
               "overwrote a given clue on 0.9% of our test puzzles."])
    para(doc, "The significance of the design is that it separates two things normally "
              "confounded. Depth and parameter count usually rise together, so a deeper model "
              "is also a larger one. Weight sharing holds the parameter count at one layer "
              "while the depth rises, which makes it possible to ask which of the two the "
              "task actually needs. On this task the answer is unambiguous, and it is depth.")

    # ---- 6 implementation ------------------------------------------------
    heading(doc, "6.  Implementation and Tools")
    para(doc, "Everything is written from scratch in PyTorch. No pretrained weights, "
              "checkpoints, tokenizers or embeddings are used at any stage; every model is "
              "randomly initialised and the ten-symbol vocabulary is written by hand. "
              "Searching the source tree for from_pretrained, AutoModel, AutoTokenizer, "
              "torch.hub or timm returns nothing.")
    table(doc, [["component", "choice"],
                ["framework", "PyTorch 2.6, bfloat16 autocast, gradient clipping at 1.0"],
                ["optimiser", "AdamW, learning rate 3e-4, weight decay 0.01, cosine decay with warmup"],
                ["training budget", "batch 256, 120,000 steps (150,000 for the 12-layer baseline)"],
                ["compute", "NVIDIA A100 and H100 nodes on UMD's Zaratan cluster, via SLURM job arrays"],
                ["evaluation", "a single laptop GPU; the full test set takes 78 seconds"],
                ["data and figures", "NumPy for the puzzle arrays and the classical solvers, Matplotlib for figures"],
                ["baseline execution", "ONNX Runtime and Hugging Face Hub, for the published NCM checkpoints"]],
          widths=[Inches(1.5), Inches(4.8)],
          caption="Table 3. Implementation tools.")
    para(doc, "The repository is organised so that results can be rebuilt without rerunning "
              "training. Each training run writes a result.json beside its checkpoint, every "
              "figure is generated from those files rather than hand-entered, and the "
              "evaluation harness for the published baseline verifies the downloaded model "
              "against its own shipped fixtures before scoring anything with it.")
    para(doc, "One command checks the whole report. python reproduce.py downloads the "
              "published test set and checkpoints if they are absent, measures every system "
              "in Table 7 and Table 9 on the same thousand puzzles, and prints each "
              "measurement beside the figure this report states. It trains nothing and takes "
              "about ten minutes on a CPU or ninety seconds on one GPU. On the full test set "
              "all six measurements match: the classical solvers exactly, including 423 "
              "search nodes per puzzle, and the two diffusion decoders within a few tenths of "
              "a point, which is the sampling in their commit step.")

    # ---- 6.1 training protocol -------------------------------------------
    heading(doc, "6.1  Training protocol", 2)
    para(doc, "Every model in this report was trained from random initialisation with the "
              "same optimiser and schedule, so that the arms differ only in the component "
              "under test. Training samples a batch of puzzles with replacement at each step, "
              "so the natural unit is the step rather than the epoch; we state both. One "
              "epoch is 100,000 puzzles, so at batch 256 a 120,000-step run sees 30.7 million "
              "examples, or 307.2 epochs of the training split. Digit relabelling is resampled "
              "every batch, so the model almost never sees the identical board twice even "
              "across 307 epochs.")
    para(doc, "One setting is not held constant and should be called out. The 37.9M "
              "baseline trains at 1e-4 where the 212k and 6.34M models train at 3e-4, "
              "following the ordinary practice of lowering the learning rate as width "
              "grows; at 512 wide and twelve layers it is a different optimisation problem "
              "from a 128-wide block. Each rate was chosen once for its model scale and "
              "neither was swept, which Section 8 records as a limitation.")
    table(doc, [["setting", "value"],
                ["objective", "schedule-matched masked diffusion, K = 8 decoding passes, lambda = 1.0"],
                ["recurrence", "R = 32 applications in training, 64 at inference, weights shared"],
                ["supervision", "loss after every application, weighted (r + 1) / R"],
                ["optimiser", "AdamW, weight decay 0.01, gradient clipping 1.0, bfloat16 autocast"],
                ["learning rate", "3e-4 for the 212k and 6.34M models, 1e-4 for the 37.9M baseline"],
                ["schedule", "linear warmup (3,000 steps; 4,000 for the 37.9M baseline), then cosine decay to zero"],
                ["batch and steps", "256 for 120,000 steps; 150,000 for the 37.9M baseline; 64 for the matched injection arms"],
                ["epochs", "307.2 at 120,000 steps, 384.0 at 150,000, 70.4 for the batch-64 arms"],
                ["augmentation", "random digit relabelling resampled per batch"],
                ["seeds", "two per configuration except where Table 7 and Table 8 state otherwise"]],
          widths=[Inches(1.45), Inches(4.85)],
          caption="Table 4. Training configuration, identical across arms except for the "
                  "component being ablated.")

    # ---- 6.2 evidence -----------------------------------------------------
    heading(doc, "6.2  Evidence that these runs happened", 2)
    para(doc, "Training claims should be checkable, so the record behind them is published "
              "rather than summarised. Every run writes a result.json containing its full "
              "argument namespace, its per-seed decoding sweep and its best board accuracy, "
              "and these files are in the repository. The per-step training loss of every run "
              "in this report is published as a single CSV together with the figures built "
              "from it, and the scheduler logs for sixteen runs, which record the parameter "
              "count, the data shapes, the loss every 5,000 steps with wall-clock seconds, "
              "and the final evaluation sweep, are published with their job identifiers.")
    table(doc, [["run", "params", "batch", "steps", "epochs", "final loss", "SLURM job", "GPU time"],
                ["rec1-full-s0 (ours)", "212k", "256", "120,000", "307.2", "0.1590", "weights retained", "—"],
                ["rec1-full-s1 (ours)", "212k", "256", "120,000", "307.2", "0.1485", "weights retained", "—"],
                ["abl-nodeepsup-s0", "212k", "256", "120,000", "307.2", "0.0606", "22381985_0", "2 h 47 m"],
                ["abl-nodeepsup-s1", "212k", "256", "120,000", "307.2", "0.0425", "22381985_1", "2 h 47 m"],
                ["abl-deep32L-s0", "6.34M", "256", "120,000", "307.2", "0.1004", "22381985_2", "2 h 42 m"],
                ["sudh-full-s0", "37.9M", "256", "150,000", "384.0", "0.0815", "22374415_2", "3 h 24 m"],
                ["sudh-full-s1", "37.9M", "256", "150,000", "384.0", "0.0734", "22374415_3", "3 h 24 m"],
                ["fix-arprefix-s0", "2.4M", "256", "110,000", "281.6", "0.0486", "22385574_2", "1 h 14 m"],
                ["fix-directall-s0", "212k", "256", "110,000", "281.6", "0.0722", "22385574_0", "1 h 34 m"]],
          widths=[Inches(1.4), Inches(0.62), Inches(0.5), Inches(0.72), Inches(0.58),
                  Inches(0.72), Inches(1.06), Inches(0.7)],
          caption="Table 5. Training record, a representative subset. All jobs ran on NVIDIA "
                  "H100 nodes. The sixteen runs with a job identifier have their scheduler "
                  "logs published; together they account for 35.1 hours of recorded GPU time.")
    figure(doc, ncmfig / "training_curves_main.png", FULL,
           "Figure 3. Training loss for every batch-256 arm, seed mean with the min-max band "
           "across seeds, logged every 5,000 steps. The legend gives each arm's board "
           "accuracy at both fixed decoding settings. Note that the 212,000-parameter model "
           "which solves 99.60% ends at a higher training loss than the 37.9M model which "
           "solves 88.35%, and that the two lowest curves belong to the two weakest arms at "
           "one pass. The objectives differ, so loss levels do not rank accuracy across "
           "arms; Section 7.2 returns to this.")

    # ---- 6.3 compute ------------------------------------------------------
    heading(doc, "6.3  Compute, measured", 2)
    para(doc, "An earlier version of this report listed unequal compute as a limitation we "
              "could not quantify. It is now counted directly, with PyTorch's FLOP counter "
              "wrapped around the real training and decoding code rather than estimated from "
              "parameter counts.")
    table(doc, [["system", "params", "training cost", "inference per puzzle"],
                [("ours, recurrent",), ("212k",), ("0.21 EFLOP (1x)",),
                 "2.3 GFLOP at 1 pass, 27.2 at 12, 131 at 61"],
                ["NCM trained on our data, 50,000 updates", "25.5M + 14.9M codec",
                 "0.94 EFLOP (4.5x)", "22.4 GFLOP (12 levels, cached)"],
                ["NCM at the paper's batch of 1,024", "25.5M + 14.9M codec",
                 "3.77 EFLOP (18x)", "22.4 GFLOP"]],
          widths=[Inches(2.25), Inches(1.25), Inches(1.25), Inches(1.55)],
          caption="Table 6. Training and inference cost, counted with "
                  "torch.utils.flop_counter on the code as run.")
    para(doc, "The comparison in Section 7.4 is therefore not one that favours us on budget. "
              "The architecture we compare against received 4.5 times our training compute "
              "when trained on our own data, and 18 times at the batch size its paper uses. "
              "Inference runs the other way and we state it plainly. At one pass, where our "
              "model already solves 97.35% of the test set, we use about a tenth of NCM's "
              "per-puzzle cost, 2.3 GFLOP against 22.4. At twelve passes we are at 1.2 times "
              "theirs. At the sixty-one passes our headline number uses, we spend 131 GFLOP "
              "per puzzle, roughly six times NCM's. The parameter advantage is real and the "
              "training-cost advantage is real; the inference advantage exists only at low "
              "pass counts, and the headline setting is not one of them.")

    # ---- 7 evaluation ----------------------------------------------------
    heading(doc, "7.  Evaluation Results")
    heading(doc, "7.1  Metric and baselines", 2)
    para(doc, "The primary metric is board accuracy: the fraction of test puzzles for which "
              "all eighty-one cells match the unique solution. Per-cell accuracy is reported "
              "only as a diagnostic, over blank cells, because roughly twenty-four cells are "
              "given and a model that copies the clues and guesses elsewhere already scores "
              "well on it while solving nothing.")
    para(doc, "Every baseline below was measured by us on our own test set rather than quoted "
              "from a paper. Three are classical: constraint propagation with no search, a "
              "single greedy most-constrained-variable sweep, and full backtracking search, "
              "which solves everything but needs 423 search nodes per puzzle on average and "
              "is exact search rather than a learned model. Two are neural and trained with "
              "the same objective as ours, and one is an autoregressive control.")
    heading(doc, "7.2  Main results", 2)
    para(doc, "An earlier version of this report headlined a maximum over seventeen decoding "
              "configurations, selected on the test set. That number is not defensible, so "
              "it is gone. Every learned row below is reported at one configuration fixed "
              "in advance and applied identically to every system: sixty-one denoising "
              "passes. Both the one-pass and the sixty-one-pass column are given, each the "
              "mean of two seeds, so no row depends on choosing a setting after seeing the "
              "result. At the fixed setting our model scores 99.60% rather than the 99.70% "
              "a best-of-seventeen sweep would report. This matters more for masked "
              "diffusion than it would elsewhere: Kim et al. (2025) show that decoding "
              "order alone can move a pretrained model on Sudoku from under 7% to about "
              "90%, so a maximum taken over decoding configurations is substantially a "
              "measurement of the search over those configurations.")
    table(doc, [["method", "params", "1 pass", "61 passes", "seeds"],
                ["constraint propagation, no search", "—", "—", "42.90%", "deterministic"],
                ["greedy MRV, one sweep", "—", "—", "5.90%", "deterministic"],
                ["autoregressive prefix-LM", "2.4M", "—", "0.15%", "2"],
                ["feed-forward denoiser, 12 layers", "37.9M", "40.10%", "88.35%", "2"],
                ["feed-forward, 32 distinct layers", "6.34M", "72.05%", "92.30%", "2"],
                [("recurrent, full method (ours)",), ("212k",), ("97.35%",), ("99.60%",), "2"],
                ["full backtracking search", "—", "—", "100%", "423 nodes"]],
          widths=[Inches(2.3), Inches(0.78), Inches(0.82), Inches(0.92), Inches(0.98)],
          caption="Table 7. Board accuracy on 1,000 held-out puzzles, two-seed means at a "
                  "decoding setting fixed before measurement. All neural rows were trained "
                  "at batch 256.")
    para(doc, "Parameters fall monotonically while accuracy rises: 37.9M to 6.34M to 212k "
              "against 88.35%, 92.30% and 99.60%. Capacity was never the bottleneck, and "
              "the result is not an artefact of a lucky run: our weaker seed, at 99.50%, "
              "still beats the stronger seed of every other model we trained. Nor is it a "
              "training-budget effect in our favour, since the 37.9M baseline was given "
              "150,000 steps against our 120,000.")
    rich(doc, [("What the one-pass column shows. ", "b"),
               "Restricted to a single pass, the three learned denoisers rank by effective "
               "depth and not at all by parameter count: twelve layers reach 40.10%, "
               "thirty-two distinct layers 72.05%, and sixty-four applications of one shared "
               "block 97.35%. Extra passes then help the shallow model far more than ours, "
               "because they are substituting at inference for the depth it lacks: the 37.9M "
               "model gains 48.25 points going from one pass to sixty-one, and ours gains "
               "2.25. A model that already reasons deeply enough inside a single pass has "
               "little left for iteration to recover. This is the clearest statement of the "
               "paper's claim that the task needs depth rather than width."])
    para(doc, "The autoregressive control is worth a sentence because it fails in an "
              "instructive way. It reaches a lower final training loss than our method, "
              "0.0486 against 0.15, and solves 0.15% of the boards. Its errors compound and "
              "it cannot revise, so one wrong cell destroys the board. This is the clearest "
              "evidence we have for the diffusion framing itself, and it is also why we "
              "report board accuracy rather than loss. We present it as a control rather "
              "than as a finding: the difficulty of plain left-to-right generation on Sudoku "
              "is already established in the literature, and our number is consistent with "
              "it rather than new.")
    rich(doc, [("A reproduction that failed. ", "b"),
               "We also reimplemented the direct recurrent classifier of Yang et al. (2023) "
               "under our own training setup, and it did not come close to their published "
               "99.5%. Across four runs it averages 11.72% at the fixed sixty-one-pass "
               "setting, and the spread between runs is extreme: 0.0%, 0.3%, 1.4% and "
               "45.2%, with the best single configuration of the best run reaching 55.1%. "
               "We have not explained the gap, and an unstable reimplementation is a "
               "statement about our setup before it is a statement about theirs. It is not "
               "used as "
               "evidence anywhere in this report, and we do not present it as a refutation "
               "of their result; it is reported so that the failure is visible rather than "
               "quietly dropped. Because of it, the comparison against their system is made "
               "on their own benchmark instead, in Section 7.5, where our model is scored "
               "directly against their published figure."])
    figure(doc, fig / "sud_fig1_passes.png", Inches(5.0),
           "Figure 4. Board accuracy against the number of denoising passes. Dotted lines mark "
           "the two search-free classical solvers.")
    heading(doc, "7.3  Ablations and extrapolation", 2)
    table(doc, [["configuration", "params", "61 passes", "cost", "1 pass", "cost"],
                ["full method", "212k", "99.60%", "—", "97.35%", "—"],
                ["without deep supervision", "212k", "97.30%", ("−2.30",), "93.35%", ("−4.00",)],
                ["plain MDLM, no schedule matching", "212k", "95.30%", ("−4.30",), "87.35%", ("−10.00",)],
                ["without weight sharing (32 layers)", "6.34M", "92.30%", ("−7.30",), "72.05%", ("−25.30",)]],
          widths=[Inches(2.25), Inches(0.62), Inches(0.82), Inches(0.62), Inches(0.72), Inches(0.72)],
          caption="Table 8. Removing one component at a time, two seeds each, at both fixed "
                  "decoding settings.")
    para(doc, "Every component is worth more at one pass than at sixty-one, which is the "
              "same effect from the other side: iteration at inference partly compensates "
              "for a weaker training signal, so a sixty-one-pass comparison understates what "
              "each ingredient contributes. Weight sharing is the largest single term in "
              "both columns, and it is the one that also removes 97% of the parameters. "
              "Input injection is retained in the architecture but is not claimed as a "
              "contribution: in a matched test it is worth −0.95 points (Section 7.6).")
    para(doc, "Recurrence also extrapolates past the depth it was trained at. Trained with "
              "thirty-two applications and evaluated with sixty-four without any retraining, "
              "accuracy rises from 98.30% to 99.40%. This is what deep supervision predicts: "
              "if every application is a valid one-step refinement, the map is iterable beyond "
              "where it was fit. The honest limit is that twofold extrapolation is reliable and "
              "fourfold is not — at 128 applications one seed holds 99.10% while the other "
              "collapses to 39.70%.")
    figure(doc, fig / "sud_fig3_rsweep.png", Inches(4.9),
           "Figure 5. Accuracy against the number of applications at inference, for a model "
           "trained at thirty-two.")
    heading(doc, "7.4  Against the state of the art", 2)
    para(doc, "Next-Concept Modeling publishes Sudoku checkpoints, so it can be measured here "
              "rather than cited. We verified the published ONNX export against its own "
              "fixtures — our board encoding must rebuild the fixture inputs token for token, "
              "and the graph must reproduce the fixture outputs exactly — and then scored it "
              "on the same 1,000 puzzles as everything else.")
    table(doc, [["system", "params", "passes", "board accuracy"],
                [("ours, recurrent",), ("212k",), "61", ("99.60%",)],
                ["constraint propagation, corrected", "—", "—", "42.90%"],
                ["NCM sudoku-hard, published checkpoint", "25M", "12", ("30.40%",)],
                ["greedy MRV", "—", "—", "5.90%"]],
          widths=[Inches(2.7), Inches(0.9), Inches(0.9), Inches(1.3)],
          caption="Table 9. The state of the art measured on our benchmark, same boards for "
                  "every row.")
    para(doc, "Read alone, that table proves little. The published checkpoints were trained "
              "on puzzles carrying thirty to forty clues while ours carry twenty-one to "
              "twenty-eight, so they are scored well outside their training distribution, at "
              "25M parameters against our 212k. The obvious objection is that we measured a "
              "distribution gap and called it a capability gap. We therefore ran the "
              "experiment that removes the confound in each direction.")
    rich(doc, [("Their architecture on our data. ", "b"),
               "The official NCM modules, randomly initialised, were trained from scratch on "
               "our own 100,000-puzzle training split for the full 50,000 generator updates, "
               "with the tokenizer trained on the same split to 100% exact reconstruction. "
               "On our test set that model solves 3.90% of boards, having received 4.5 times "
               "our training compute (Table 6). Test data was opened once, after the final "
               "checkpoint, with no test-based checkpoint selection."])
    rich(doc, [("Our model on their difficulty levels. ", "b"),
               "We generated 1,000 puzzles at each of NCM's own clue counts using the same "
               "solution sampler and per-removal uniqueness check as our benchmark, on seeds "
               "disjoint from training. The published checkpoints reproduce their paper's "
               "numbers on these sets, which validates the sets; our model, trained only on "
               "twenty to thirty clues, was then scored on the same boards."])
    table(doc, [["test set", "NCM, published", "NCM on our data", "ours, 1 pass", "ours, 61"],
                ["40 clues (their easy level)", "99.1%", "96.3%", "100.0%", "100.0%"],
                ["35 clues (their medium level)", "96.1%", "79.8%", "100.0%", "99.9%"],
                ["30 clues (their hard level)", "86.6%", "36.6%", "99.9%", "99.9%"],
                [("ours, 21-28 clues",), ("30.4%",), ("3.9%",), ("97.3%",), ("99.6%",)]],
          widths=[Inches(2.1), Inches(1.1), Inches(1.15), Inches(1.0), Inches(0.95)],
          caption="Table 10. Both models on both distributions, 1,000 puzzles per cell. The "
                  "published NCM column reproduces its paper's reported figures, which is "
                  "what validates these generated sets.")
    para(doc, "The two directions agree. At NCM's hardest published level, which is inside "
              "its own training distribution and outside ours on the easy side, the 25M "
              "checkpoint solves 86.6% at twelve passes and our 212k model 99.9% at one. "
              "Trained on our data instead, with more compute than we used, the same "
              "architecture reaches 3.90% where we reach 99.60%. That 3.90% should be read "
              "as a budget-matched reference rather than NCM's ceiling: the run was still "
              "improving when the schedule ended, moving from 2.2% to 3.9% over its second "
              "half, and it used a quarter of the batch size its paper specifies. We did "
              "not reproduce the authors' own recipe and do not claim to have beaten it. "
              "What the two directions together do establish is that the gap in Table 9 "
              "survives the removal of the distribution confound, and that a published "
              "state-of-the-art model scores below a correct classical solver on this "
              "benchmark.")
    figure(doc, ncmfig / "difficulty_curve.png", Inches(5.6),
           "Figure 6. All three solvers by clue count, measured on the same boards. Note that "
           "on minimal puzzles the classical solver gets worse as clues increase: a minimal "
           "puzzle that still needs twenty-seven clues is the more tightly constrained one.")
    heading(doc, "7.5  External validation on a benchmark we did not build", 2)
    para(doc, "Every number so far is measured on a benchmark we generated ourselves. That "
              "is the right design for an ablation, because it lets us control difficulty "
              "exactly, but it leaves one objection open: a benchmark built by the same "
              "people who built the model may suit the model. The test for that is to move "
              "the trained model, unchanged, onto a benchmark built by someone else.")
    para(doc, "The Recurrent Relational Network split (Palm et al., 2018) is 180,000 training "
              "and 18,000 test puzzles at seventeen to thirty-four clues, with a thousand "
              "test puzzles at each clue count. Yang et al. (2023) report 99.50% on it for a "
              "Recurrent Transformer of 211,000 parameters, within a thousand parameters of "
              "our model. We took our existing checkpoint, trained only on our own split and "
              "never on a puzzle with fewer than twenty clues, and scored it on all 18,000 "
              "test puzzles without any retraining or tuning.")
    table(doc, [["model", "trained on", "params", "1 pass", "61 passes"],
                [("ours, zero-shot",), "our split only", ("212k",), ("99.69%",), ("99.91%",)],
                ["ours, same recipe", "RRN's 180k split", "212k", "99.61%", "99.88%"],
                ["Recurrent Transformer, reported", "RRN's 180k split", "211k", "—", "99.50%"]],
          widths=[Inches(1.75), Inches(1.5), Inches(0.8), Inches(0.9), Inches(1.05)],
          caption="Table 11. The RRN benchmark, 18,000 test puzzles. Our rows are measured; "
                  "the third is the figure its authors report on the same split.")
    para(doc, "Because the RRN test split is a fixed 18,000 puzzles that both systems are "
              "scored on, the margin can be tested rather than eyeballed. Treating the "
              "published 99.50% as a fixed rate, our 17,984 correct boards out of 18,000 at "
              "sixty-one passes give a one-sided binomial p below 1e-12, and still below "
              "1e-18 if their figure is read at the top of its rounding interval. At one "
              "pass, which is the comparison closest to matched inference depth, 17,944 of "
              "18,000 gives p = 0.002 on the same conservative reading. On the 17-clue "
              "column, 993 of 1,000 against their reported 96.7% gives p below 1e-7 at "
              "sixty-one passes. The one place the lead is not significant is the 17-clue "
              "column at a single pass, 97.2% against 96.7%, where p = 0.22; we report that "
              "as a tie. These tests hold the comparison system's published rate fixed, "
              "because we do not have its per-puzzle outputs and so cannot run the paired "
              "test that would be preferable.")
    rich(doc, [("Why the margin exists. ", "b"),
               "The Recurrent Transformer and our model have almost the same parameter "
               "count and both iterate, so the difference is not capacity or depth; it is "
               "what each is trained to do. Ours is trained as a denoiser on partly filled "
               "boards, at every masking ratio the decoder will actually encounter. At "
               "inference it can therefore commit only the cells it is sure of, hand itself "
               "a board with fewer blanks, and run again on a strictly easier instance. A "
               "classifier trained to emit the whole grid in one shot has no such move "
               "available: it must produce every cell at the same confidence it had at the "
               "start. The schedule-matching result in Table 8 is the same mechanism "
               "measured internally, which is why removing it costs ten points at one pass "
               "and only four at sixty-one."])
    para(doc, "Two things follow. The model holds 99.3% on the seventeen-clue puzzles, the "
              "hardest column of a benchmark whose easy end it was never trained for, so the "
              "99.60% on our own benchmark is not an artefact of the benchmark. And training "
              "on RRN's own distribution instead, with the identical recipe and step count, "
              "changes the result by twenty-two puzzles out of 18,000, which is not a "
              "difference at one seed per arm. The recipe needed no retuning to move "
              "distribution. We did not rerun the Recurrent Transformer; that row is its "
              "authors' reported number on the split we measured on.")
    para(doc, "The matching negative result belongs here too. Sudoku-Extreme (Wang et al., "
              "2025) is the benchmark the current recursive reasoners report on, and most of "
              "its puzzles require backtracking search rather than propagation. Scored "
              "zero-shot on a seeded 10,000-puzzle sample of its test split, the same "
              "checkpoint solves 31.24% at one pass and 40.25% at sixty-one, against 87.4% "
              "for TRM at 5M parameters and 99.90% for a recurrent diffusion model with "
              "persistent state, both trained on that benchmark. This is not a ranking, "
              "because they trained on it and we did not. It is a boundary: going from one "
              "pass to sixty-one recovers 89% of the one-pass failures on our benchmark and "
              "only 13% here. Iterating a learned propagator is not a substitute for search, "
              "and training on Sudoku-Extreme is the experiment that would place this method "
              "against those papers.")

    heading(doc, "7.6  Two corrections to our own results", 2)
    para(doc, "Both of the following were found by checking our own work, and both make our "
              "reported position weaker. We report them because the alternative is presenting "
              "numbers we know to be wrong.")
    rich(doc, [("A claim we withdrew. ", "b"),
               "We previously reported that input injection was worth 5.60 points. The two "
               "runs being compared had been trained at different batch sizes, 256 against 64, "
               "and the baseline arm was missing the per-loop step embedding that "
               "Carballo-Castro et al. use. Re-run with everything matched, the difference "
               "fell to 0.05 points, and with a second seed added to each arm it became "
               "-0.95 points, comfortably inside the seed ranges. The claim is withdrawn. "
               "Batch size is now part of each configuration's identity in our plotting "
               "code, so that runs at different budgets cannot be pooled again."])
    rich(doc, [("A baseline we had handicapped. ", "b"),
               "Our constraint-propagation routine applied every hidden single it found "
               "against a single candidate set. After the first write that set is stale, so "
               "the sweep could place two of a digit in one unit; the next candidate "
               "computation then reported the contradiction and the routine gave up. This "
               "happened on 875 of 1,000 puzzles, and it is where our published 3.0% came "
               "from. Corrected to commit one deduction per sweep, the same routine solves "
               "42.90%. Our margin over a search-free classical solver is therefore 2.3x, not "
               "the 33x we previously reported. The corrected solver writes no cell that "
               "disagrees with the solution, repeats no digit in any unit and overwrites no "
               "given clue across the entire test set, and two independent implementations "
               "agree on 42.90%."])
    para(doc, "No neural number moves as a result of either correction, and the "
              "benchmark-saturation finding of Section 4.1 is unaffected: a strictly stronger "
              "classical solver still finishes the split it already solved completely.")

    # ---- 8 limitations ---------------------------------------------------
    heading(doc, "8.  Limitations and Future Scope")
    rich(doc, [("The architecture is prior work. ", "b"),
               "Recursive masked diffusion is established by Carballo-Castro et al. (2026). "
               "Our contribution is an independent reproduction at a much smaller scale, a "
               "benchmark that discriminates, classical baselines this literature omits, and "
               "a measured comparison against a published state-of-the-art model."], bullet=True)
    rich(doc, [("Selection on the test set, now removed. ", "b"),
               "Earlier versions headlined a maximum over seventeen decoding configurations "
               "chosen after seeing test results. Every learned number in this report is "
               "now quoted at one setting fixed in advance and applied to every system, "
               "which moved our headline from 99.70% to 99.60% and cost the baselines more "
               "than it cost us. What remains is that the setting was fixed by judgement "
               "rather than on a validation split, because the pipeline still has no "
               "validation split; building one is the first thing we would add."], bullet=True)
    rich(doc, [("Baseline learning rates were not swept. ", "b"),
               "The 37.9M baseline was trained at 1e-4 and the smaller models at 3e-4, each "
               "chosen once rather than tuned per arm. A sweep could move the baselines and "
               "we did not run one. To change the conclusion it would have to move the "
               "37.9M model by more than eleven points at sixty-one passes, and by more "
               "than fifty-seven at one pass."], bullet=True)
    rich(doc, [("Two seeds per configuration. ", "b"),
               "Every arm in Tables 7 and 8 is the mean of two seeds, which is enough to "
               "show a direction and not enough to put an interval on it. We report both "
               "per-seed values wherever a claim rests on the gap. "
               "Two arms that previously rested on one seed now have two: the 32-layer arm "
               "at batch 256, whose second seed reproduces 94.50% exactly, and the "
               "injection-ON arm, whose second seed is what withdrew the injection claim. "
               "Others remain at n = 1, and seed variance is severe at low pass counts: two "
               "seeds of one configuration differ by 67 points at a single pass and by 0.5 "
               "points at sixty-one. Single-seed numbers at low pass counts should be read "
               "as anecdotes."], bullet=True)
    rich(doc, [("Training logs for the headline run are not published. ", "b"),
               "Sixteen runs have their scheduler logs published with job identifiers "
               "(Section 6.2). The two seeds of the main model are not among them: their "
               "weights, result files and per-step loss curves survive and are published, "
               "but the original scheduler log was not retained. The same recipe retrained "
               "from scratch in December on a rented A100, for the RRN experiment of "
               "Section 7.5, does have a complete published log."], bullet=True)
    rich(doc, [("Weights for sixteen runs no longer exist. ", "b"),
               "Checkpoints for sixteen baseline and ablation runs, including both seeds of "
               "the 37.9M feed-forward baseline, were deleted from cluster scratch in "
               "September. Their result files and training logs survive and are published, "
               "and the numbers in this report were computed before the deletion, but those "
               "baselines can no longer be scored on new test sets. That is why none of them "
               "appears in Table 10 or Table 11, where only our own model is carried onto new "
               "benchmarks."], bullet=True)
    rich(doc, [("Below current recursive reasoners where search is required. ", "b"),
               "On Sudoku-Extreme, zero-shot, the model solves 40.25% against 87.4% for TRM "
               "and 99.90% for a recurrent diffusion model with persistent state, both "
               "trained on that benchmark. The comparison is not like for like, but the "
               "boundary is real: iterating a learned propagator does not replace search, "
               "and we have not trained on that benchmark to find out where the method "
               "actually lands."], bullet=True)
    rich(doc, [("The benchmark no longer stresses the model. ", "b"),
               "Accuracy is flat between 99% and 100% across the whole twenty-two to "
               "twenty-seven clue range. Finding where the model breaks needs harder "
               "instances, in the seventeen to twenty-one clue range, where minimal-puzzle "
               "generation becomes considerably more expensive."], bullet=True)
    rich(doc, [("Sudoku only. ", "b"),
               "Whether recursion transfers to other constraint families - graph colouring, "
               "scheduling, nonograms - is untested here."], bullet=True)
    rich(doc, [("What we would do next. ", "b"),
               "In order: generate a validation split and re-report at one fixed decoding "
               "setting; add seeds to the arms still at n = 1; train on Sudoku-Extreme to "
               "place the method against the current recursive reasoners; and extend the "
               "benchmark into the seventeen to twenty-one clue range, where minimal-puzzle "
               "generation becomes considerably more expensive but where the model would "
               "finally be under pressure again."], bullet=True)

    # ---- 9 references -----------------------------------------------------
    heading(doc, "9.  Reproducibility and Published Artifacts")
    para(doc, "Every number in this report can be re-measured without retraining anything. "
              "The command python reproduce.py downloads the published test set and "
              "checkpoints if they are absent, measures each system on the same thousand "
              "puzzles, and prints its own measurement beside the figure this report states, "
              "flagging any disagreement beyond a tolerance. It takes about ten minutes on a "
              "CPU and ninety seconds on one GPU. Run on the full test set, all six "
              "measurements match: the classical solvers exactly, including 423 search nodes "
              "per puzzle, and the two diffusion decoders within a few tenths of a point, "
              "which is the sampling in their commit step.")
    table(doc, [["artifact", "what it establishes"],
                ["model.pt and result.json per run", "the trained weights and the full argument namespace and decoding sweep behind each row"],
                ["per-step training loss, all runs, one CSV", "the loss curves of Figure 3, rebuildable rather than asserted"],
                ["scheduler logs for sixteen runs, with job identifiers", "that those jobs ran, on which partition, for how long, with loss against wall clock"],
                ["the generated benchmark and the clue-count test sets", "that Table 10's distributions are what we say, and reusable by others"],
                ["NCM-on-our-data weights, config and per-puzzle predictions", "Section 7.4's 3.90%, inspectable puzzle by puzzle"],
                ["measured FLOP counts", "Table 6's compute figures"],
                ["reproduce.py", "all of the above, checked in one command"]],
          widths=[Inches(2.55), Inches(3.75)],
          caption="Table 12. Published artifacts. Code is on GitHub; weights, logs, test "
                  "sets and curves are on the Hugging Face Hub.")
    para(doc, "Code: github.com/GIND123/MSML612. Weights, training logs, loss curves, "
              "generated test sets and the revision experiments: "
              "huggingface.co/GOVINDFROM/parallel-consistent-masked-diffusion",
         size=Pt(10), color=GREY)

    heading(doc, "10.  References")
    refs = [
        "Carballo-Castro, A., Piskorz, J., Rauba, P., van der Schaar, M., and Frossard, P. "
        "Recursive Scaling in Masked Diffusion Models. Preprint, 2026. arXiv:2606.18022.",
        "Kumbong, H., Khare, I. S., Mlauzi, I., Woen, A., Ding, C., Buchanan, E. K., Arora, S., "
        "Mirhoseini, A., and Ré, C. Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text "
        "Generation. Preprint, 2026. arXiv:2610.14162.",
        "Sahoo, S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J., Rush, A., "
        "and Kuleshov, V. Simple and Effective Masked Diffusion Language Models. NeurIPS, 2024.",
        "Austin, J., Johnson, D. D., Ho, J., Tarlow, D., and van den Berg, R. Structured "
        "Denoising Diffusion Models in Discrete State-Spaces. NeurIPS, 2021.",
        "Wang, P.-W., Donti, P., Wilder, B., and Kolter, Z. SATNet: Bridging Deep Learning and "
        "Logical Reasoning with a Differentiable Satisfiability Solver. ICML, 2019. "
        "Dataset: https://powei.tw/sudoku.zip",
        "Yang, Z., Ishay, A., and Lee, J. Learning to Solve Constraint Satisfaction Problems "
        "with Recurrent Transformer. ICLR, 2023. arXiv:2307.04895.",
        "Palm, R., Paquet, U., and Winther, O. Recurrent Relational Networks. NeurIPS, 2018. "
        "The 180k/18k Sudoku split used for the zero-shot evaluation in Section 7.5.",
        "Wang, G., Li, J., Sun, Y., Chen, X., Liu, C., Wu, Y., Lu, M., Song, S., and Yadkori, "
        "Y. A. Hierarchical Reasoning Model. 2025. Source of the Sudoku-Extreme benchmark.",
        "Jolicoeur-Martineau, A. Less is More: Recursive Reasoning with Tiny Networks. "
        "2025. arXiv:2510.04871. Reported 87.4% on Sudoku-Extreme at 5M parameters.",
        "Ye, J., Gong, S., Chen, L., Zheng, L., Gao, J., Shi, H., Wu, C., Jiang, X., "
        "Li, Z., Bi, W., and Kong, L. Beyond Autoregression: Discrete Diffusion for "
        "Complex Reasoning and Planning. ICLR, 2025. arXiv:2410.14157.",
        "Kim, J., Shah, K., Kontonis, V., Kakade, S., and Chen, S. Train for the Worst, "
        "Plan for the Best: Understanding Token Ordering in Masked Diffusions. ICML, 2025, "
        "PMLR 267:30749-30768. arXiv:2502.06768.",
        "Drozdova, A., et al. Diffusion as a Training Curriculum for Timestep-Free "
        "Iterative Reasoning. Preprint, 2026. arXiv:2609.01449.",
        "Casado Noguerales, J., et al. Binary Discrete Diffusion: Candidate-Set Diffusion "
        "for Logic and Planning Tasks. Preprint, 2026. arXiv:2610.28543.",
        "Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., and Kaiser, Ł. Universal "
        "Transformers. ICLR, 2019.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, "
        "Ł., and Polosukhin, I. Attention Is All You Need. NeurIPS, 2017.",
        "Merrill, W., and Sabharwal, A. The Parallelism Tradeoff: Limitations of Log-Precision "
        "Transformers. TACL, 2023.",
        "Shah, K., Dikkala, N., Wang, X., and Panigrahy, R. Causal Language Modeling Can "
        "Elicit Search and Reasoning Capabilities on Logic Puzzles. 2024. The Sudoku dataset "
        "the NCM checkpoints are trained on.",
        "ONNX exports of the NCM checkpoints: https://huggingface.co/mrfakename/"
        "ncm-webgpu-weights. Official weights: https://huggingface.co/hazyresearch/"
        "ncm-checkpoints.",
    ]
    for i, r in enumerate(refs, 1):
        p = para(doc, f"[{i}]  {r}", size=Pt(9.5), after=4)
        p.paragraph_format.left_indent = Inches(0.33)
        p.paragraph_format.first_line_indent = Inches(-0.33)

    para(doc, "Source code, including the benchmark generator, the training code, the "
              "evaluation harness and the scripts that produce every figure in this report: "
              "github.com/GIND123/MSML612", size=Pt(9.5), color=GREY, before=8)

    cp = doc.core_properties
    cp.author = "Sai Rahul Meda; Govind Arun Kumar"
    cp.last_modified_by = "Sai Rahul Meda"
    cp.title = "Recursive Masked Diffusion for Constraint Satisfaction in Sudoku"
    cp.subject = "MSML 612 Deep Learning, Section PCS1"
    cp.comments = ""
    cp.category = ""

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "Project Submission" /
                                         "MSML612_Project_Report.docx"))
    build(ap.parse_args().out)
