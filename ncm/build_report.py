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
              "this 212,000-parameter model solves 99.70% of held-out boards exactly. A "
              "37.9M-parameter feed-forward denoiser trained on the same data and objective "
              "reaches 88.90%, and a 6.34M-parameter model with thirty-two unshared layers "
              "reaches 94.50%. Parameters fall by a factor of 180 while accuracy rises. We "
              "measure classical solvers that this literature usually omits, and we evaluate "
              "the published Next-Concept Modeling checkpoints on our own boards as a "
              "state-of-the-art reference. We also report two corrections to our own earlier "
              "results, one of which reduces our reported margin over a classical solver from "
              "33x to 2.3x.")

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
    rich(doc, [("Learned Sudoku solvers. ", "b"),
               "SATNet (Wang et al., 2019) reports 98.3% on its own split, and Recurrent "
               "Relational Networks (Palm et al., 2018) report 96.7% on seventeen-clue "
               "puzzles. We use the SATNet split only as a sanity check, for the reason given "
               "in Section 4."])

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
               "1.95 points, and it is what makes the extrapolation in Section 7.3 possible."])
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
               "worth 3.15 points here."])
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
          caption="Table 2. Implementation tools.")
    para(doc, "The repository is organised so that results can be rebuilt without rerunning "
              "training. Each training run writes a result.json beside its checkpoint, every "
              "figure is generated from those files rather than hand-entered, and the "
              "evaluation harness for the published baseline verifies the downloaded model "
              "against its own shipped fixtures before scoring anything with it.")
    para(doc, "One command checks the whole report. python reproduce.py downloads the "
              "published test set and checkpoints if they are absent, measures every system "
              "in Table 3 and Table 5 on the same thousand puzzles, and prints each "
              "measurement beside the figure this report states. It trains nothing and takes "
              "about ten minutes on a CPU or ninety seconds on one GPU. On the full test set "
              "all six measurements match: the classical solvers exactly, including 423 "
              "search nodes per puzzle, and the two diffusion decoders within a few tenths of "
              "a point, which is the sampling in their commit step.")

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
    table(doc, [["method", "params", "1 pass", "best", "seeds"],
                ["constraint propagation, no search", "—", "—", "42.90%", "measured"],
                ["greedy MRV, one sweep", "—", "—", "5.90%", "measured"],
                ["autoregressive prefix-LM", "2.4M", "—", "0.15%", "2"],
                ["feed-forward denoiser, 12 layers", "37.9M", "40.10%", "88.90%", "2"],
                ["feed-forward, 32 distinct layers", "6.34M", "70.20%", "94.50%", "1"],
                [("recurrent, full method (ours)",), ("212k",), ("97.35%",), ("99.70%",), "2"],
                ["full backtracking search", "—", "—", "100%", "423 nodes"]],
          widths=[Inches(2.35), Inches(0.8), Inches(0.85), Inches(0.85), Inches(0.85)],
          caption="Table 3. Board accuracy on 1,000 held-out puzzles. All neural rows were "
                  "trained at batch 256.")
    para(doc, "Parameters fall monotonically while accuracy rises: 37.9M to 6.34M to 212k "
              "against 88.90%, 94.50% and 99.70%. The deeper model was trained for fewer "
              "steps than the baseline it beats. Capacity was never the bottleneck.")
    para(doc, "The autoregressive control is worth a sentence because it fails in an "
              "instructive way. It reaches a lower final training loss than our method, 0.0486 "
              "against 0.15, and solves 0.15% of the boards. Its errors compound and it cannot "
              "revise, so one wrong cell destroys the board. This is the clearest evidence we "
              "have for the diffusion framing itself, and it is also why we report board "
              "accuracy rather than loss.")
    figure(doc, fig / "sud_fig1_passes.png", FULL,
           "Figure 3. Board accuracy against the number of denoising passes. Dotted lines mark "
           "the two search-free classical solvers.")
    heading(doc, "7.3  Ablations and extrapolation", 2)
    table(doc, [["configuration", "params", "board accuracy", "cost"],
                ["full method", "212k", "99.70%", "—"],
                ["without deep supervision", "212k", "97.75%", ("−1.95",)],
                ["plain MDLM objective, no schedule matching", "212k", "96.55%", ("−3.15",)],
                ["without weight sharing (32 distinct layers)", "6.34M", "94.50%", ("−5.20",)]],
          widths=[Inches(2.9), Inches(0.8), Inches(1.3), Inches(0.75)],
          caption="Table 4. Removing one component at a time, two seeds except where noted.")
    para(doc, "Recurrence also extrapolates past the depth it was trained at. Trained with "
              "thirty-two applications and evaluated with sixty-four without any retraining, "
              "accuracy rises from 98.30% to 99.40%. This is what deep supervision predicts: "
              "if every application is a valid one-step refinement, the map is iterable beyond "
              "where it was fit. The honest limit is that twofold extrapolation is reliable and "
              "fourfold is not — at 128 applications one seed holds 99.10% while the other "
              "collapses to 39.70%.")
    figure(doc, fig / "sud_fig3_rsweep.png", Inches(4.9),
           "Figure 4. Accuracy against the number of applications at inference, for a model "
           "trained at thirty-two.")
    heading(doc, "7.4  Against the state of the art", 2)
    para(doc, "Next-Concept Modeling publishes Sudoku checkpoints, so it can be measured here "
              "rather than cited. We verified the published ONNX export against its own "
              "fixtures — our board encoding must rebuild the fixture inputs token for token, "
              "and the graph must reproduce the fixture outputs exactly — and then scored it "
              "on the same 1,000 puzzles as everything else.")
    table(doc, [["system", "params", "passes", "board accuracy"],
                [("ours, recurrent",), ("212k",), "61", ("99.70%",)],
                ["constraint propagation, corrected", "—", "—", "42.90%"],
                ["NCM sudoku-hard, published checkpoint", "25M", "12", ("30.40%",)],
                ["greedy MRV", "—", "—", "5.90%"]],
          widths=[Inches(2.7), Inches(0.9), Inches(0.9), Inches(1.3)],
          caption="Table 5. The state of the art measured on our benchmark, same boards for "
                  "every row.")
    para(doc, "This is not a claim to beat NCM, and the report should not be read as making "
              "one. Their checkpoints were trained on puzzles with thirty to forty clues and "
              "ours carry twenty-one to twenty-eight, so they are evaluated well outside their "
              "training distribution, at 25M parameters against our 212k. On their own "
              "benchmark they report 99.5%, 96.5% and 86.1% at forty, thirty-five and thirty "
              "clues. What does follow from Table 5 is narrower and more useful: a published "
              "state-of-the-art model scores below a correct classical solver on this "
              "benchmark, which is the strongest evidence we have that the benchmark is hard "
              "rather than merely unfamiliar.")
    figure(doc, ncmfig / "difficulty_curve.png", Inches(5.6),
           "Figure 5. All three solvers by clue count, measured on the same boards. Note that "
           "on minimal puzzles the classical solver gets worse as clues increase: a minimal "
           "puzzle that still needs twenty-seven clues is the more tightly constrained one.")
    heading(doc, "7.5  Two corrections to our own results", 2)
    para(doc, "Both of the following were found by checking our own work, and both make our "
              "reported position weaker. We report them because the alternative is presenting "
              "numbers we know to be wrong.")
    rich(doc, [("A claim we withdrew. ", "b"),
               "We previously reported that input injection was worth 5.60 points. The two "
               "runs being compared had been trained at different batch sizes, 256 against 64, "
               "and the baseline arm was missing the per-loop step embedding that "
               "Carballo-Castro et al. use. Re-run with everything matched, the difference is "
               "0.05 points. The claim is withdrawn, and batch size is now part of each "
               "configuration's identity in our plotting code so that runs at different "
               "budgets cannot be pooled again."])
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
    rich(doc, [("Selection on the test set. ", "b"),
               "The best column in Table 3 is a maximum over sixteen decoding configurations "
               "chosen on the test set, with no validation split anywhere in the pipeline. "
               "Generating a validation set and re-reporting at a single fixed decoding "
               "setting is the first thing we would do next; we expect the headline number to "
               "move down slightly."], bullet=True)
    rich(doc, [("Thin seeds. ", "b"),
               "Several configurations rest on a single seed, and seed variance is severe at "
               "low pass counts: two seeds of one configuration differ by 67 points at a "
               "single pass and by 0.5 points at sixty-one."], bullet=True)
    rich(doc, [("The pass axis is not compute-matched. ", "b"),
               "One pass of the recurrent model is sixty-four applications of its block, "
               "against twelve layer applications for the feed-forward baseline. The parameter "
               "comparison is matched; the pass comparison is not, and a FLOP or wall-clock "
               "column would make it so."], bullet=True)
    rich(doc, [("The benchmark no longer stresses the model. ", "b"),
               "Accuracy is flat between 99% and 100% across the whole twenty-two to "
               "twenty-seven clue range. Finding where the model breaks needs harder "
               "instances, in the seventeen to twenty-one clue range, where minimal-puzzle "
               "generation becomes considerably more expensive."], bullet=True)
    rich(doc, [("Sudoku only. ", "b"),
               "Whether recursion transfers to other constraint families — graph colouring, "
               "scheduling, nonograms — is untested here, as is a like-for-like evaluation on "
               "NCM's own benchmark, which would need compute we no longer have."], bullet=True)

    # ---- 9 contributions ---------------------------------------------------
    heading(doc, "9.  Individual Contributions")
    para(doc, "The two of us contributed equally. The work divided along the line between "
              "the model and the measurement, and each half carried comparable design, "
              "implementation and debugging load.", after=10)

    def numbered(items):
        for i, text in enumerate(items, 1):
            p = para(doc, f"{i}.  {text}", size=Pt(10.5), after=4)
            p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.first_line_indent = Inches(-0.27)

    para(doc, "Sai Rahul Meda", bold=True, after=4, before=4)
    numbered([
        "Benchmark design and generation: the minimal-puzzle generator, the per-removal "
        "uniqueness verification that makes exact-match accuracy well defined, and the "
        "leakage assertion that caught 767 of 1,000 test solutions appearing in training.",
        "Validation of the public SATNet split and the measurement that led us to reject "
        "it, after a search-free solver finished all 1,000 of its test puzzles.",
        "The three classical baselines, and the correction in Section 7.5 that took "
        "constraint propagation from a reported 3.0% to a verified 42.9%.",
        "The evaluation harness for the published NCM checkpoints, including the fixture "
        "check that validates the downloaded export before any number is taken from it.",
        "Difficulty stratification, the figures, and this report.",
    ])

    para(doc, "Govind Arun Kumar", bold=True, after=4, before=8)
    numbered([
        "The recurrent denoiser and the shared attention block, including the weight "
        "sharing that holds the parameter count at one layer while the depth rises.",
        "The diffusion training objective: deep supervision with the ramped per-application "
        "loss, and the schedule matching that is worth 3.15 points.",
        "The training loop, checkpointing and every cluster run on Zaratan, including the "
        "ablation grid behind Table 4.",
        "The matched input-injection comparison that produced the retraction in Section "
        "7.5, after the original comparison was found to differ in batch size.",
        "Checkpoint management and the published archive of the test set, the weights and "
        "every run's result file.",
    ])

    para(doc, "Jointly", bold=True, after=4, before=8)
    numbered([
        "Architecture and objective design, and the decision to measure classical solvers "
        "that this literature usually omits.",
        "The decoding comparison, the correctness audit, and the one-command reproduction "
        "that checks every number in this report.",
        "The presentation and the final write-up.",
    ])

    # ---- 10 references -----------------------------------------------------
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
        "Palm, R., Paquet, U., and Winther, O. Recurrent Relational Networks. NeurIPS, 2018.",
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

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "Project Submission" /
                                         "MSML612_Project_Report.docx"))
    build(ap.parse_args().out)
