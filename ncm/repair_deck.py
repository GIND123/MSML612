"""Repair a deck that has been through an online editor.

Editing a deck in a browser and downloading it again silently drops things the
desktop format supports. On ours it removed the embedded demo video, leaving
only its poster frame as a still picture, and emptied every speaker note.

This puts both back without touching any other edit the file has picked up, so
changes made online are kept. It also rewords the two captions on the demo
slide so they read correctly whether the deck is shown in PowerPoint or handed
over as a PDF, where no video can play.

    python ncm/repair_deck.py "E:/MS Sem 3/DL/Project Submission/PPT.pptx"

Run it again after any further online round-trip; it is safe to repeat.
"""
import argparse
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
MOVIE = HERE / "figures" / "demo.mp4"
POSTER = HERE / "figures" / "demo_poster.png"
REPO = "github.com/GIND123/MSML612"

CAPTION = ("Recorded run. Click to play in PowerPoint; in a PDF copy the same clip loops at "
           + REPO)
BLURB = ("Runs on a laptop in about four seconds. The still on the right is the final board; "
         "the recording beneath it plays the whole solve.")


def notes_from(path):
    """The speaker notes of a reference deck, by slide index."""
    src = Presentation(path)
    return {i: (s.notes_slide.notes_text_frame.text if s.has_notes_slide else "")
            for i, s in enumerate(src.slides)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("--notes-from", default="", help="deck to copy speaker notes from")
    ap.add_argument("--slide", type=int, default=10, help="1-based slide holding the demo")
    ap.add_argument("--no-backup", action="store_true")
    a = ap.parse_args()

    deck = Path(a.deck)
    if not a.no_backup:
        backup = deck.with_name(deck.stem + "_before_repair" + deck.suffix)
        shutil.copy2(deck, backup)
        print(f"  backup: {backup.name}")

    prs = Presentation(str(deck))
    slide = prs.slides[a.slide - 1]

    # 1. the poster left behind by the online editor, where the video used to be
    target, geom = None, None
    for sh in slide.shapes:
        if sh.shape_type is not None and "PICTURE" in str(sh.shape_type) \
                and Emu(sh.width).inches < 4 and Emu(sh.left).inches > 5 \
                and Emu(sh.top).inches < 3:
            target, geom = sh, (sh.left, sh.top, sh.width, sh.height)
    has_media = any("MEDIA" in str(sh.shape_type) for sh in slide.shapes)

    if has_media:
        print("  video already present, left alone")
    elif target is None:
        print("  could not find the poster still; video not restored")
    else:
        target._element.getparent().remove(target._element)
        slide.shapes.add_movie(str(MOVIE), *geom, poster_frame_image=str(POSTER),
                               mime_type="video/mp4")
        print(f"  video restored ({MOVIE.stat().st_size / 1e3:.0f} kB)")

    # 2. captions that read correctly in a PDF as well as in PowerPoint
    fixed = 0
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        text = sh.text_frame.text
        if "recorded" in text.lower() and "click to play" in text.lower():
            sh.text_frame.paragraphs[0].runs[0].text = CAPTION
            for extra in sh.text_frame.paragraphs[0].runs[1:]:
                extra.text = ""
            fixed += 1
        elif "Runs on a laptop" in text:
            p = sh.text_frame.paragraphs[-1]
            if p.runs:
                p.runs[0].text = BLURB
                for extra in p.runs[1:]:
                    extra.text = ""
                fixed += 1
    print(f"  captions rewritten: {fixed}")

    # 3. speaker notes, which the online editor empties
    if a.notes_from:
        ref = notes_from(a.notes_from)
        restored = 0
        for i, s in enumerate(prs.slides):
            want = ref.get(i, "")
            if want and not (s.notes_slide.notes_text_frame.text or "").strip():
                s.notes_slide.notes_text_frame.text = want
                restored += 1
        print(f"  speaker notes restored on {restored} slides")

    prs.save(str(deck))
    print(f"  saved {deck.name}")


if __name__ == "__main__":
    main()
