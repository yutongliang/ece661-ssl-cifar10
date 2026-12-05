#!/usr/bin/env python3
"""Build the Team 38 poster on the ECE 661 poster template.

The course template (Google Slides, 10 x 5.625 in) is scaled to 48 x 27 in, the size of
a printed poster, and every font size below is the printed size. All content is
defined once in LAYOUT; build() writes the editable PPTX and preview() renders a PNG
from the same boxes with Arial metrics, flagging any text that overflows its box.

    python docs/poster/make_figures.py          # figures first
    python docs/poster/build_poster.py TEMPLATE.pptx

Needs python-pptx, Pillow, qrcode and matplotlib. Export the final PDF from
PowerPoint or Google Slides (File > Download > PDF).
"""

import os
import sys

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT_PPTX = os.path.join(HERE, "ECE661_Poster_Team38.pptx")
OUT_PREVIEW = os.path.join(HERE, "preview.png")
REPO_URL = "https://github.com/yutongliang/ece661-ssl-cifar10"

W, H = 48.0, 27.0
SCALE = W / 10.0                      # template is 10 x 5.625 in
DUKE = "001A57"                       # Duke Blue: title and section headers
ROYAL = "00539B"                      # Duke Royal Blue: result line
INK, BODY, MUTED = "0B0B0B", "344854", "6B6A65"   # BODY is the template's paragraph color
RULE = "0B0B0B"
THIN = "B8BCC4"
COLORS = {"rotnet": "257DE0", "simclr": "F47230", "simsiam": "00B894", "supervised": "52514E"}

FONT = {False: "/System/Library/Fonts/Supplemental/Arial.ttf",
        True: "/System/Library/Fonts/Supplemental/Arial Bold.ttf"}
LINE = 1.18                           # exact line spacing as a multiple of the font size

# Column grid (inches): 1.0 margin, 0.8 gutters.
LX, LW = 1.0, 13.4
MX, MW = 15.2, 17.6
RX, RW = 33.6, 13.4
TOP = 4.35


# ---------------------------------------------------------------- content
def P(*runs, size=28, color=BODY, bullet=False, align="l", after=0.25):
    """A paragraph: runs are str (regular) or ("text", True) for bold."""
    runs = [(r, False) if isinstance(r, str) else r for r in runs]
    return dict(runs=runs, size=size, color=color, bullet=bullet, align=align, after=after)


def T(x, y, w, h, paras, anchor="t", name=None):
    return dict(kind="text", x=x, y=y, w=w, h=h, paras=paras, anchor=anchor, name=name)


def I(path, x, y, w, h=None):
    return dict(kind="image", path=path, x=x, y=y, w=w, h=h)


def R(x, y, w, h, fill, line=None):
    return dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill, line=line)


def header(x, y, w, text):
    return [T(x, y, w, 0.75, [P((text, True), size=40, color=DUKE, after=0)]),
            R(x, y + 0.8, w, 0.06, DUKE)]


def finding(x, y, w, h, text):
    return T(x, y, w, h, [P((text, True), size=30, color=INK, after=0)])


def caption(x, y, w, h, text):
    return T(x, y, w, h, [P(text, size=20, color=MUTED, after=0)])


def fig_h(name, w):
    from PIL import Image
    with Image.open(os.path.join(FIG, name + ".png")) as im:
        return w * im.height / im.width


def TABLE(x, y, widths, rows, size=22, row_h=0.44, align=None, heavy=(), thin=(), merges=(), markers=None):
    """A ruled table (booktabs style). rows: lists of str or (str, bold). heavy/thin: row indices whose
    TOP edge gets a rule; len(rows) means the bottom edge. merges: (row, col0, col1) spans. markers:
    {row: color} draws a small square left of column 0 text."""
    return dict(kind="table", x=x, y=y, widths=widths, rows=rows, size=size, row_h=row_h,
                align=align or ["l"] * len(widths), heavy=set(heavy), thin=set(thin), merges=merges,
                markers=markers or {}, w=sum(widths), h=row_h * len(rows))


def table_h(t):
    return t["h"]


def layout():
    L = []
    # Header band.
    L.append(T(1.0, 0.55, 39.0, 1.15, [P(("Contrast, Predict, or Rotate? Self-Supervised Pretraining When Labels Are Scarce", True),
                                         size=58, color=DUKE, after=0)], name="Title"))
    L.append(T(1.0, 1.85, 39.0, 0.75, [P(("With 500 CIFAR-10 labels, SimCLR reached 89.1% test accuracy; training from "
                                          "scratch with 5,000 labels reached 72.0% (batch 256)", True), size=34, color=ROYAL, after=0)]))
    L.append(T(1.0, 2.7, 39.0, 0.6, [P("Pengyu Li · Teresa (Yutong) Liang · Duke University · ECE 661 · Team 38 · Fall 2026",
                                       size=28, color=BODY, after=0)]))
    L.append(R(1.0, 3.78, 46.0, 0.08, DUKE))

    # ---------------- left column: introduction and method
    y = TOP
    L += header(LX, y, LW, "Introduction"); y += 1.1
    L.append(T(LX, y, LW, 5.0, [
        P(("If we can label only 500 images, which pretraining method gives us the best starting point?", True),
          color=INK, after=0.15),
        P("SimCLR, SimSiam and RotNet each report results with their own encoder, schedule and evaluation, so we "
          "trained all three on the same ResNet-50 for the same 1,000 epochs and scored them the same way.",
          after=0),
    ])); y += 2.75
    L.append(T(LX, y, LW, 4.6, [
        P(("Contributions", True), color=INK, after=0.12),
        P("Controlled comparison: 3 methods × 2 batch sizes × 1,000 epochs on one ResNet-50, scored by one "
          "recipe (97 runs)", bullet=True, after=0.12),
        P("SimCLR reproduced: 93.1% linear eval vs 94.0% in the paper", bullet=True, after=0.12),
        P("Two follow-up checks on RotNet's late drop and the batch-1024 gap", bullet=True, after=0),
    ])); y += 3.35
    L += header(LX, y, LW, "Methodology"); y += 1.15
    h = fig_h("poster_method", LW)
    L.append(I(os.path.join(FIG, "poster_method.png"), LX, y, LW, h)); y += h + 0.3
    setup = [[("Encoder", True), "ResNet-50, CIFAR stem (3×3 conv, no max-pool)"],
             [("Pretraining", True), "50k unlabeled images, 1,000 epochs, batch 256, 1024"],
             [("Linear eval", True), "frozen encoder + linear layer, all labels"],
             [("Fine-tuning", True), "whole network on 1, 3, 5, 10% of labels"],
             [("Supervised", True), "same ResNet-50 from scratch, same subsets"],
             [("Protocol", True), "seed 0; test set never used to stop or select"]]
    t = TABLE(LX, y, [2.75, LW - 2.75], setup, size=22, row_h=0.44, heavy=(0, len(setup)),
              thin=range(1, len(setup)))
    L.append(t); y += table_h(t)
    left_end = y

    # ---------------- middle column: results
    y = TOP
    L += header(MX, y, MW, "Results"); y += 1.15
    L.append(finding(MX, y, MW, 1.0, "SimCLR with 1% of the labels beats supervised training with 10%")); y += 0.95
    D = "–"
    res = [["", "", "Fine-tune, labeled fraction", "", "", "", "Linear eval"],
           [("Method", True), ("Batch", True), ("1%", True), ("3%", True), ("5%", True), ("10%", True),
            ("100%, frozen", True)],
           ["Supervised (scratch)", "256", "31.4", "42.3", "55.1", "72.0", D],
           ["", "1024", D, "38.4", "50.1", "60.9", D],
           ["RotNet", "256", "41.8", "56.1", "68.3", "81.1", "54.2"],
           ["", "1024", "36.0", "50.8", "59.5", "65.9", "53.8"],
           ["SimSiam", "256", "59.1", "73.1", "78.1", "83.9", "85.8"],
           ["", "1024", "58.3", "71.8", "78.5", "84.2", "88.1"],
           [("SimCLR", True), "256", ("89.1", True), ("90.3", True), ("90.6", True), ("91.2", True), ("92.7", True)],
           ["", "1024", ("89.9", True), ("91.0", True), ("91.4", True), ("92.3", True), ("93.1", True)],
           ["SimCLR paper [1]", "1024", "", "", "", "", "94.0"]]
    widths = [5.0, 1.6, 1.85, 1.85, 1.85, 1.85, 2.9]
    t = TABLE(MX + (MW - sum(widths)) / 2, y, widths, res, size=22, row_h=0.45,
              align=["l", "r", "r", "r", "r", "r", "r"], heavy=(0, len(res)), thin=(2, 4, 6, 8, 10),
              merges=((0, 2, 5),),
              markers={2: COLORS["supervised"], 4: COLORS["rotnet"], 6: COLORS["simsiam"], 8: COLORS["simclr"]})
    L.append(t); y += table_h(t) + 0.08
    L.append(caption(MX, y, MW, 0.7, "CIFAR-10 test top-1 (%), ResNet-50, seed 0. Fine-tune: whole network from the "
                                     "epoch-1,000 encoder. Supervised: same network from random weights.")); y += 0.85
    h = fig_h("poster_label_fraction", MW - 0.3)
    L.append(I(os.path.join(FIG, "poster_label_fraction.png"), MX + 0.15, y, MW - 0.3, h)); y += h + 0.25
    L.append(finding(MX, y, MW, 1.0, "Longer pretraining helps SimCLR and SimSiam; RotNet's linear eval falls")); y += 1.0
    h = fig_h("poster_linear_epochs", MW - 0.3)
    L.append(I(os.path.join(FIG, "poster_linear_epochs.png"), MX + 0.15, y, MW - 0.3, h)); y += h + 0.05
    L.append(caption(MX, y, MW, 0.75, "Frozen encoder + linear classifier on all labels, every 100 epochs (SimCLR "
                                       "Figure B.7 format). One learning rate per batch, so no error bars.")); y += 0.85
    mid_end = y

    # ---------------- right column: ablations, conclusion, references
    y = TOP
    L += header(RX, y, RW, "Ablations"); y += 1.1
    L.append(finding(RX, y, RW, 1.0, "Same frozen RotNet features: SGD 54.2%, L-BFGS 81.9%")); y += 1.0
    h = fig_h("poster_probe", RW)
    L.append(I(os.path.join(FIG, "poster_probe.png"), RX, y, RW, h)); y += h + 0.15
    L.append(T(RX, y, RW, 2.5, [
        P("At epoch 1,000, L-BFGS on standardized features scores 81.9%, within 0.4 points of its peak, while "
          "SGD drops 18 points. The class information is still there; we have not isolated which probe "
          "difference matters", bullet=True, size=26, after=0.1),
        P("The block before the last scores 88.3%: the final block specializes in rotation", bullet=True,
          size=26, after=0),
    ])); y += 2.2
    L.append(finding(RX, y, RW, 1.0, "Batch 1024 hurts only the methods that need long fine-tuning")); y += 1.0
    h = fig_h("poster_batch_delta", RW)
    L.append(I(os.path.join(FIG, "poster_batch_delta.png"), RX, y, RW, h)); y += h + 0.1
    L.append(T(RX, y, RW, 1.3, [
        P("Same epochs, but batch 1024 gets 400 updates instead of 1,900. RotNet stopped at 83% training "
          "accuracy, still learning; SimCLR and SimSiam features need few updates. Likely cause, not yet "
          "tested directly", bullet=True, size=26, after=0),
    ])); y += 1.55
    L += header(RX, y, RW, "Conclusion"); y += 1.1
    L.append(T(RX, y, RW, 3.0, [
        P("With the same ResNet-50, 1,000-epoch budget and evaluation, SimCLR > SimSiam > RotNet > supervised "
          "in every setting we ran. SimCLR needs the fewest labels.", size=26, after=0.1),
        P(("Limits: ", True), "one run per setting, so we cannot tell how consistently the small batch-size "
          "differences would recur.", size=26, after=0),
    ])); y += 2.85
    right_end = y

    # References, QR and AI acknowledgment under the left column.
    y = left_end + 0.45
    L.append(T(LX, y, LW - 2.6, 2.4, [
        P(("References", True), size=20, color=INK, after=0.05),
        P("[1] Chen et al. A simple framework for contrastive learning (SimCLR). ICML 2020.", size=17, after=0.02),
        P("[2] Gidaris et al. Predicting image rotations (RotNet). ICLR 2018.", size=17, after=0.02),
        P("[3] Chen & He. Exploring simple Siamese learning (SimSiam). CVPR 2021.", size=17, after=0.02),
        P("[4] He et al. Deep residual learning (ResNet). CVPR 2016.", size=17, after=0.1),
        P(("AI acknowledgment. ", True), "Claude and Codex were used to assist with coding, making figures, "
          "and editing the poster and report.", size=17, after=0),
    ]))
    L.append(I(os.path.join(FIG, "qr_repo.png"), LX + LW - 2.3, y + 0.05, 2.3, 2.3))
    left_end = y + 2.4
    print(f"column ends (in): left {left_end:.2f}  middle {mid_end:.2f}  right {right_end:.2f}  (page {H})")
    return L


# ---------------------------------------------------------------- PPTX
def _hex(c):
    return RGBColor.from_string(c)


A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
NO_STYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # PowerPoint "No Style, No Grid"


def _cell_text(c):
    return (c, False) if isinstance(c, str) else c


def _border(tcPr, tag, width_pt=None, color=None):
    ln = tcPr.makeelement(A_NS + tag, {"w": str(int(Pt(width_pt))) if width_pt else "0"})
    if width_pt:
        fill = ln.makeelement(A_NS + "solidFill", {})
        fill.append(fill.makeelement(A_NS + "srgbClr", {"val": color}))
        ln.append(fill)
    else:
        ln.append(ln.makeelement(A_NS + "noFill", {}))
    return ln


def add_table(slide, el):
    rows, widths = el["rows"], el["widths"]
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(el["x"]), Inches(el["y"]),
                                   Inches(sum(widths)), Inches(el["h"]))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    sid = tblPr.find(A_NS + "tableStyleId")
    if sid is None:
        sid = tblPr.makeelement(A_NS + "tableStyleId", {})
        tblPr.append(sid)
    sid.text = NO_STYLE
    for j, w in enumerate(widths):
        tbl.columns[j].width = Inches(w)
    for i in range(len(rows)):
        tbl.rows[i].height = Inches(el["row_h"])
    for (r, c0, c1) in el["merges"]:
        tbl.cell(r, c0).merge(tbl.cell(r, c1))
    for i, row in enumerate(rows):
        for j, cell_val in enumerate(row):
            cell = tbl.cell(i, j)
            text, bold = _cell_text(cell_val)
            cell.margin_left = Inches(0.42 if (j == 0 and i in el["markers"]) else 0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.background()
            tf = cell.text_frame
            tf.word_wrap = False
            para = tf.paragraphs[0]
            align = "c" if any(r == i and c0 <= j <= c1 for r, c0, c1 in el["merges"]) else el["align"][j]
            para.alignment = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT, "c": PP_ALIGN.CENTER}[align]
            run = para.add_run()
            run.text = text
            f = run.font
            f.name, f.size, f.bold = "Arial", Pt(el["size"]), bold
            f.color.rgb = _hex(INK if bold else BODY)
            tcPr = cell._tc.get_or_add_tcPr()
            top = 2.25 if i in el["heavy"] else (1.0 if i in el["thin"] else None)
            bot = 2.25 if i + 1 in el["heavy"] else (1.0 if i + 1 in el["thin"] else None)
            edges = [_border(tcPr, "lnL"), _border(tcPr, "lnR"),
                     _border(tcPr, "lnT", top, RULE if top and top > 2 else THIN),
                     _border(tcPr, "lnB", bot, RULE if bot and bot > 2 else THIN)]
            for k, e in enumerate(edges):
                tcPr.insert(k, e)
    # Group rule under the spanning header (only under the merged span), as in booktabs \cmidrule.
    for (r, c0, c1) in el["merges"]:
        for j in range(c0, c1 + 1):
            tcPr = tbl.cell(r, j)._tc.get_or_add_tcPr()
            old = tcPr.find(A_NS + "lnB")
            tcPr.replace(old, _border(tcPr, "lnB", 1.0, THIN))
    for r, color in el["markers"].items():
        sq = 0.24
        m = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(el["x"] + 0.1),
                                   Inches(el["y"] + r * el["row_h"] + (el["row_h"] - sq) / 2), Inches(sq), Inches(sq))
        m.fill.solid()
        m.fill.fore_color.rgb = _hex(color)
        m.line.fill.background()
        m.shadow.inherit = False


def build(template, L):
    prs = Presentation(template)
    slide = prs.slides[0]
    keep = None
    for sh in list(slide.shapes):
        # Keep only the Duke logo group (top right); all other template shapes are examples.
        if sh.shape_type == 6 and any(c.shape_type == 13 for c in sh.shapes) and sh.left > prs.slide_width * 0.8:
            keep = sh
            continue
        sh._element.getparent().remove(sh._element)
    k = SCALE
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    if keep is not None:
        keep.left, keep.top = int(keep.left * k), int(keep.top * k)
        keep.width, keep.height = int(keep.width * k), int(keep.height * k)
        # Effect sizes are absolute, so the logo box's drop shadow must be scaled with the slide, as
        # Google Slides does when the page is resized (ECE662 poster); unscaled it reads as a gray box.
        for shdw in keep._element.iter(A_NS + "outerShdw"):
            for attr in ("blurRad", "dist"):
                if shdw.get(attr):
                    shdw.set(attr, str(int(int(shdw.get(attr)) * k)))
    for el in L:
        x, y, w = Inches(el["x"]), Inches(el["y"]), Inches(el["w"])
        if el["kind"] == "rect":
            s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, Inches(el["h"]))
            s.fill.solid()
            s.fill.fore_color.rgb = _hex(el["fill"])
            s.line.fill.background()
            s.shadow.inherit = False
        elif el["kind"] == "image":
            slide.shapes.add_picture(el["path"], x, y, width=w)
        elif el["kind"] == "table":
            add_table(slide, el)
        else:
            tb = slide.shapes.add_textbox(x, y, w, Inches(el["h"]))
            if el.get("name"):
                tb.name = el["name"]
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE}[el["anchor"]]
            for i, p in enumerate(el["paras"]):
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER}[p["align"]]
                para.line_spacing = Pt(p["size"] * LINE)
                para.space_after = Inches(p["after"])
                runs = list(p["runs"])
                if p["bullet"]:
                    pPr = para._p.get_or_add_pPr()
                    indent = int(Pt(p["size"] * 0.9))
                    pPr.set("marL", str(indent))
                    pPr.set("indent", str(-indent))
                    bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
                    pPr.append(bu)
                for text, bold in runs:
                    for j, chunk in enumerate(text.split("\n")):
                        if j:
                            para.add_line_break()
                        r = para.add_run()
                        r.text = chunk
                        f = r.font
                        f.name, f.size, f.bold = "Arial", Pt(p["size"]), bold
                        f.color.rgb = _hex(p["color"])
    prs.save(OUT_PPTX)
    print("Wrote", OUT_PPTX)


# ---------------------------------------------------------------- preview
_fonts = {}


def _width_pt(text, size, bold):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT[bold], size=size * 10)
    return _fonts[key].getlength(text) / 10.0


def wrap(p, width_pt):
    """Greedy word wrap over runs; returns lines as lists of (text, bold)."""
    indent = p["size"] * 0.9 if p["bullet"] else 0.0
    words = []
    for text, bold in p["runs"]:
        for j, seg in enumerate(text.split("\n")):
            if j:
                words.append(("\n", bold))
            for w in seg.split(" "):
                if w:
                    words.append((w, bold))
    lines, cur, cur_w = [], [], indent
    for w, bold in words:
        if w == "\n":
            lines.append(cur)
            cur, cur_w = [], indent
            continue
        add = _width_pt((" " if cur else "") + w, p["size"], bold)
        if cur and cur_w + add > width_pt:
            lines.append(cur)
            cur, cur_w = [], indent
            add = _width_pt(w, p["size"], bold)
        cur.append((w, bold))
        cur_w += add
    lines.append(cur)
    return lines, indent


def preview_table(ax, el):
    problems = []
    x0, y0, rh = el["x"], el["y"], el["row_h"]
    total = sum(el["widths"])
    for i in range(len(el["rows"]) + 1):
        lw = 2.25 if i in el["heavy"] else (1.0 if i in el["thin"] else 0)
        if lw:
            ax.plot([x0, x0 + total], [y0 + i * rh] * 2, color="#" + (RULE if lw > 2 else THIN), lw=lw * 40 / 72 * 1.6)
    for (r, c0, c1) in el["merges"]:
        xa = x0 + sum(el["widths"][:c0]) + 0.08
        xb = x0 + sum(el["widths"][:c1 + 1]) - 0.08
        ax.plot([xa, xb], [y0 + (r + 1) * rh] * 2, color="#" + THIN, lw=1.0 * 40 / 72 * 1.6)
    for r, color in el["markers"].items():
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x0 + 0.1, y0 + r * rh + (rh - 0.24) / 2), 0.24, 0.24, color="#" + color, lw=0))
    for i, row in enumerate(el["rows"]):
        for j, val in enumerate(row):
            text, bold = _cell_text(val)
            if not text:
                continue
            merged = [(c0, c1) for r, c0, c1 in el["merges"] if r == i and c0 == j]
            if merged:
                c0, c1 = merged[0]
                cx0, cw, align = x0 + sum(el["widths"][:c0]), sum(el["widths"][c0:c1 + 1]), "c"
            else:
                cx0, cw, align = x0 + sum(el["widths"][:j]), el["widths"][j], el["align"][j]
            ml = 0.42 if (j == 0 and i in el["markers"]) else 0.08
            tw = _width_pt(text, el["size"], bold) / 72
            if tw > cw - ml - 0.08:
                problems.append(f"table cell too wide: {text!r}")
            tx = {"l": cx0 + ml, "r": cx0 + cw - 0.08 - tw, "c": cx0 + (cw - tw) / 2}[align]
            ax.text(tx, y0 + i * rh + rh / 2, text, fontsize=el["size"], family="Arial", va="center",
                    weight="bold" if bold else "normal", color="#" + (INK if bold else BODY))
    return problems


def preview(L, path=OUT_PREVIEW, dpi=40):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    logo = os.path.join(HERE, "figures", "_logo.png")
    if os.path.exists(logo):
        ax.imshow(mpimg.imread(logo), extent=(41.2, 46.3, 3.65, 0.58))
    problems = []
    for el in L:
        if el["kind"] == "rect":
            ax.add_patch(Rectangle((el["x"], el["y"]), el["w"], el["h"], color="#" + el["fill"], lw=0))
        elif el["kind"] == "table":
            problems += preview_table(ax, el)
        elif el["kind"] == "image":
            img = mpimg.imread(el["path"])
            h = el["w"] * img.shape[0] / img.shape[1]
            ax.imshow(img, extent=(el["x"], el["x"] + el["w"], el["y"] + h, el["y"]))
        else:
            y = el["y"]
            for p in el["paras"]:
                lines, indent = wrap(p, el["w"] * 72)
                lh = p["size"] * LINE / 72
                for li, line in enumerate(lines):
                    x = el["x"] + (indent / 72 if p["bullet"] else 0)
                    if p["bullet"] and li == 0:
                        ax.text(el["x"], y + lh * 0.8, "•", fontsize=p["size"], color="#" + p["color"],
                                family="Arial", va="baseline")
                    total = sum(_width_pt((" " if k else "") + w, p["size"], b) for k, (w, b) in enumerate(line)) / 72
                    if p["align"] == "c":
                        x = el["x"] + (el["w"] - total) / 2
                    for k, (w, b) in enumerate(line):
                        t = (" " if k else "") + w
                        ax.text(x, y + lh * 0.8, t, fontsize=p["size"], color="#" + p["color"], family="Arial",
                                weight="bold" if b else "normal", va="baseline")
                        x += _width_pt(t, p["size"], b) / 72
                    y += lh
                y += p["after"]
            if y - el["y"] > el["h"] + 0.02:
                first = el["paras"][0]["runs"][0][0][:40]
                problems.append(f"overflow {y - el['y'] - el['h']:.2f} in: {first!r}")
            if os.environ.get("POSTER_BOXES"):
                ax.add_patch(Rectangle((el["x"], el["y"]), el["w"], el["h"], fill=False, ec="red", lw=0.5))
    fig.savefig(path, dpi=dpi)
    print("Wrote", path)
    for p in problems:
        print("  ", p)


def make_qr():
    import qrcode
    os.makedirs(FIG, exist_ok=True)
    img = qrcode.make(REPO_URL, border=1).convert("RGB")
    img.save(os.path.join(FIG, "qr_repo.png"))


def save_logo(template):
    """Copy the template's Duke logo image for the preview only."""
    prs = Presentation(template)
    for sh in prs.slides[0].shapes:
        if sh.shape_type == 6 and sh.left > prs.slide_width * 0.8:
            for c in sh.shapes:
                if c.shape_type == 13:
                    open(os.path.join(FIG, "_logo.png"), "wb").write(c.image.blob)


if __name__ == "__main__":
    template = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ECE661_Poster_Template.pptx")
    make_qr()
    save_logo(template)
    L = layout()
    build(template, L)
    preview(L)
