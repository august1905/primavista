"""Small born-digital PDFs for the vector-PDF tests, written from scratch:
a CFF music font built with fontTools (a few made-up glyph shapes under
SMuFL or LilyPond glyph names), staff lines, stems and barlines as paths,
symbols as text. Nothing here comes from a real score or font.

    pdf_bytes = make_pdf(page)       # page: Page (staves, glyphs, lines)
"""
from __future__ import annotations

import io
import zlib

# glyph shapes (polygons in font units, 1000 per em); one em = 4 staff spaces
# as in SMuFL. Every shape has its own box, so a glyph is known by its box.
SHAPES = {
    "noteheadBlack": [(0, -125), (295, -125), (295, 125), (0, 125)],
    "noteheadHalf": [(0, -126), (296, -126), (296, 126), (0, 126)],
    "gClef": [(0, -650), (320, -650), (320, 1100), (0, 1100)],
    "fClef": [(0, -500), (310, -500), (310, 260), (0, 260)],
    "timeSig4": [(0, -250), (240, -250), (240, 250), (0, 250)],
    "timeSig3": [(0, -251), (230, -251), (230, 251), (0, 251)],
    "timeSig1": [(0, -252), (235, -252), (235, 252), (0, 252)],
    "restQuarter": [(0, -380), (150, -380), (150, 370), (0, 370)],
    "accidentalSharp": [(0, -350), (250, -350), (250, 350), (0, 350)],
    "augmentationDot": [(0, -50), (100, -50), (100, 50), (0, 50)],
    "dynamicForte": [(0, -110), (260, -110), (260, 480), (0, 480)],
    "dynamicPiano": [(0, -120), (270, -120), (270, 400), (0, 400)],
    "mystery": [(0, 0), (333, 0), (333, 333), (0, 333)],
}
SMUFL = {"noteheadBlack": 0xE0A4, "noteheadHalf": 0xE0A3, "gClef": 0xE050, "fClef": 0xE062, "timeSig4": 0xE084,
         "timeSig3": 0xE083, "timeSig1": 0xE081, "restQuarter": 0xE4E5, "accidentalSharp": 0xE262, "augmentationDot": 0xE1E7,
         "dynamicForte": 0xE522, "dynamicPiano": 0xE520, "mystery": 0xF400}
LILY = {"noteheadBlack": "noteheads.s2", "noteheadHalf": "noteheads.s1", "gClef": "clefs.G", "fClef": "clefs.F",
        "timeSig4": "four", "timeSig3": "three", "timeSig1": "one", "restQuarter": "rests.2", "accidentalSharp": "accidentals.sharp",
        "augmentationDot": "dots.dot", "dynamicForte": "f", "dynamicPiano": "p", "mystery": "mystery"}


def cff_font(names, family="TestMusic"):
    """Bare CFF bytes of a font with the glyphs of SHAPES under `names`
    ({shape: glyph name})."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.t2CharStringPen import T2CharStringPen
    order = [".notdef"] + [names[k] for k in SHAPES]
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({})
    css = {}
    for gname in order:
        pen = T2CharStringPen(400, None)
        shape = next((SHAPES[k] for k in SHAPES if names[k] == gname), None)
        if shape:
            pen.moveTo(shape[0])
            for p in shape[1:]:
                pen.lineTo(p)
            pen.closePath()
        css[gname] = pen.getCharString()
    fb.setupCFF(family, {"FullName": family}, css, {})
    fb.setupHorizontalMetrics({g: (400, 0) for g in order})
    fb.setupHorizontalHeader()
    fb.setupMaxp()
    fb.setupPost()
    font = fb.font
    return font["CFF "].compile(font)


class Page:
    """A page in points, y DOWN from the top (converted when written)."""

    def __init__(self, width=595.0, height=842.0):
        self.width, self.height = width, height
        self.ops = []           # content-stream operations
        self.glyphs = []        # (shape, x, baseline y, em size, twin)

    def line(self, x0, y0, x1, y1, width=0.5):
        H = self.height
        self.ops.append(f"{width:.3f} w {x0:.3f} {H - y0:.3f} m {x1:.3f} {H - y1:.3f} l S")

    def rect(self, x0, y0, x1, y1):
        H = self.height
        self.ops.append(f"{x0:.3f} {H - y1:.3f} {x1 - x0:.3f} {y1 - y0:.3f} re f")

    def curve(self, x0, y0, x1, y1, bulge, thick=0.6):
        """A tie or slur as MuseScore and LilyPond draw it: a filled
        crescent of two Beziers from (x0, y0) to (x1, y1), bowing by
        `bulge` (negative: upwards)."""
        H = self.height
        mx0, mx1 = x0 + (x1 - x0) / 3, x0 + 2 * (x1 - x0) / 3
        o = f"{x0:.3f} {H - y0:.3f} m "
        o += f"{mx0:.3f} {H - (y0 + bulge):.3f} {mx1:.3f} {H - (y1 + bulge):.3f} {x1:.3f} {H - y1:.3f} c "
        b2 = bulge - thick if bulge > 0 else bulge + thick
        o += f"{mx1:.3f} {H - (y1 + b2):.3f} {mx0:.3f} {H - (y0 + b2):.3f} {x0:.3f} {H - y0:.3f} c f"
        self.ops.append(o)

    def staff(self, top, x0, x1, S=5.0, width=0.5):
        for i in range(5):
            self.line(x0, top + i * S, x1, top + i * S, width)

    def glyph(self, shape, x, y, S=5.0, big=False, anchor=None):
        """A symbol, its baseline (SMuFL: the staff position of its origin) at
        y. big: written the way MuseScore writes it (a 0.2 matrix, the glyph
        placed by `cm` at `anchor` (default: x, y) and moved from there by
        Td), where PDFium's text page drops a repeat of the glyph just
        before it (the second note of a chord in seconds)."""
        self.glyphs.append((shape, x, y, 4 * S, big, anchor or (x, y)))

    def text(self, s, x, y, size=10.0, font="F2"):
        self.ops.append(("text", s, x, y, size, font))


def _content(page, codes):
    H = page.height
    out = []
    for op in page.ops:
        if isinstance(op, str):
            out.append(op)
        else:
            _, s, x, y, size, font = op
            esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            out.append(f"BT /{font} {size:.3f} Tf 1 0 0 1 {x:.3f} {H - y:.3f} Tm ({esc}) Tj ET")
    for shape, x, y, em, big, (ax, ay) in page.glyphs:
        c = codes[shape]
        if big:
            out.append(f"q 0.2 0 0 -0.2 0 {H:.3f} cm q 1 0 0 1 {ax * 5:.3f} {ay * 5:.3f} cm BT /F1 {em * 5:.3f} Tf "
                       f"1 0 0 -1 0 0 Tm {(x - ax) * 5:.3f} {-(y - ay) * 5:.3f} Td <{c:02X}> Tj ET Q Q")
        else:
            out.append(f"BT /F1 {em:.3f} Tf 1 0 0 1 {x:.3f} {H - y:.3f} Tm <{c:02X}> Tj ET")
    return "\n".join(out).encode("latin-1")


def make_pdf(page, names="smufl", base_font="ABCDEF+TestMusic", with_text_font=True, compress=True, first_code=33):
    """The page as PDF bytes. names: "smufl" (glyph names uniE0A4 ...: the
    PDF keeps SMuFL code points) or "lily" (LilyPond names, no Unicode).
    first_code: the music font's first character code (LilyPond's subsets
    start at 0)."""
    gnames = ({k: f"uni{v:04X}" for k, v in SMUFL.items()} if names == "smufl" else dict(LILY))
    cff = cff_font(gnames)
    shapes = list(SHAPES)
    codes = {k: first_code + i for i, k in enumerate(shapes)}
    diffs = " ".join(f"/{gnames[k]}" for k in shapes)
    content = _content(page, codes)
    objs = []

    def add(body):
        objs.append(body)
        return len(objs)

    def stream(dict_, data):
        if compress:
            data = zlib.compress(data)
            dict_ = dict_ + " /Filter /FlateDecode"
        return b"<< " + dict_.encode() + b" /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + \
            b"\nendstream"

    font_file = add(stream("/Subtype /Type1C", cff))
    desc = add(f"<< /Type /FontDescriptor /FontName /{base_font} /Flags 4 /FontBBox [-100 -700 600 1200] "
               f"/ItalicAngle 0 /Ascent 1100 /Descent -700 /CapHeight 700 /StemV 80 /FontFile3 {font_file} 0 R >>"
               .encode())
    widths = " ".join("400" for _ in shapes)
    f1 = add(f"<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} /FirstChar {first_code} "
             f"/LastChar {first_code + len(shapes) - 1} "
             f"/Widths [{widths}] /Encoding << /Type /Encoding /Differences [{first_code} {diffs}] >> "
             f"/FontDescriptor {desc} 0 R >>".encode())
    f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>")
    f3 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>")
    f4 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>")
    cs = add(stream("", content))
    fonts = f"/F1 {f1} 0 R" + (f" /F2 {f2} 0 R /F3 {f3} 0 R /F4 {f4} 0 R" if with_text_font else "")
    pg_index = len(objs) + 1
    pages_index = len(objs) + 2
    add(f"<< /Type /Page /Parent {pages_index} 0 R /MediaBox [0 0 {page.width:.0f} {page.height:.0f}] "
        f"/Resources << /Font << {fonts} >> >> /Contents {cs} 0 R >>".encode())
    add(f"<< /Type /Pages /Kids [{pg_index} 0 R] /Count 1 >>".encode())
    cat = add(f"<< /Type /Catalog /Pages {pages_index} 0 R >>".encode())
    out = io.BytesIO()
    out.write(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, body in enumerate(objs, 1):
        offs.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for o in offs:
        out.write(f"{o:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root {cat} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def piano_page(names_big=False):
    """A grand staff in 3/4. Bar 1: quarters A4 B4 C5 (treble) over C3,
    F3+A3 (a chord in thirds) and a quarter rest (bass). Bar 2: a dotted
    half F#5 over three quarter rests. The system's opening line joins the
    staves; f under the treble's first note, "dolce" over it; a title; a
    volta "1" over bar 2, its number in the music font (as LilyPond writes
    it)."""
    S = 5.0
    p = Page()
    t1, t2 = 100.0, 140.0             # staff tops
    x0, x1 = 60.0, 300.0
    p.staff(t1, x0, x1, S)
    p.staff(t2, x0, x1, S)
    p.line(x0, t1, x0, t2 + 4 * S, 0.8)          # the system's opening line joins the staves
    for bx in (190.0, 300.0):
        p.line(bx, t1, bx, t1 + 4 * S, 0.8)
        p.line(bx, t2, bx, t2 + 4 * S, 0.8)
    # clefs and time signatures (SMuFL origins: G clef on line 2, F clef on line 4)
    p.glyph("gClef", x0 + 3, t1 + 3 * S, S)
    p.glyph("fClef", x0 + 3, t2 + 1 * S, S)
    for t in (t1, t2):
        p.glyph("timeSig3", x0 + 22, t + 1 * S, S)
        p.glyph("timeSig4", x0 + 22, t + 3 * S, S)       # 3 over 4
    # treble (lines F5 D5 B4 G4 E4 from the top): A4, B4, C5
    hw = 0.295 * 4 * S
    for k, (yy) in enumerate((t1 + 2.5 * S, t1 + 2.0 * S, t1 + 1.5 * S)):
        x = 100.0 + 30 * k
        p.glyph("noteheadBlack", x, yy, S, big=names_big)
        p.line(x + hw - 0.3, yy, x + hw - 0.3, yy - 3.5 * S, 0.6)       # stem up
    # bass (lines A3 F3 D3 B2 G2 from the top): C3, then F3 + A3
    p.glyph("noteheadBlack", 100.0, t2 + 2.5 * S, S, big=names_big)
    p.line(100.0 + hw - 0.3, t2 + 2.5 * S, 100.0 + hw - 0.3, t2 - 1.0 * S, 0.6)
    for yy in (t2 + 1.0 * S, t2 + 0.0 * S):        # a chord in thirds: one stem
        p.glyph("noteheadBlack", 130.0, yy, S, big=names_big)
    p.line(130.0 + hw - 0.3, t2 + 1.0 * S, 130.0 + hw - 0.3, t2 - 3.0 * S, 0.6)
    p.glyph("restQuarter", 160.0, t2 + 2.0 * S, S)
    # bar 2: F#5 (top line), a dotted half; bass: three quarter rests
    p.glyph("accidentalSharp", 200.0, t1, S)
    p.glyph("noteheadHalf", 210.0, t1, S, big=names_big)
    p.line(210.3, t1, 210.3, t1 + 3.5 * S, 0.6)        # stem down, on the left
    p.glyph("augmentationDot", 210.0 + 1.6 * S, t1 - 0.5 * S, S)
    for k in range(3):
        p.glyph("restQuarter", 205.0 + 30 * k, t2 + 2.0 * S, S)
    p.glyph("dynamicForte", 100.0, t1 + 7.0 * S, S)
    p.line(192.0, t1 - 4 * S, 298.0, t1 - 4 * S, 0.5)
    p.line(192.0, t1 - 4 * S, 192.0, t1 - 2.5 * S, 0.5)
    p.glyph("timeSig1", 195.0, t1 - 2.4 * S, S)
    p.text("Test Title", 200.0, 50.0, 22.0, "F4")
    p.text("dolce", 100.0, t1 - 4 * S, 9.0, "F2")
    p.text("Bbm7/F", 130.0, t1 - 5.5 * S, 10.0, "F4")
    return p


def chord_page(big=True, S=5.0):
    """One staff, one bar: a chord in seconds (G4 + A4, the A right of the
    stem) as a music font set large under a small matrix (MuseScore's way),
    then a time signature of two equal digits one over the other."""
    p = Page()
    t = 100.0
    p.staff(t, 60.0, 200.0, S)
    p.line(200.0, t, 200.0, t + 4 * S, 0.8)
    p.glyph("gClef", 63.0, t + 3 * S, S)
    p.glyph("timeSig4", 82.0, t + 1 * S, S, big=big, anchor=(82.0, t + 2 * S))
    p.glyph("timeSig4", 82.0, t + 3 * S, S, big=big, anchor=(82.0, t + 2 * S))
    hw = 0.295 * 4 * S
    p.glyph("noteheadHalf", 120.0, t + 3.0 * S, S, big=big)          # G4
    p.glyph("noteheadHalf", 120.0 + hw, t + 2.5 * S, S, big=big, anchor=(120.0, t + 3.0 * S))     # A4
    p.line(120.0 + hw - 0.3, t + 3.0 * S, 120.0 + hw - 0.3, t - 0.5 * S, 0.6)
    p.glyph("noteheadHalf", 160.0, t + 3.0 * S, S, big=big)
    p.line(160.0 + hw - 0.3, t + 3.0 * S, 160.0 + hw - 0.3, t - 0.5 * S, 0.6)
    return p
