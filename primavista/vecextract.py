"""What a PDF page draws, read through PDFium: characters with their font,
code, glyph box and size, and paths (lines, rectangles, curves) with their
fill / stroke and width. Page coordinates in points, origin top-left, y down.

    vp = extract(pdf_page)          # a pypdfium2 PdfPage
    vp.chars, vp.shapes, vp.fonts, vp.image_frac, vp.invisible_chars

A character's glyph is named from its font when the PDF keeps no usable
Unicode (LilyPond's Emmentaler through Ghostscript): the glyph's box in em
units is matched against the boxes of the glyphs of the embedded font
program (fontTools), which carry the glyph names. Then glyphmaps.resolve
gives the reader's class.
"""
from __future__ import annotations

import ctypes
import io
import math

import numpy as np

from . import glyphmaps


def _raw():
    import pypdfium2.raw as R
    return R


def available():
    """PDFium has what the vector path needs (text objects per character,
    font programs)."""
    try:
        R = _raw()
    except ImportError:
        return False
    return all(hasattr(R, n) for n in ("FPDFText_GetTextObject", "FPDFFont_GetFontData", "FPDFTextObj_GetFont",
                                       "FPDFFont_GetBaseFontName", "FPDFPath_GetPathSegment"))


# ----------------------------------------------------------------------------- records
class Font:
    """A font of the page: name (subset prefix removed), embedded, its glyph
    boxes in em units by glyph name (from the font program), the glyph name
    of each code when the program says so."""

    def __init__(self, name, embedded, data):
        self.name = glyphmaps.base_name(name)
        self.family = glyphmaps.family(name)
        self.embedded = bool(embedded)
        self.data = data or b""
        self.boxes = None          # {glyph name: (x0, y0, x1, y1) em}
        self.code_names = {}       # code -> glyph name (font's own encoding / cmap)
        self.music = False         # set once its characters are resolved
        self._parsed = False

    def parse(self):
        if self._parsed:
            return
        self._parsed = True
        if not self.data:
            return
        try:
            self.boxes, self.code_names = _font_program(self.data)
        except Exception:  # noqa: BLE001 - a font we can't read: no names
            self.boxes, self.code_names = None, {}

    def __repr__(self):
        return f"<Font {self.name}>"


class Char:
    __slots__ = ("font", "code", "uni_ok", "x0", "y0", "x1", "y1", "ox", "oy", "size", "angle", "name",
                 "cls", "role", "text", "emb")

    def __init__(self, font, code, uni_ok, box, origin, size, angle, emb):
        self.font, self.code, self.uni_ok = font, code, uni_ok
        self.x0, self.y0, self.x1, self.y1 = box
        self.ox, self.oy = origin
        self.size = size            # em on the page (pt)
        self.angle = angle
        self.emb = emb              # glyph box in em units (x0, y0, x1, y1), y up
        self.name = None
        self.cls = None
        self.role = None
        self.text = chr(code) if 0 < code < 0x110000 else ""

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    def __repr__(self):
        return f"<Char {self.font.name} {self.code:04X} {self.name or ''} {self.cls} {self.role} " \
               f"{self.cx:.1f},{self.cy:.1f}>"


class Shape:
    """One subpath: pts (N, 2) page points (curves flattened), closed,
    filled, stroked, width (pt, stroke), dashed, curved (had Beziers),
    gray (0 black .. 255 white of the paint used)."""
    __slots__ = ("pts", "closed", "filled", "stroked", "width", "dashed", "curved", "gray", "x0", "y0", "x1",
                 "y1", "kind", "n_raw", "group")

    def __init__(self, pts, closed, filled, stroked, width, dashed, curved, gray, n_raw, group):
        self.pts = pts
        self.closed, self.filled, self.stroked = closed, filled, stroked
        self.width, self.dashed, self.curved, self.gray = width, dashed, curved, gray
        self.n_raw = n_raw
        self.group = group          # index of the path object it came from
        self.x0, self.y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        self.x1, self.y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        self.kind = None

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    def __repr__(self):
        return f"<Shape {self.kind} {len(self.pts)}pts {'F' if self.filled else ''}{'S' if self.stroked else ''}" \
               f" w={self.width:.2f} [{self.x0:.1f},{self.y0:.1f} {self.x1:.1f},{self.y1:.1f}]>"


class VecPage:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.chars = []
        self.shapes = []
        self.fonts = []
        self.image_frac = 0.0       # page area covered by images
        self.invisible_chars = 0    # an OCR text layer over a scan
        self.recovered = 0          # characters the text page dropped, put back
        self.producer = self.creator = ""
        self.rotation = 0


# ----------------------------------------------------------------------------- helpers
def _mat(m):
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def _mul(m1, m2):
    """PDF matrices (a b c d e f), row-vector convention: m1 then m2."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


IDENT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def meta(doc, key):
    R = _raw()
    raw = doc.raw if hasattr(doc, "raw") else doc
    n = R.FPDF_GetMetaText(raw, key.encode(), None, 0)
    if n <= 2:
        return ""
    buf = ctypes.create_string_buffer(n)
    R.FPDF_GetMetaText(raw, key.encode(), buf, n)
    return buf.raw.decode("utf-16-le", "replace").rstrip("\x00")


def _font_name(R, font):
    n = R.FPDFFont_GetBaseFontName(font, None, 0)
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    R.FPDFFont_GetBaseFontName(font, buf, n)
    return buf.raw.rstrip(b"\x00").decode("latin-1")


def _font_data(R, font):
    n = ctypes.c_size_t(0)
    if not R.FPDFFont_GetFontData(font, None, 0, ctypes.byref(n)) or n.value == 0:
        return b""
    if n.value > 20 << 20:
        return b""
    buf = (ctypes.c_uint8 * n.value)()
    R.FPDFFont_GetFontData(font, buf, n.value, ctypes.byref(n))
    return bytes(buf)


def _font_program(data):
    """({glyph name: em box}, {code: glyph name}) of a font program (bare
    CFF, OpenType CFF, TrueType)."""
    from fontTools.pens.boundsPen import BoundsPen
    if data[:1] == b"\x01" and data[1:2] == b"\x00":          # bare CFF (FontFile3 /Type1C)
        from fontTools.cffLib import CFFFontSet
        cs = CFFFontSet()
        cs.decompile(io.BytesIO(data), None)
        top = cs[cs.fontNames[0]]
        return _cff_boxes(top, BoundsPen), _cff_codes(top)
    from fontTools.ttLib import TTFont
    tt = TTFont(io.BytesIO(data), lazy=True)
    upem = float(tt["head"].unitsPerEm) if "head" in tt else 1000.0
    boxes = {}
    if "glyf" in tt:
        glyf = tt["glyf"]
        for gn in tt.getGlyphOrder():
            try:
                g = glyf[gn]
            except Exception:  # noqa: BLE001
                continue
            if getattr(g, "numberOfContours", 0) == 0:
                continue
            if not hasattr(g, "xMin"):
                g.recalcBounds(glyf)
            boxes[gn] = (g.xMin / upem, g.yMin / upem, g.xMax / upem, g.yMax / upem)
    elif "CFF " in tt:
        top = tt["CFF "].cff[tt["CFF "].cff.fontNames[0]]
        boxes = _cff_boxes(top, BoundsPen)
    codes = {}
    try:
        cm = tt.getBestCmap() or {}
        codes = {c: n for c, n in cm.items()}
    except Exception:  # noqa: BLE001
        pass
    return boxes, codes


def _cff_boxes(top, BoundsPen):
    gs = top.CharStrings
    fm = getattr(top, "FontMatrix", None) or [0.001, 0, 0, 0.001, 0, 0]
    sx = float(fm[0]) or 0.001
    out = {}
    for gn in top.charset:
        try:
            bp = BoundsPen(gs)
            gs[gn].draw(bp)
        except Exception:  # noqa: BLE001
            continue
        if bp.bounds:
            out[gn] = tuple(v * sx for v in bp.bounds)
    return out


def _cff_codes(top):
    enc = getattr(top, "Encoding", None)
    if isinstance(enc, list):
        return {c: g for c, g in enumerate(enc) if g and g != ".notdef"}
    return {}


# ----------------------------------------------------------------------------- extraction
def _walk(R, page_raw):
    """(object handle, full matrix, depth) of every page object, inside
    form XObjects too."""
    out = []

    def rec(handles, parent, depth):
        for h in handles:
            m = R.FS_MATRIX()
            R.FPDFPageObj_GetMatrix(h, ctypes.byref(m))
            full = _mul(_mat(m), parent)
            t = R.FPDFPageObj_GetType(h)
            out.append((h, t, full, parent))
            if t == R.FPDF_PAGEOBJ_FORM and depth < 12:
                n = R.FPDFFormObj_CountObjects(h)
                rec([R.FPDFFormObj_GetObject(h, i) for i in range(max(0, n))], full, depth + 1)

    n = R.FPDFPage_CountObjects(page_raw)
    rec([R.FPDFPage_GetObject(page_raw, i) for i in range(n)], IDENT, 0)
    return out


def _gray(R, h, stroke):
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    fn = R.FPDFPageObj_GetStrokeColor if stroke else R.FPDFPageObj_GetFillColor
    if not fn(h, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)):
        return 0.0
    if a.value == 0:
        return 255.0
    return 0.299 * r.value + 0.587 * g.value + 0.114 * b.value


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0, 1, n + 1)[1:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _path_shapes(R, h, full, to_page, group):
    """Subpaths of a path object as Shapes (page points)."""
    n = R.FPDFPath_CountSegments(h)
    if n <= 0 or n > 20000:
        return []
    fm, st = ctypes.c_int(0), ctypes.c_int(0)
    R.FPDFPath_GetDrawMode(h, ctypes.byref(fm), ctypes.byref(st))
    filled, stroked = fm.value != 0, bool(st.value)
    if not filled and not stroked:
        return []
    w = ctypes.c_float(0)
    R.FPDFPageObj_GetStrokeWidth(h, ctypes.byref(w))
    a, b, c, d, e, f = full
    scale = math.sqrt(abs(a * d - b * c))
    width = float(w.value) * scale if stroked else 0.0
    dashed = stroked and R.FPDFPageObj_GetDashCount(h) > 0
    gray = _gray(R, h, stroked and not filled)
    subs, cur, closed, curved = [], [], [], []
    is_curved = False
    pending = []
    x, y = ctypes.c_float(), ctypes.c_float()
    for i in range(n):
        seg = R.FPDFPath_GetPathSegment(h, i)
        t = R.FPDFPathSegment_GetType(seg)
        R.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y))
        px, py = to_page(a * x.value + c * y.value + e, b * x.value + d * y.value + f)
        if t == 2:      # moveto
            if len(cur) >= 2:
                subs.append(np.array(cur, np.float64))
                closed.append(bool(cur_closed))
                curved.append(is_curved)
            cur, cur_closed, is_curved, pending = [(px, py)], False, False, []
        elif t == 1:    # bezier: three points per curve
            pending.append((px, py))
            if len(pending) == 3 and cur:
                pts = _bezier(np.array(cur[-1]), np.array(pending[0]), np.array(pending[1]), np.array(pending[2]))
                cur.extend(map(tuple, pts))
                pending = []
                is_curved = True
        else:           # lineto
            if not cur:
                cur = [(px, py)]
            else:
                cur.append((px, py))
        if R.FPDFPathSegment_GetClose(seg):
            cur_closed = True
    if len(cur) >= 2:
        subs.append(np.array(cur, np.float64))
        closed.append(bool(cur_closed))
        curved.append(is_curved)
    out = []
    for pts, cl, cv in zip(subs, closed, curved):
        if not cl and filled and len(pts) >= 3:
            cl = True           # a filled subpath is closed implicitly
        out.append(Shape(pts, cl, filled, stroked, width, dashed, cv, gray, len(pts), group))
    return out


def extract(page, max_chars=60000):
    """VecPage of a pypdfium2 PdfPage."""
    R = _raw()
    praw = page.raw
    l, b, r, t = page.get_cropbox() if hasattr(page, "get_cropbox") else (0.0, 0.0, *page.get_size())
    W, H = float(r - l), float(t - b)
    vp = VecPage(W, H)
    vp.rotation = int(page.get_rotation()) if hasattr(page, "get_rotation") else 0

    def to_page(x, y):
        return x - l, t - y

    # ---- paths and images
    img_area = 0.0
    text_objs = []
    for k, (h, typ, full, parent) in enumerate(_walk(R, praw)):
        if typ == R.FPDF_PAGEOBJ_PATH:
            vp.shapes.extend(s for s in _path_shapes(R, h, full, to_page, k) if s.gray < 200)
        elif typ == R.FPDF_PAGEOBJ_IMAGE:
            a, bb, c, d, e, f = full
            img_area += abs(a * d - bb * c)
        elif typ == R.FPDF_PAGEOBJ_TEXT:
            text_objs.append((h, parent))
    vp.image_frac = min(1.0, img_area / max(1.0, W * H))
    # ---- characters
    tp = R.FPDFText_LoadPage(praw)
    if not tp:
        return vp
    fonts = {}
    by_obj = {}
    try:
        n = min(R.FPDFText_CountChars(tp), max_chars)
        lft, rgt, bot, top = (ctypes.c_double() for _ in range(4))
        ox, oy = ctypes.c_double(), ctypes.c_double()
        m = R.FS_MATRIX()
        for i in range(n):
            if R.FPDFText_IsGenerated(tp, i) == 1:
                continue
            to = R.FPDFText_GetTextObject(tp, i)
            if not to:
                continue
            if R.FPDFTextObj_GetTextRenderMode(to) == 3:        # invisible: OCR layer
                vp.invisible_chars += 1
                continue
            code = R.FPDFText_GetUnicode(tp, i)
            if not R.FPDFText_GetCharBox(tp, i, ctypes.byref(lft), ctypes.byref(rgt), ctypes.byref(bot),
                                         ctypes.byref(top)):
                continue
            # a space: no ink, or a real Unicode space; a subset music
            # font's glyphs at codes 9, 10, 13 or 32 (LilyPond numbers them
            # from 0) have ink and no Unicode
            if code in (0x20, 0xA0, 0x0D, 0x0A, 0x09) and \
                    ((rgt.value - lft.value) * (top.value - bot.value) <= 1e-6 or
                     R.FPDFText_HasUnicodeMapError(tp, i) != 1):
                continue
            fh = R.FPDFTextObj_GetFont(to)
            key = ctypes.cast(fh, ctypes.c_void_p).value
            font = fonts.get(key)
            if font is None:
                font = Font(_font_name(R, fh), R.FPDFFont_GetIsEmbedded(fh), _font_data(R, fh))
                fonts[key] = font
            R.FPDFText_GetCharOrigin(tp, i, ctypes.byref(ox), ctypes.byref(oy))
            R.FPDFText_GetMatrix(tp, i, ctypes.byref(m))
            fs = R.FPDFText_GetFontSize(tp, i)
            ma, mb, mc, md = m.a * fs, m.b * fs, m.c * fs, m.d * fs
            det = ma * md - mb * mc
            size = math.sqrt(abs(det)) if det else fs
            angle = math.degrees(math.atan2(mb, ma)) if (ma or mb) else 0.0
            emb = None
            if abs(det) > 1e-9 and abs(mb) < 1e-6 * abs(ma) + 1e-9 and abs(mc) < 1e-6 * abs(md) + 1e-9:
                emb = ((lft.value - ox.value) / ma, (bot.value - oy.value) / md,
                       (rgt.value - ox.value) / ma, (top.value - oy.value) / md)
                if ma < 0:
                    emb = (emb[2], emb[1], emb[0], emb[3])
                if md < 0:
                    emb = (emb[0], emb[3], emb[2], emb[1])
            x0, y0 = to_page(lft.value, top.value)
            x1, y1 = to_page(rgt.value, bot.value)
            uni_ok = R.FPDFText_HasUnicodeMapError(tp, i) != 1
            c = Char(font, int(code), uni_ok, (x0, y0, x1, y1), to_page(ox.value, oy.value), size, angle, emb)
            vp.chars.append(c)
            by_obj.setdefault(ctypes.cast(to, ctypes.c_void_p).value, []).append(c)
    finally:
        R.FPDFText_ClosePage(tp)
    extra = recover_dropped(_text_records(R, text_objs), by_obj)
    vp.chars.extend(extra)
    vp.recovered = len(extra)
    vp.fonts = list(fonts.values())
    name_chars(vp)
    return vp


def _bounds(R, h):
    l, b, r, t = (ctypes.c_float() for _ in range(4))
    if not R.FPDFPageObj_GetBounds(h, ctypes.byref(l), ctypes.byref(b), ctypes.byref(r), ctypes.byref(t)):
        return None
    return l.value, b.value, r.value, t.value


def _text_records(R, text_objs):
    """(object key, font key, font size, bounds, parent matrix, render mode)
    of every text object, in drawing order."""
    out = []
    for h, parent in text_objs:
        fs = ctypes.c_float(0)
        R.FPDFTextObj_GetFontSize(h, ctypes.byref(fs))
        out.append((ctypes.cast(h, ctypes.c_void_p).value,
                    ctypes.cast(R.FPDFTextObj_GetFont(h), ctypes.c_void_p).value, float(fs.value), _bounds(R, h),
                    parent, R.FPDFTextObj_GetTextRenderMode(h)))
    return out


def recover_dropped(records, by_obj, look_back=8):
    """Characters PDFium's text page left out. It drops a text object that
    repeats one of the few before it (same codes, same font size) nearby,
    taking it for fake bold; with music fonts set at a large size under a
    small matrix (MuseScore) "nearby" grows to several staff spaces, and the
    second notehead of a chord in seconds or thirds, or the lower digit of a
    time signature, vanishes. Such an object is the same characters as the
    earlier object whose font, font size and box size it shares: they are
    copied, moved by the difference of the two boxes.
    records: _text_records; by_obj: {object key: [Char]} from the text page.
    Returns the new Chars."""
    out = []
    seen = []        # (font key, font size, bounds, chars)
    for key, fk, fs, bd, parent, mode in records:
        chars = by_obj.get(key)
        if chars is None and bd is not None and mode != 3:
            w, ht = bd[2] - bd[0], bd[3] - bd[1]
            for fk2, fs2, bd2, chars2 in reversed(seen[-look_back:]):
                if fk2 != fk or abs(fs2 - fs) > 1e-4 * max(1.0, fs) or not chars2 or bd2 is None:
                    continue
                if abs((bd2[2] - bd2[0]) - w) > 0.01 * max(w, 1e-3) + 1e-3 or \
                        abs((bd2[3] - bd2[1]) - ht) > 0.01 * max(ht, 1e-3) + 1e-3:
                    continue
                a, b_, c, d = parent[:4]
                dx0, dy0 = bd[0] - bd2[0], bd[3] - bd2[3]
                dx, dy = a * dx0 + c * dy0, -(b_ * dx0 + d * dy0)
                chars = [Char(c0.font, c0.code, c0.uni_ok, (c0.x0 + dx, c0.y0 + dy, c0.x1 + dx, c0.y1 + dy),
                              (c0.ox + dx, c0.oy + dy), c0.size, c0.angle, c0.emb) for c0 in chars2]
                out.extend(chars)
                break
        seen.append((fk, fs, bd, chars))
    return out


# ----------------------------------------------------------------------------- glyph identity
NAME_TOL = 0.05       # em: a glyph's box must match the font's glyph within this (sum of 4 sides)


def name_chars(vp):
    """Glyph name and class of every character: SMuFL code points when the
    PDF keeps them; otherwise the font program's glyph whose box matches
    (all the instances of a code vote together); then glyphmaps.resolve."""
    groups = {}
    for c in vp.chars:
        groups.setdefault((id(c.font), c.code), []).append(c)
    for (fid, code), cs in groups.items():
        font = cs[0].font
        uni_ok = sum(c.uni_ok for c in cs) * 2 >= len(cs)
        name = None
        direct = glyphmaps.resolve(code, uni_ok, None, font.name)
        if direct is None and font.data and font.embedded:
            font.parse()
            name = font.code_names.get(code) if not uni_ok else None
            boxes = [c.emb for c in cs if c.emb is not None]
            if font.boxes and boxes:
                eb = np.median(np.array(boxes), axis=0)
                best, d1, d2 = None, 9.0, 9.0
                for gn, bb in font.boxes.items():
                    dist = abs(bb[0] - eb[0]) + abs(bb[1] - eb[1]) + abs(bb[2] - eb[2]) + abs(bb[3] - eb[3])
                    if dist < d1:
                        best, d1, d2 = gn, dist, d1
                    elif dist < d2:
                        d2 = dist
                if best is not None and d1 <= NAME_TOL and (d1 < 0.6 * d2 or d2 - d1 > 0.01):
                    name = best
                elif name is not None and name in font.boxes:
                    bb = font.boxes[name]
                    if abs(bb[0] - eb[0]) + abs(bb[1] - eb[1]) + abs(bb[2] - eb[2]) + abs(bb[3] - eb[3]) > 2 * NAME_TOL:
                        name = None
        hit = direct if direct is not None else glyphmaps.resolve(code, uni_ok, name, font.name)
        for c in cs:
            c.name = name
            if hit is not None:
                c.cls, c.role = hit
    # a font is a music font when most of its characters are music symbols;
    # digits and the letters of dynamics count only in a known music font
    # (in Century Schoolbook they are measure numbers and words)
    per = {}
    for c in vp.chars:
        k = per.setdefault(id(c.font), [c.font, 0, 0])
        k[1] += 1
        ambiguous = c.cls is None and c.role is not None and c.role[0] in ("digit", "dyn", "punct")
        k[2] += (c.cls is not None or c.role is not None) and not ambiguous
    for font, n, music in per.values():
        known = glyphmaps.is_music_family(font.name)
        font.music = known or music >= max(1, 0.5 * n)
    for c in vp.chars:
        if not c.font.music and c.role is not None and c.role[0] in ("digit", "dyn", "punct"):
            c.role = None            # letters and digits of a text font are text
        if c.font.music and c.cls is None and c.role is None:
            c.role = ("unknown",)
