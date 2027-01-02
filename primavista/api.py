"""The Python API: read pictures of printed music into a Score.

    import primavista

    score = primavista.read("page.png")             # an image, a PDF, several pages,
                                                    # bytes or an image array
    print(len(score.bars), "bars,", len(score.doubtful_bars()), "to check")
    score.save("piece.mxl")                         # .musicxml .mxl .mid .json
    xml = score.to_musicxml(doubt="color")          # doubtful bars in red

    for src, got in primavista.read_many(["a.pdf", "b.png"], workers=2):
        ...                                         # a Score, or the exception that stopped it

A Score holds its systems (one line of music each), their bars and notes,
each bar's confidence, the warnings of the run (a page with no music, a
system that could not be read and stands as a placeholder bar), the model
that read it and the time it took. Nothing is written to disk unless asked
(the work files live in a temporary folder that is removed)."""
from __future__ import annotations

import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterable, Sequence, Union

import numpy as np

from . import __version__
from .export import doubt as _doubt

Source = Union[str, os.PathLike, bytes, bytearray, memoryview, np.ndarray, Any]
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
DOCTYPE = ('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">')
_MAGIC = ((b"%PDF", ".pdf"), (b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"II*\x00", ".tif"),
          (b"MM\x00*", ".tif"), (b"BM", ".bmp"), (b"RIFF", ".webp"))


PDF_MODES = ("auto", "vector", "raster")

class ReadError(ValueError):
    """Nothing could be read: no music found, or no system could be read."""


@dataclass(frozen=True)
class Note:
    """One notehead. onset and duration are in quarter notes from the start
    of its bar; conf is how sure the reader is of the note (detection and
    rhythm), pitch_conf of its pitch."""
    midi: int
    staff: int
    voice: int
    onset: Fraction
    duration: Fraction
    conf: float
    pitch_conf: float
    grace: bool = False
    tied: bool = False          # continues the same pitch tied from before (not struck again)

    @property
    def name(self) -> str:
        """Pitch name with octave, e.g. "C#4" (spelled with sharps or flats
        by pitch class only; the MusicXML has the spelling the page shows)."""
        return f"{NAMES[self.midi % 12]}{self.midi // 12 - 1}"


@dataclass(frozen=True)
class Bar:
    """One bar (one <measure> of the MusicXML). index: 1-based position in
    the score; number: the MusicXML measure number ("0" for a pickup); id:
    the MusicXML measure id; system: 1-based system index; x0, x1: the bar's
    left and right edge in the system's image (px)."""
    index: int
    number: str
    id: str
    system: int
    page: str
    conf: float
    status: str
    length: Fraction | None
    notes: tuple[Note, ...] = ()
    placeholder: bool = False
    x0: float = 0.0
    x1: float = 0.0

    def doubtful(self, below: float = _doubt.DEFAULT_BELOW) -> bool:
        return self.placeholder or self.conf < below


@dataclass
class System:
    """One system (line of music). read: False when it could not be read and
    a placeholder bar stands in its place (error says why). box: its crop on
    the prepared page (y0, y1, x0, x1, in that page's pixels), if known."""
    index: int
    page: str
    staves: int
    read: bool
    error: str | None = None
    bars: list[Bar] = field(default_factory=list)
    box: tuple | None = None


@dataclass
class Score:
    """A reading. Build it with read(); see the module docstring."""
    systems: list[System]
    warnings: list[str]
    pages: list[dict]
    model: dict
    timing: dict
    source: list[str]
    doubt_below: float = _doubt.DEFAULT_BELOW
    version: str = __version__
    musicxml_text: str = field(default="", repr=False)

    # ---------------------------------------------------------------- content
    @property
    def bars(self) -> list[Bar]:
        return [b for s in self.systems for b in s.bars]

    @property
    def notes(self) -> list[Note]:
        return [n for b in self.bars for n in b.notes]

    @property
    def ok(self) -> bool:
        """Every system read and every page had music (what --strict asks)."""
        return not self.warnings

    def doubtful_bars(self, below: float | None = None) -> list[Bar]:
        """The bars to check: confidence under `below` (default
        doubt_below) and the placeholders of systems not read."""
        t = self.doubt_below if below is None else below
        return [b for b in self.bars if b.doubtful(t)]

    # ---------------------------------------------------------------- outputs
    def _root(self, doubt="off", below=None):
        root = ET.fromstring(self.musicxml_text.encode("utf-8"))
        t = self.doubt_below if below is None else below
        bad = [b.index - 1 for b in self.bars if b.doubtful(t)]
        _doubt.mark(root, bad if len(self.bars) == _n_measures(root) else [], doubt)
        if below is not None and below != self.doubt_below:
            _doubt.stamp(root, self.version, self.model, [b.number for b in self.bars if b.doubtful(t)], t)
        return root

    def to_musicxml(self, doubt: str = "off", below: float | None = None) -> str:
        """The score as MusicXML 4.0 text. doubt: "off", "color" (notes of
        doubtful bars in red) or "words" (a red "?" above them)."""
        if doubt == "off" and below is None:
            return self.musicxml_text
        return _serialize(self._root(doubt, below))

    def to_mxl(self, doubt: str = "off", below: float | None = None) -> bytes:
        """Compressed MusicXML (.mxl) bytes."""
        from .export import to_mxl
        return to_mxl(self.to_musicxml(doubt, below))

    def to_midi(self, tempo: float | None = None) -> bytes:
        """A MIDI file (one track per staff; tempo in quarters a minute,
        default the score's or 120)."""
        from .export import to_midi
        return to_midi(self.musicxml_text, tempo=tempo)

    def report(self, below: float | None = None) -> dict:
        """A JSON-ready summary: pages, systems, every bar with its
        confidence and MusicXML number and id, the doubtful bars, warnings,
        model, timing."""
        t = self.doubt_below if below is None else below
        bars = [{"index": b.index, "number": b.number, "id": b.id, "system": b.system, "page": b.page,
                 "conf": round(b.conf, 3), "status": b.status, "doubtful": b.doubtful(t),
                 "placeholder": b.placeholder, "notes": len(b.notes),
                 "x0": round(b.x0, 1), "x1": round(b.x1, 1)} for b in self.bars]
        systems = []
        for s in self.systems:
            d = {"index": s.index, "page": s.page, "staves": s.staves, "read": s.read,
                 "bars": [s.bars[0].index, s.bars[-1].index] if s.bars else []}
            if s.error:
                d["error"] = s.error
            if s.box:
                d["box"] = list(s.box)
            systems.append(d)
        failures = [{"system": s.index, "page": s.page, "error": s.error} for s in self.systems if not s.read]
        return {"schema": "primavista.report/1", "version": self.version, "model": self.model,
                "source": self.source, "ok": self.ok, "warnings": self.warnings, "pages": self.pages,
                "systems": systems, "failures": failures, "doubt_below": t,
                "doubtful": [{k: x[k] for k in ("index", "number", "id", "system", "page", "conf")}
                             for x in bars if x["doubtful"]],
                "bars": bars, "timing": self.timing}

    def to_json(self, below: float | None = None) -> str:
        return json.dumps(self.report(below), indent=1)

    def save(self, path: str | os.PathLike, doubt: str = "off", below: float | None = None) -> str:
        """Write the score; the format follows the extension (.musicxml,
        .xml, .mxl, .mid, .midi, .json)."""
        from .export import format_of
        fmt = format_of(path)
        if fmt == "musicxml":
            data = self.to_musicxml(doubt, below).encode("utf-8")
        elif fmt == "mxl":
            data = self.to_mxl(doubt, below)
        elif fmt == "midi":
            data = self.to_midi()
        else:
            data = self.to_json(below).encode("utf-8")
        tmp = str(path) + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return str(path)


# ============================================================================ reading
def _n_measures(root):
    part = root.find("part")
    return len(part.findall("measure")) if part is not None else 0


def _serialize(root):
    ET.indent(root)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + DOCTYPE + "\n"
            + ET.tostring(root, encoding="unicode"))


def _suffix_of(data: bytes):
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            if ext == ".webp" and data[8:12] != b"WEBP":
                continue
            return ext
    raise ValueError("unknown file type (expected a PDF or a PNG, JPEG, TIFF, BMP or WebP image)")


def _to_files(source, tmp) -> tuple[list[str], list[str]]:
    """Inputs -> (file paths to read, names for the report)."""
    items = list(source) if isinstance(source, (list, tuple)) else [source]
    if not items:
        raise ValueError("nothing to read")
    paths, names = [], []
    for k, it in enumerate(items):
        if isinstance(it, (str, os.PathLike)):
            p = os.fspath(it)
            paths.append(p)
            names.append(os.path.basename(p))
            continue
        if hasattr(it, "read") and not isinstance(it, np.ndarray):
            it = it.read()
        if isinstance(it, (bytes, bytearray, memoryview)):
            data = bytes(it)
            name = f"input{k + 1}{_suffix_of(data)}"
        else:
            import cv2
            a = np.asarray(it)
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 255).astype(np.uint8)
            if a.ndim == 3 and a.shape[2] == 3 and not isinstance(it, np.ndarray):
                a = a[:, :, ::-1]                       # a PIL image is RGB; OpenCV writes BGR
            if a.ndim not in (2, 3) or a.size == 0:
                raise ValueError(f"input {k + 1}: not an image array (shape {a.shape})")
            ok, buf = cv2.imencode(".png", np.ascontiguousarray(a))
            if not ok:
                raise ValueError(f"input {k + 1}: could not encode the image")
            data, name = buf.tobytes(), f"image{k + 1}.png"
        p = os.path.join(tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        paths.append(p)
        names.append(name)
    return paths, names


def _fraction(s):
    if s is None:
        return None
    try:
        return Fraction(str(s))
    except (ValueError, ZeroDivisionError):
        return None


def _notes(m):
    return tuple(Note(midi=int(n["midi"]), staff=int(n.get("staff", 1)), voice=int(n.get("voice", 1)),
                      onset=_fraction(n.get("onset")) or Fraction(0), duration=_fraction(n.get("dur")) or Fraction(0),
                      conf=float(n.get("conf", 1.0)), pitch_conf=float(n.get("pconf", 1.0)),
                      grace=bool(n.get("grace")), tied=n.get("tie") == "stop")
                 for n in m.get("notes") or [])


def _build(rep, work, xml_text, model, timing, names, below, log):
    """Score from the run report, the per-system .reader.json files and the
    joined MusicXML."""
    root = ET.fromstring(xml_text.encode("utf-8"))
    part = root.find("part")
    measures = part.findall("measure") if part is not None else []
    _doubt.measure_ids(root)
    systems, k = [], 0
    for s in rep.get("systems", []):
        stem = os.path.splitext(s["image"])[0]
        try:
            with open(os.path.join(work, stem + ".reader.json"), encoding="utf-8") as f:
                js = json.load(f)
        except OSError:
            js = {"measures": []}
        sy = System(index=s["index"], page=s["page"], staves=s.get("staves") or js.get("n_staves") or 0,
                    read=bool(s.get("read", True)), error=s.get("error"),
                    box=tuple(s["box"]) if s.get("box") else None)
        for m in js.get("measures", []):
            el = measures[k] if k < len(measures) else None
            sy.bars.append(Bar(index=k + 1, number=el.get("number") if el is not None else str(k + 1),
                               id=el.get("id") if el is not None else "", system=sy.index, page=sy.page,
                               conf=_doubt.bar_confidence(m) if sy.read else 0.0,
                               status=m.get("status") or "", length=_fraction(m.get("length")),
                               notes=_notes(m) if sy.read else (), placeholder=not sy.read,
                               x0=float(m.get("x0") or 0), x1=float(m.get("x1") or 0)))
            k += 1
        for key, v in (js.get("timing") or {}).items():
            timing[key] = timing.get(key, 0.0) + float(v)
        systems.append(sy)
    warnings = []
    from .cli import _warnings
    warnings.extend(_warnings(rep, rep.get("staves_hint")))
    if k != len(measures):
        warnings.append(f"the score has {len(measures)} bars but the systems report {k}: "
                        "bar confidences are not marked in the MusicXML")
        if log:
            log("primavista: " + warnings[-1])
    score = Score(systems=systems, warnings=warnings, pages=rep.get("pages", []), model=model,
                  timing=timing, source=names, doubt_below=below)
    numbers = [b.number for b in score.doubtful_bars()] if k == len(measures) else []
    _doubt.stamp(root, __version__, model, numbers, below)
    score.musicxml_text = _serialize(root)
    return score


def read(source: Source | Sequence[Source], *, staves: int | None = None, title: str | None = None,
         backend: str | None = None, model: str | None = None, doubt_below: float = _doubt.DEFAULT_BELOW,
         pdf_mode: str = "auto", keep: str | None = None, log: Callable[[str], Any] | None = None,
         report: dict | None = None, split_partial_ties: bool = False) -> Score:
    """Read printed music into a Score.

    source: a file path (image: png, jpg, tif, bmp, webp; or a PDF), bytes of
        such a file, an image array (grayscale or BGR, uint8), a PIL image,
        a binary file object, or a list of these: the pages of one piece,
        in order.
    staves: staves per system, a hint (default: found on the page).
    title: the work title written into the MusicXML.
    backend: "auto" (default), "onnx" or "torch" (see primavista.backends);
        model: a model file to use instead of the shipped one.
    doubt_below: a bar whose confidence is under this is doubtful.
    pdf_mode: how a born-digital PDF page is read: "auto" (from its vectors
        when they name its symbols, else from pixels), "vector" (from its
        vectors whenever it has vector staves) or "raster" (always pixels).
    keep: a folder that also gets each system's image and reading.
    log: called with progress lines (default: silent).
    report: a dict that gets the run's raw report, even when reading fails.
    split_partial_ties: write a tie that is not a whole chord tied to the
        same chord as separate notes in voices of their own (for readers
        that join ties chord by chord, such as music21's stripTies); by
        default the tie is written on the tied notes of the chord.

    Raises ReadError when no music is found or no system can be read,
    ValueError for an input that is not an image or PDF, and MemoryError
    (reader.OutOfMemory) when the machine ran out of memory while reading,
    also after reading the system again."""
    from . import cli, reader
    if pdf_mode not in PDF_MODES:
        raise ValueError(f"pdf_mode {pdf_mode!r}: use one of {', '.join(PDF_MODES)}")
    say = log or (lambda *_: None)
    t0 = time.perf_counter()
    m = reader.load_model(path=model, log=say, backend=backend)
    from . import backends
    info = backends.describe(m)
    rep = report if report is not None else {}
    with tempfile.TemporaryDirectory(prefix="primavista-api-") as tmp:
        paths, names = _to_files(source, tmp)
        work = keep or os.path.join(tmp, "work")
        out = os.path.join(tmp, "score.musicxml")
        try:
            cli.read_files(paths, out, staves, title, log=say, keep=work, report=rep, model=m, pdf_mode=pdf_mode,
                           split_partial_ties=split_partial_ties)
        except ValueError as e:
            if isinstance(e, ReadError) or not str(e).startswith(("no music", "no system")):
                raise
            raise ReadError(str(e)) from None
        with open(out, encoding="utf-8") as f:
            xml_text = f.read()
        rep["staves_hint"] = staves
        timing = {"total": 0.0}
        score = _build(rep, work, xml_text, info, timing, names, doubt_below, log)
        rep.pop("staves_hint", None)
    timing["total"] = time.perf_counter() - t0
    score.timing = {k: round(v, 4) for k, v in timing.items()}
    return score


# ============================================================================ many
def _init_worker(threads):
    if threads:
        os.environ["PRIMAVISTA_THREADS"] = str(threads)
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))


def _read_one(job):
    source, options = job
    try:
        return read(source, **options)
    except Exception as e:  # noqa: BLE001  (returned to the caller, in order)
        return e


def read_many(sources: Iterable[Source | Sequence[Source]], *, workers: int | None = None,
              threads: int | None = None, **options) -> list[tuple[Any, Score | Exception]]:
    """Read many pieces in parallel worker processes, each source (a file,
    or a list of pages) one Score. Returns [(source, Score or the exception
    that stopped it)] in the order given. workers: processes (default: as
    many as fit with `threads` threads each, at most 4); threads: network
    threads per worker. Other options as read()."""
    sources = list(sources)
    n_cpu = os.cpu_count() or 2
    if workers is None:
        workers = max(1, min(4, len(sources), n_cpu // max(1, threads or 2)))
    if threads is None:
        threads = max(1, min(4, n_cpu // max(1, workers)))
    if workers <= 1 or len(sources) <= 1:
        _init_worker(threads if workers > 1 else None)
        return [(s, _read_one((s, options))) for s in sources]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(threads,)) as ex:
        got = list(ex.map(_read_one, [(s, options) for s in sources]))
    return list(zip(sources, got))
