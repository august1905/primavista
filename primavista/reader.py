"""Chunk images (one system of music each) -> MusicXML.

    from primavista import reader
    paths = reader.read_images(images, out_dir, state={})
    # -> {image: [out_dir/<stem>.musicxml]}   ([] for a chunk that failed)

Per chunk: staff.find_staves (exact staff geometry) -> net.infer (ReaderNet
glyphs + line masks) -> assemble (barlines, clefs, keys, chords, beams,
ties, tuplets, voices ...) -> rhythm.solve per measure (onsets, durations,
confidence, alternatives) -> musicxml.write. Next to each MusicXML,
<stem>.reader.json holds the per-measure confidence, per-note confidence
and up to 3 alternative readings of uncertain measures with their costs.
Per note: conf = min(head detection score, the event's rhythm confidence);
pconf = how likely the PITCH is right (calibrated on degraded scans and
video frames: see assemble.pitch_conf).

`state` (a dict, updated in place) carries what a system does not reprint
from one chunk to the next when chunks are given in order: time signature,
key, clefs, ties and ottava lines running into the next system, an open
volta. Pass the same dict for every call of one piece (or None: each call
then starts fresh but still carries state across its own images).
"""
from __future__ import annotations

import json
import os
import threading
import time
from fractions import Fraction as F

import numpy as np

from . import assemble as _assemble
from . import backends as _backends
from . import detections as _dets
from . import musicxml as _mx
from . import staff as _staff
from .model import Event, Measure, SystemResult

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "reader.safetensors")

_model = None
_model_path = None
_lock = threading.Lock()


class ReaderUnavailable(RuntimeError):
    """The model file is missing."""


def model_path():
    """The model to use: $PRIMAVISTA_MODEL, else the shipped one (or None)."""
    return _backends.default_model()


def load_model(path=None, log=print, backend=None):
    """Load (once) and return the ReaderNet, on ONNX Runtime or PyTorch
    (backends.load; backend None: $PRIMAVISTA_BACKEND, else auto)."""
    global _model, _model_path
    path = path or model_path()
    if path is None:
        raise ReaderUnavailable("no model file (primavista/models/reader.safetensors)")
    key = (path, _backends.choice(backend))
    with _lock:
        if _model is None or _model_path != key:
            t = time.perf_counter()
            _model = _backends.load(path, backend)
            _model_path = key
            log(f"reader: model {os.path.basename(_model.path)} ({_model.backend}) loaded in "
                f"{time.perf_counter() - t:.1f}s")
    return _model


# ----------------------------------------------------------------------------- one chunk
def read_detections(dets, state=None, system=None):
    """Assemble + solve one system from Detections. Returns (SystemResult,
    new state, assembler)."""
    return _assemble.assemble(dets, state=state, system=system)


def _from_page(gray, system, expect, log=None):
    """The staves the page step found in this chunk (expect: {"n_staves",
    "rows": [(top, interline, x0, x1)] in chunk pixels}) as a prior: a staff
    the page saw that the chunk's own search missed is put back where the
    page saw it. A chunk finding more staves than the page keeps them (the
    page may have missed a faint one); the difference is logged."""
    rows = (expect or {}).get("rows") or []
    if not rows:
        return system
    H, W = gray.shape[:2]
    il = system.interline if system.staves else float(np.median([r[1] for r in rows]))
    have = list(system.staves)
    added = []
    for top, S, x0, x1 in rows:
        if any(abs(st.top - top) < 2 * S for st in have):
            continue
        added.append(_staff._synthetic(top, S, max(0, int(x0)), min(W - 1, int(x1)), W))
    if added:
        if log:
            log(f"staves from the page: {len(have)} found here, {len(added)} put back where the page saw them")
        staves = sorted(have + added, key=lambda st: st.top)
        for k, st in enumerate(staves):
            st.index = k
        return _staff.System(staves, W, H, il)
    if len(have) != len(rows) and log:
        log(f"staves: {len(have)} found here, the page saw {len(rows)}")
    return system


def detect(gray, model, log=None, expect=None):
    """One chunk image (uint8 gray) -> (Detections, staff.System, timing):
    the staves, the network's glyphs and masks (staves the measurement
    missed rescued from them). expect: what the page step saw in this chunk
    ({"n_staves", "rows"}, see _from_page)."""
    tm = {}
    t = time.perf_counter()
    system = _staff.find_staves(gray)
    tm["staff"] = time.perf_counter() - t
    t = time.perf_counter()
    il = system.interline if system.staves else _staff.CANON_S
    out = _backends.infer(model, gray, interline=il)
    tm["net"] = time.perf_counter() - t
    # staff lines too faint or broken to measure: the network's clefs and
    # its staff-line mask find them (staff.rescue)
    found = _staff.rescue(gray, system, out["objects"], out["masks"].get("staff_line"))
    if found is not system:
        if log:
            log(f"staves rescued: {len(system.staves)} -> {len(found.staves)}")
        if found.staves and abs(found.interline - il) > 0.05 * il:
            out = _backends.infer(model, gray, interline=found.interline)
        system = found
    if expect:
        system = _from_page(gray, system, expect, log)
    if not system.staves:
        raise ValueError("no staff found")
    dets = _dets.from_net(out, gray)
    dets.interline = system.interline
    return dets, system, tm


def read_array(gray, model, state=None, log=None, expect=None, assembler=None):
    """One chunk image (uint8 gray) -> (SystemResult, new state, timing).
    expect: what the page step saw in this chunk ({"n_staves", "rows"}, see
    _from_page). assembler: a list to append the Assembler to (its links and
    the bars' solver input, for diagnostics)."""
    dets, system, tm = detect(gray, model, log, expect)
    t = time.perf_counter()
    res, st, a = _assemble.assemble(dets, state=state, system=system)
    tm["assemble"] = time.perf_counter() - t
    if assembler is not None:
        assembler.append(a)
    return res, st, tm


def _notes(m):
    """The notes of a solved measure, as the .reader.json lists them ("tie":
    "stop" on a note that continues a tie: it is not struck again)."""
    notes = []
    for e in m.events:
        for n in (e.notes if e.kind == "chord" else []):
            x = {"midi": n.midi, "staff": n.staff, "voice": e.voice, "onset": str(F(e.onset or 0)),
                 "dur": str(F(e.dur or 0)), "conf": round(float(min(n.conf, e.conf)), 3),
                 "pconf": round(float(n.pconf), 3)}
            if n.tie_stop:
                x["tie"] = "stop"
            notes.append(x)
        for g in e.graces:
            for n in g.notes:
                notes.append({"midi": n.midi, "staff": n.staff, "voice": e.voice, "onset": str(F(e.onset or 0)),
                              "dur": "0", "grace": True, "conf": round(float(n.conf), 3),
                              "pconf": round(float(n.pconf), 3)})
    return notes


def report(res, timing=None, source=None, readings=None):
    """The .reader.json content of a solved system. readings: {bar index:
    [(k, file name, measure read the k-th other way)]} (see write_outputs):
    listed per bar as "readings" with their notes, for a
    caller to choose from."""
    ms = []
    for i, m in enumerate(res.measures):
        ms.append({"index": i, "x0": round(m.x0, 1), "x1": round(m.x1, 1),
                   "length": str(m.length) if m.length is not None else None,
                   "nominal": str(m.nominal) if m.nominal is not None else None,
                   "pickup": m.pickup, "conf": round(float(m.conf), 3), "cost": round(float(m.cost), 3),
                   "status": m.status, "notes": _notes(m),
                   "alternatives": m.alternatives if m.conf < 0.95 else [],
                   "readings": [{"k": k, "file": f, "length": str(r.length), "cost": round(float(r.cost), 3),
                                 "status": r.status, "notes": _notes(r)}
                                for k, f, r in (readings or {}).get(i, [])]})
    return {"schema": 1, "source": source, "n_staves": res.n_staves, "interline": round(res.interline, 3),
            "clefs": [list(c) for c in res.clefs], "key": res.key,
            "time": list(res.time) if res.time else None, "measures": ms, "log": res.log,
            "texts": [{"kind": t.kind, "text": t.text, "box": [round(float(v), 1) for v in t.box],
                       "conf": round(float(t.conf), 3), "staff": t.staff} for t in getattr(res, "texts", [])],
            "bar_numbers": getattr(res, "bar_numbers", []),
            "timing": {k: round(v, 4) for k, v in (timing or {}).items()}}


def write_outputs(res, out_dir, stem, timing=None, source=None):
    """<stem>.musicxml (the reading), <stem>.reader.json and, for the bars
    with readings that sound different (Measure.readings),
    <stem>.alt<k>.musicxml: the system with each such bar read its k-th
    other way (k = 1..3)."""
    xml = os.path.join(out_dir, stem + ".musicxml")
    _mx.write(res, xml)
    readings = {}
    for k in range(1, _assemble.N_READINGS + 1):
        got = _assemble.reading_result(res, k)
        if got is None:
            break
        alt, bars = got
        name = f"{stem}.alt{k}.musicxml"
        _mx.write(alt, os.path.join(out_dir, name))
        for i in bars:
            readings.setdefault(i, []).append((k, name, alt.measures[i]))
    with open(os.path.join(out_dir, stem + ".reader.json"), "w", encoding="utf-8") as f:
        json.dump(report(res, timing, source, readings), f, indent=1, default=str)
    return xml


def _state_copy(st):
    return json.loads(json.dumps(st or {}, default=list))


# what a system carries into the next one that a system read wrong or not at
# all cannot hand on: a tie, slur, octave line or volta bracket running on
# from it (the next system's own marks start afresh)
_SPANNERS = ("ties", "slurs", "ottava", "ending")


def after_failure(state):
    """The reader state for the system after one that could not be read:
    the key, meter and clefs in force before it are kept (the best guess:
    a system reprints its clefs and key anyway), anything running on from
    it is dropped."""
    st = dict(state or {})
    for k in _SPANNERS:
        st.pop(k, None)
    return st


def placeholder(state, n_staves, reason, bars=1):
    """A system standing for one that could not be read: `bars` bars of
    rest on every staff, in the key, meter and clefs in force, the first
    marked with `reason` (written as words above it)."""
    st = state or {}
    tm = tuple(st["time"]) if st.get("time") else (4, 4)
    length = F(tm[0] * 4, tm[1])
    clefs = [tuple(c) if c else None for c in (st.get("clefs") or [])]
    clefs = (clefs + [None] * n_staves)[:n_staves]
    clefs = [c or (("G", 2, 0) if s == 0 else ("F", 4, 0)) for s, c in enumerate(clefs)]
    res = SystemResult(n_staves=n_staves, clefs=clefs, key=st.get("fifths"),
                       time=tm if st.get("time") else None, time_symbol=st.get("time_symbol"),
                       log=[f"not read: {reason}"])
    for b in range(max(1, bars)):
        m = Measure(x0=100.0 * b, x1=100.0 * (b + 1), length=length, nominal=length, cur_time=tm, conf=0.0,
                    status="not read", placeholder=reason if b == 0 else None)
        for s in range(1, n_staves + 1):
            m.events.append(Event(kind="rest", staff=s, measure_rest=True, voice=1 + 4 * (s - 1),
                                  onset=F(0), dur=length, x=50.0 + 100.0 * b))
        res.measures.append(m)
    return res


# ----------------------------------------------------------------------------- many chunks
def read_images(images, out_dir, log=print, check=None, progress=None, state=None, model=None,
                failures=None, placeholders=False, expect=None, readers=None):
    """Read chunk images into MusicXML. Returns {image: [xml path]} ([] for a
    chunk that could not be read). check() is called between chunks (it may
    raise to cancel); progress(fraction, detail) after each chunk.

    A chunk that cannot be read is never lost silently: it is logged, listed
    in `failures` (a list, if given: {"image", "index", "error"}) and, with
    placeholders=True, written as a placeholder system (one bar of rest per
    staff saying it was not read) in its place. expect: per image, what the
    page step saw in it ({"n_staves", "rows"}, a prior for its staff search
    and the placeholder's staff count). The state
    the next chunk starts from keeps the key, meter and clefs but nothing
    running on from the lost chunk (after_failure). readers: per image, None
    or an object whose read(state, model, log) reads the chunk another way
    (vector_pdf.SystemCrop: a PDF's vectors) and whose needs_model says if
    it uses the network."""
    os.makedirs(out_dir, exist_ok=True)
    readers = readers or [None] * len(images)
    if model is not None or any(r is None or r.needs_model for r in readers):
        m = model if model is not None else load_model(log=log)
    else:
        m = None
    st = state if state is not None else {}
    out = {}
    n = len(images)
    t_all = time.perf_counter()
    for k, path in enumerate(images):
        if check:
            check()
        stem = os.path.splitext(os.path.basename(path))[0]
        t0 = time.perf_counter()
        try:
            gray = _dets.read_gray(path)
            if gray is None:
                raise ValueError("cannot read the image")
            if readers[k] is not None:
                res, new_st, tm = readers[k].read(state=_state_copy(st), model=m, log=log)
            else:
                res, new_st, tm = read_array(gray, m, state=_state_copy(st), log=log,
                                             expect=expect[k] if expect else None)
            t = time.perf_counter()
            xml = write_outputs(res, out_dir, stem, tm, source=os.path.basename(path))
            tm["write"] = time.perf_counter() - t
            st.clear()
            st.update(new_st)
            out[path] = [xml]
            unsure = sum(1 for mm in res.measures if mm.conf < 0.5)
            log(f"reader: {stem}: {len(res.measures)} bars"
                + (f", {unsure} unsure" if unsure else "")
                + f" ({(time.perf_counter() - t0) * 1000:.0f} ms: staff {tm['staff'] * 1000:.0f}, net "
                  f"{tm['net'] * 1000:.0f}, assembly {tm['assemble'] * 1000:.0f})")
        except Exception as e:     # one bad chunk never stops the others
            if type(e).__name__ in ("Cancelled", "KeyboardInterrupt"):
                raise
            why = f"{type(e).__name__}: {e}"
            log(f"reader: {stem} failed: {why}")
            if failures is not None:
                failures.append({"image": os.path.basename(path), "index": k, "error": why})
            out[path] = []
            if placeholders:
                n_st = ((expect[k] if expect else None) or {}).get("n_staves") or len(st.get("clefs") or []) or 2
                ph = placeholder(st, n_st, f"system {k + 1} not read ({why})")
                xml = os.path.join(out_dir, stem + ".musicxml")
                _mx.write(ph, xml)
                with open(os.path.join(out_dir, stem + ".reader.json"), "w", encoding="utf-8") as f:
                    json.dump(dict(report(ph, source=os.path.basename(path)), failed=why), f, indent=1,
                              default=str)
                out[path] = [xml]
            fresh = after_failure(st)
            st.clear()
            st.update(fresh)
        if progress:
            try:
                progress((k + 1) / max(1, n), stem)
            except Exception:
                pass
    if n > 1:
        log(f"reader: {n} chunks in {time.perf_counter() - t_all:.1f}s")
    return out
