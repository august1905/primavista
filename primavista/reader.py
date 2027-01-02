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

import gc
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


class OutOfMemory(MemoryError):
    """The machine ran out of memory while reading (not something in the
    image: read it again with more memory free)."""


OOM_RETRIES = 2     # a chunk that ran out of memory is read again this many times, memory freed first
OOM_WAIT = 2.0      # seconds before the first of them (doubled for the next)
_OOM_WORDS = ("insufficient memory", "failed to allocate", "bad allocation", "bad_alloc", "out of memory",
              "cannot allocate memory")


def out_of_memory(e):
    """Whether an exception is running out of memory, whichever library
    raised it: MemoryError (Python, NumPy), OpenCV's cv2.error ("Insufficient
    memory", "Failed to allocate"), ONNX Runtime ("bad allocation", "Failed to
    allocate memory"), PyTorch ("out of memory")."""
    if isinstance(e, MemoryError):
        return True
    if isinstance(e, (ValueError, TypeError, KeyError, IndexError, OSError)):
        return False
    msg = str(e).lower()
    return any(w in msg for w in _OOM_WORDS)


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


# Tuplet numbers the network is unsure of (scores from WEAK_TUPLET up to
# its threshold) are kept apart, in Detections.weak: the assembler takes one
# only where the text reader reads the same number there surely
# (assemble._weak_numbers). The other glyphs are the same as without them.
WEAK_TUPLET = float(os.environ.get("PRIMAVISTA_WEAK_TUPLET") or 0.12)
# Black and half noteheads likewise from WEAK_HEAD: the assembler takes one
# only at the free end of a stem that has no head (assemble.
# _weak_heads_on_bare_stems). On real scans the net scores heads lower than
# on the rendered pages its thresholds were set on.
WEAK_HEAD = float(os.environ.get("PRIMAVISTA_WEAK_HEAD") or 0.35)
WEAK_HEADS = ("notehead_black", "notehead_half")


def _weak_floor(name):
    """The score from which a glyph of class name is kept apart as weak
    (0: never)."""
    if name.startswith("tuplet_") and name != "tuplet_bracket":
        return WEAK_TUPLET
    return WEAK_HEAD if name in WEAK_HEADS else 0.0


def _weak_class(name):
    return _weak_floor(name) > 0


def _look_thresholds(model):
    """The model's class thresholds with the tuplet numbers' lowered to
    WEAK_TUPLET and the heads' to WEAK_HEAD (None: the model's own; both 0
    turn this off)."""
    meta = getattr(model, "meta", None) or {}
    names, thr = meta.get("class_names"), meta.get("thresholds")
    if (not WEAK_TUPLET and not WEAK_HEAD) or not names or not isinstance(thr, (list, tuple)) or len(thr) != len(names):
        return None
    return [min(float(t), _weak_floor(n)) if _weak_class(n) else float(t) for n, t in zip(names, thr)]


def _split_weak(dets, model):
    """Move the tuplet numbers and heads below the model's own threshold to
    dets.weak."""
    meta = getattr(model, "meta", None) or {}
    thr = dict(zip(meta.get("class_names") or [], meta.get("thresholds") or []))
    keep, weak = [], []
    for g in dets.glyphs:
        (weak if _weak_class(g.cls) and g.score < thr.get(g.cls, 0.0) else keep).append(g)
    dets.glyphs, dets.weak = keep, weak
    return dets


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
    look = _look_thresholds(model)
    out = _backends.infer(model, gray, interline=il, thresholds=look)
    tm["net"] = time.perf_counter() - t
    # staff lines too faint or broken to measure: the network's clefs and
    # its staff-line mask find them (staff.rescue)
    found = _staff.rescue(gray, system, out["objects"], out["masks"].get("staff_line"))
    if found is not system:
        if log:
            log(f"staves rescued: {len(system.staves)} -> {len(found.staves)}")
        if found.staves and abs(found.interline - il) > 0.05 * il:
            out = _backends.infer(model, gray, interline=found.interline, thresholds=look)
        system = found
    if expect:
        system = _from_page(gray, system, expect, log)
    if not system.staves:
        raise ValueError("no staff found")
    dets = _dets.from_net(out, gray)
    if look is not None:
        _split_weak(dets, model)
    dets.interline = system.interline
    return dets, system, tm


def read_array(gray, model, state=None, log=None, expect=None, assembler=None, keep=None):
    """One chunk image (uint8 gray) -> (SystemResult, new state, timing).
    expect: what the page step saw in this chunk ({"n_staves", "rows"}, see
    _from_page). assembler: a list to append the Assembler to (its links and
    the bars' solver input, for diagnostics). keep: a dict to receive the
    detections and staves ("dets", "system"), to assemble the system again
    (read_images' revise)."""
    dets, system, tm = detect(gray, model, log, expect)
    if keep is not None:
        keep["dets"], keep["system"] = dets, system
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


def write_outputs(res, out_dir, stem, timing=None, source=None, split_partial_ties=False):
    """<stem>.musicxml (the reading), <stem>.reader.json and, for the bars
    with readings that sound different (Measure.readings),
    <stem>.alt<k>.musicxml: the system with each such bar read its k-th
    other way (k = 1..3). split_partial_ties: musicxml.build's."""
    xml = os.path.join(out_dir, stem + ".musicxml")
    _mx.write(res, xml, split_partial_ties=split_partial_ties)
    readings = {}
    for k in range(1, _assemble.N_READINGS + 1):
        got = _assemble.reading_result(res, k)
        if got is None:
            break
        alt, bars = got
        name = f"{stem}.alt{k}.musicxml"
        _mx.write(alt, os.path.join(out_dir, name), split_partial_ties=split_partial_ties)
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


# ----------------------------------------------------------------------------- guesses settled later
# Some of what a system needs it may not show: a staff's clef the net did not
# read (the first system of a page has no earlier one to take it from), the
# meter of a page that prints none (chosen from the bars read so far). A later
# system can settle it: the staff's clef read there (a staff keeps its clef
# from system to system unless a clef is drawn), the meter all the page's
# bars read best in. The systems read on such a guess are kept (their
# detections: no second pass of the network) and assembled again once it is
# settled, at most REVISE_WINDOW systems back.
REVISE_WINDOW = 10


def _guesses(res):
    """Does this system rest on a guess a later one may settle?"""
    return bool(getattr(res, "meter_open", False)) or "default" in (getattr(res, "clef_src", None) or [])


def _still_open(window, st):
    """Can a system still to come settle a guess of the window's systems?"""
    if st.get("meter_inferred") and not st.get("meter_settled") and any(e["res"].meter_open for e in window):
        return True
    for i, e in enumerate(window):
        for s, src in enumerate(e["res"].clef_src or []):
            if src == "default" and not e["res"].clef_seen[s] and _clef_later(window, i, s) is None:
                return True
    return False


def _clef_later(window, i, s):
    """The clef staff s shows at the start of the first later system of the
    window that reads one there, or whose key signature shows it ("keyed";
    None: none does, or the staff changes clef first, or the systems' staves
    differ)."""
    n = len(window[i]["res"].clefs)
    for e in window[i + 1:]:
        r = e["res"]
        if len(r.clefs) != n:
            return None
        if r.printed_clefs[s] or (r.clef_src or [None] * n)[s] == "keyed":
            return tuple(r.clefs[s])
        if r.clef_seen[s]:
            return None          # a clef change inside the system: what came before is not shown
    return None


def _overrides(window, st):
    """{window index: {"clefs": {staff: clef}, "time": (num, den)}}: what the
    later systems settled for the systems read on a guess."""
    out = {}
    for i, e in enumerate(window):
        r = e["res"]
        for s, src in enumerate(r.clef_src or []):
            if src != "default" or r.clef_seen[s]:
                continue
            c = _clef_later(window, i, s)
            if c is not None and c != tuple(r.clefs[s]):
                out.setdefault(i, {}).setdefault("clefs", {})[s] = c
        if r.meter_open and r.time:
            # the meter the evidence of the systems up to the next printed
            # time signature (or the window's end) settled on
            j = i
            while j + 1 < len(window) and window[j + 1]["st_out"].get("meter_inferred"):
                j += 1
            last = window[j]["st_out"] if j + 1 < len(window) else st
            t, _ = _assemble.pooled_meter(last)
            if t is not None and tuple(t) != tuple(r.time):
                out.setdefault(i, {})["time"] = (tuple(t), last.get("meter_pool"), last.get("meter_beam"))
    return out


def _apply(state, ov, n_staves):
    st = _state_copy(state)
    if "clefs" in ov:
        clefs = (list(st.get("clefs") or []) + [None] * n_staves)[:n_staves]
        src = (list(st.get("clef_src") or []) + ["default"] * n_staves)[:n_staves]
        for s, c in ov["clefs"].items():
            clefs[s], src[s] = list(c), "carried"
        st["clefs"], st["clef_src"] = clefs, src
    if "time" in ov:
        t, pool, beam = ov["time"]
        st.update({"time": list(t), "time_symbol": None, "meter_inferred": True, "meter_settled": True,
                   "meter_pool": pool, "meter_beam": beam})
    return st


def _drop_caches(keep):
    """A kept system's detections without their binary masks (made again
    when assembled again): the revision window holds up to REVISE_WINDOW
    systems, and these are as large as the masks."""
    d = keep.get("dets")
    if hasattr(d, "drop_caches"):
        d.drop_caches()


def _revise(window, st, out_dir, log, split_partial_ties=False):
    """Assemble again the window's systems from the first whose guess a later
    system settled, each from the state the one before now hands on; write
    their outputs again. Returns the state after the window."""
    ovs = _overrides(window, st)
    if not ovs:
        return st
    i0 = min(ovs)
    cur = None
    for i in range(i0, len(window)):
        e = window[i]
        base = e["st_in"] if cur is None else cur
        ov = ovs.get(i, {})
        n = len(e["res"].clefs)
        s_in = _apply(base, ov, n) if ov else _state_copy(base)
        t = time.perf_counter()
        res, cur, _ = _assemble.assemble(e["keep"]["dets"], state=s_in, system=e["keep"]["system"])
        _drop_caches(e["keep"])
        e["tm"]["assemble"] = e["tm"].get("assemble", 0.0) + time.perf_counter() - t
        what = []
        if "clefs" in ov:
            what += [f"staff {s + 1} clef {c[0]}{c[1]}" for s, c in sorted(ov["clefs"].items())]
        if "time" in ov:
            what.append(f"meter {ov['time'][0][0]}/{ov['time'][0][1]}")
        res.log.append("read again: " + (", ".join(what) if what else "after an earlier system was"))
        for k in range(1, _assemble.N_READINGS + 1):     # the first reading's other readings
            alt = os.path.join(out_dir, f"{e['stem']}.alt{k}.musicxml")
            if os.path.exists(alt):
                os.remove(alt)
        write_outputs(res, out_dir, e["stem"], e["tm"], source=os.path.basename(e["path"]),
                      split_partial_ties=split_partial_ties)
        if what:
            log(f"reader: {e['stem']}: read again ({', '.join(what)}, as a later system showed)")
    return cur


# ----------------------------------------------------------------------------- many chunks
def read_images(images, out_dir, log=print, check=None, progress=None, state=None, model=None,
                failures=None, placeholders=False, expect=None, readers=None, split_partial_ties=False):
    """Read chunk images into MusicXML. Returns {image: [xml path]} ([] for a
    chunk that could not be read). check() is called between chunks (it may
    raise to cancel); progress(fraction, detail) after each chunk.

    Running out of memory is not the chunk's fault: the chunk is read again
    (OOM_RETRIES times, memory freed first), and if memory is still short,
    reading stops with OutOfMemory (a MemoryError) rather than leave a
    placeholder where music is. Any other chunk that cannot be read is
    never lost silently: it is logged, listed
    in `failures` (a list, if given: {"image", "index", "error"}) and, with
    placeholders=True, written as a placeholder system (one bar of rest per
    staff saying it was not read) in its place. expect: per image, what the
    page step saw in it ({"n_staves", "rows"}, a prior for its staff search
    and the placeholder's staff count). The state
    the next chunk starts from keeps the key, meter and clefs but nothing
    running on from the lost chunk (after_failure). readers: per image, None
    or an object whose read(state, model, log) reads the chunk another way
    (vector_pdf.SystemCrop: a PDF's vectors) and whose needs_model says if
    it uses the network. split_partial_ties: musicxml.build's (compatibility
    option, off by default)."""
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
    window = []                # systems read on a guess a later system may settle (_revise)

    def close():
        if window:
            new = _revise(window, st, out_dir, log, split_partial_ties)
            if new is not st:
                st.clear()
                st.update(new)
            window.clear()
    for k, path in enumerate(images):
        if check:
            check()
        stem = os.path.splitext(os.path.basename(path))[0]
        t0 = time.perf_counter()
        if readers[k] is not None:
            close()
        try:
            for attempt in range(OOM_RETRIES + 1):
                try:
                    gray = _dets.read_gray(path)
                    if gray is None:
                        raise ValueError("cannot read the image")
                    st_in = _state_copy(st)
                    keep = {}
                    if readers[k] is not None:
                        res, new_st, tm = readers[k].read(state=_state_copy(st), model=m, log=log)
                    else:
                        res, new_st, tm = read_array(gray, m, state=_state_copy(st), log=log,
                                                     expect=expect[k] if expect else None, keep=keep)
                    break
                except Exception as e:     # out of memory for a moment (other programs): free some, again
                    if attempt == OOM_RETRIES or not out_of_memory(e):
                        raise
                    log(f"reader: {stem}: out of memory ({type(e).__name__}); reading it again")
                    gray = keep = None
                    gc.collect()
                    time.sleep(OOM_WAIT * 2 ** attempt)
            t = time.perf_counter()
            xml = write_outputs(res, out_dir, stem, tm, source=os.path.basename(path),
                                split_partial_ties=split_partial_ties)
            tm["write"] = time.perf_counter() - t
            st.clear()
            st.update(new_st)
            out[path] = [xml]
            if keep and (window or _guesses(res)):
                _drop_caches(keep)
                window.append({"path": path, "stem": stem, "st_in": st_in, "res": res, "keep": keep, "tm": tm,
                               "st_out": _state_copy(new_st)})
                if len(window) >= REVISE_WINDOW or not _still_open(window, st):
                    close()
            unsure = sum(1 for mm in res.measures if mm.conf < 0.5)
            log(f"reader: {stem}: {len(res.measures)} bars"
                + (f", {unsure} unsure" if unsure else "")
                + f" ({(time.perf_counter() - t0) * 1000:.0f} ms: staff {tm['staff'] * 1000:.0f}, net "
                  f"{tm['net'] * 1000:.0f}, assembly {tm['assemble'] * 1000:.0f})")
        except Exception as e:     # one bad chunk never stops the others
            if type(e).__name__ in ("Cancelled", "KeyboardInterrupt"):
                raise
            if out_of_memory(e):       # ... but the machine's lack of memory stops them all, loudly
                close()
                raise OutOfMemory(f"out of memory reading system {k + 1} of {n} ({type(e).__name__}: {e}), "
                                  f"also when read again {OOM_RETRIES} times; free memory (close other "
                                  f"programs) and read it again") from e
            close()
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
    close()
    if n > 1:
        log(f"reader: {n} chunks in {time.perf_counter() - t_all:.1f}s")
    return out
