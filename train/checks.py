"""Consistency checks of a rendered sample (image / mask / ground truth).

check(img, mask, gt) -> (stats dict, list of problem strings)

 * geometry vs pixels: staff lines and stems sit where the mask has them
   (sub-pixel centroid error), notehead boxes contain their mask pixels
 * every note of the system has a notehead box inside the image
 * every voice of every bar sums to the bar length
 * pitch chain: clef + written pitch gives the notehead's staff position
   in the image; ottava spans shift the sounding pitch by the right octaves
"""
from collections import defaultdict
from fractions import Fraction as F

import numpy as np

import taxonomy as T

STEPS = "cdefgab"
SEMI = [0, 2, 4, 5, 7, 9, 11]
ALTER = {"s": 1, "f": -1, "n": 0, "x": 2, "ss": 2, "ff": -2}
CLEF_BOTTOM = {("G", 2): 4 * 7 + 2, ("F", 4): 2 * 7 + 4, ("C", 3): 3 * 7 + 3, ("C", 4): 3 * 7 + 1,
               ("C", 1): 4 * 7 + 0, ("F", 3): 2 * 7 + 6, ("G", 1): 4 * 7 + 4}


def _bit(name):
    return np.uint16(1 << T.MASK_BITS[name])


def clef_at(gt_clefs_sem, staff, measure, onset):
    """Semantic clef (shape, line, dis, place) in force."""
    best = None
    for c in gt_clefs_sem:
        if c["staff"] != staff:
            continue
        key = (c["measure"], F(c["onset"]))
        if key <= (measure, onset) and (best is None or key >= best[0]):
            best = (key, c)
    return best[1] if best else None


def check(img, mask, gt):
    probs, st = [], defaultdict(list)
    H, W = img.shape
    sl = (mask & _bit("staff_line")) != 0
    # staff lines: centroid of the mask rows at sample columns between symbols
    ink = (mask & ~_bit("staff_line")) != 0
    for s in gt["staves"]:
        for y in s["lines"]:
            if y is None or not (2 <= y < H - 2):
                continue
            yi = int(y)
            errs = []
            for x in np.linspace(s["x0"] + 5, s["x1"] - 5, 40).astype(int):
                if not (0 <= x < W):
                    continue
                r0, r1 = max(0, yi - 3), min(H, yi + 4)
                if ink[r0:r1, max(0, x - 1):x + 2].any():
                    continue
                col = sl[r0:r1, x]
                if not col.any():
                    continue
                g = 1.0 - img[r0:r1, x].astype(np.float32) / 255.0
                g = g * col
                if g.sum() <= 0:
                    continue
                cy = (np.arange(r0, r1) + 0.5) @ g / g.sum()
                errs.append(cy - y)
            if errs:
                st["staff_line_err"].append(float(np.median(errs)))
    # every staff starts with a drawn clef
    for s in range(gt["layout"]["n_staves"]):
        if not any(c["staff"] == s and not c.get("change") for c in gt["clefs"]):
            probs.append(f"staff {s} has no clef at the system start")
    # stems: centroid of the stem mask across the stem at its middle
    sm = (mask & _bit("stem")) != 0
    for s in gt["stems"]:
        if s.get("foreign"):
            continue
        y = int((s["y0"] + s["y1"]) / 2)
        if not (0 <= y < H) or s["y1"] - s["y0"] < 10:
            continue
        x = s["x"]
        c0, c1 = max(0, int(x) - 3), min(W, int(x) + 4)
        g = (1.0 - img[y, c0:c1].astype(np.float32) / 255.0) * sm[y, c0:c1]
        if g.sum() > 0:
            st["stem_err"].append(float((np.arange(c0, c1) + 0.5) @ g / g.sum() - x))
    # noteheads: their mask pixels inside the box
    nh = (mask & _bit("notehead_any")) != 0
    for o in gt["objects"]:
        if o["cls"] not in T.NOTEHEADS or o.get("foreign") or o.get("clipped"):
            continue
        x0, y0, x1, y1 = o["bbox"]
        a, b = int(np.floor(x0)), int(np.ceil(x1))
        c, d = int(np.floor(y0)), int(np.ceil(y1))
        inside = nh[c:d, a:b].sum()
        big = nh[max(0, c - 4):d + 4, max(0, a - 4):b + 4].sum()
        area = max(1, (b - a) * (d - c))
        st["head_fill"].append(inside / area)
        if big > 0:
            st["head_in"].append(inside / big)
    # notes visible
    for n in gt["notes"]:
        if not n.get("head"):     # cut away by the band
            st["cut_notes"].append(1)
            continue
        x0, y0, x1, y1 = n["head"]
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            probs.append(f"note {n['id']} head outside image")
        if not n.get("visible"):
            st["clipped_notes"].append(1)
    # voices sum to the bar
    sums = defaultdict(F)
    for n in gt["notes"]:
        if n["grace"]:
            continue
    seen = set()
    for n in gt["notes"]:
        if n["grace"]:
            continue
        key = (n["measure"], n["layer_staff"], n["layer"], n["onset"])
        if key in seen:      # chord tones: one event
            continue
        seen.add(key)
        sums[(n["measure"], n["layer_staff"], n["layer"])] += F(n["dur"])
    for r in gt["rests"]:
        sums[(r["measure"], r["staff"], r["layer"])] += F(r["dur"])
    mlen = {m["index"]: m for m in gt["measures"]}
    for (mi, s, l), tot in sums.items():
        m = mlen.get(mi)
        if m is None:
            continue
        want = F(m["len_expected"]) if not m["pickup"] else F(m["len"])
        if tot != want:
            probs.append(f"m{mi} staff{s} layer{l}: voice sums to {tot}, bar is {want}")
    # pitch chain: clef + written pitch -> staff position seen in the image
    # (moved by the cut's band shift when the head lies past the midpoint)
    for n in gt["notes"]:
        if n.get("pos") is None or n.get("pos_written") is None:
            continue
        exp = n["pos_written"] - n.get("band_shift", 0) / 10.0
        ok = abs(n["pos"] - exp) <= 0.5
        st["pos_ok"].append(int(ok))
        if n.get("band_shift"):
            st["band_shifted"].append(1)
        if not ok:
            probs.append(f"note {n['id']} pos {n['pos']} expected {exp} (written {n['pos_written']})")
        # ottava: sounding = written + 12 * shift
        ag = n.get("accid_ges")
        if n.get("midi") is not None and ag is not None and n.get("oct") is not None:
            written = 12 * (n["oct"] + 1) + SEMI[STEPS.index(n["pname"])] + ALTER.get(ag, 0)
            k = n.get("ottava", 0)
            ok = n["midi"] - written == 12 * k
            st["ottava_ok"].append(int(ok))
            if not ok:
                probs.append(f"note {n['id']} midi {n['midi']} written {written} ottava {k}")
    probs += spelling_problems(gt)
    out = {}
    for k, v in st.items():
        v = np.array(v, np.float64)
        if k.endswith("_err"):
            out[k] = {"n": len(v), "mean": round(float(v.mean()), 3), "max": round(float(np.abs(v).max()), 3)}
        else:
            out[k] = {"n": len(v), "mean": round(float(v.mean()), 3), "min": round(float(v.min()), 3)}
    return out, probs


# ---------------------------------------------------------------- readable truth
SHARP_ORDER = "fcgdaeb"


def key_alter(pname, fifths):
    """Alteration (semitones) the key signature gives a letter."""
    f = fifths or 0
    if f > 0:
        return 1 if pname in SHARP_ORDER[:f] else 0
    if f < 0:
        return -1 if pname in SHARP_ORDER[::-1][:-f] else 0
    return 0


def spelling_problems(gt):
    """Truth pitches a reader cannot get from the picture.

    1. Key signature: a line whose key (truth) is not 0 must draw a key
       signature with that many accidentals at its start, on every staff.
    2. Every note: its sounding alteration (accid_ges) must be the one the
       drawn key signature, the accidentals drawn earlier in its bar on its
       staff (same letter and octave), or its own accidental give. Tied-over
       notes inherit theirs and are skipped, as are notes whose letter had an
       accidental in another octave earlier in the bar (conventions differ).

    A corpus excerpt that lost its key signature while its notes kept their
    sharps fails both (bench v1 had 7 such lines: 134 notes no reader could
    get right)."""
    probs = []
    meas = gt.get("measures") or []
    if not meas:
        return probs
    key_of = {m["index"]: m.get("key") or 0 for m in meas}
    first = meas[0]["index"]
    k0 = key_of[first]
    if k0:
        for s in range(gt["layout"]["n_staves"]):
            ks = [k for k in gt.get("keysigs", []) if k["staff"] == s and k.get("measure") == first]
            if not any(k.get("n") == abs(k0) for k in ks):
                probs.append(f"spelling: staff {s} key {k0} but no key signature of {abs(k0)} drawn at the start")
    order = sorted(gt.get("notes", []), key=lambda n: (n["measure"], n.get("staff", 0), F(n["onset"]),
                                                       0 if n.get("grace") else 1))
    memory, touched = {}, {}
    for n in order:
        if n.get("pname") is None or n.get("oct") is None:
            continue
        bar = (n["measure"], n.get("staff", 0))
        ges = ALTER.get(n.get("accid_ges"), 0) if n.get("accid_ges") else 0
        if n.get("accid"):
            exp = ALTER.get(n["accid"], 0)
            memory[bar + (n["pname"], n["oct"])] = exp
            touched.setdefault(bar + (n["pname"],), set()).add(n["oct"])
        elif n.get("tie_stop"):
            touched.setdefault(bar + (n["pname"],), set()).add(None)
            continue
        elif bar + (n["pname"], n["oct"]) in memory:
            exp = memory[bar + (n["pname"], n["oct"])]
        elif touched.get(bar + (n["pname"],)):
            continue
        else:
            exp = key_alter(n["pname"], key_of.get(n["measure"], 0))
        if ges != exp:
            probs.append(f"spelling: note {n['id']} m{n['measure']} sounds {n['pname']}{n['oct']} "
                         f"alter {ges}, the picture gives {exp}")
    return probs


# classes a reader needs to get the notes; a crop that cuts one of these
# (outside every band) hides part of the truth
NEEDED = (T.NOTEHEADS | T.RESTS | T.ACCIDENTALS | T.CLEFS | T.TIME_SIG | T.FLAGS | T.TUPLET_NUMS
          | {T.CLASSES[n] for n in ("dot_augmentation", "ottava_8va", "ottava_8vb", "ottava_15ma",
                                    "ottava_15mb")})
VISIBLE_MIN = 0.95


def cut_problems(gt):
    """Own notes or reading-relevant symbols the system crop cuts away
    (a note with no head in the image, a symbol less than 95% inside).
    Symbols of a neighbouring system that intrude ("foreign") don't count."""
    probs = []
    for n in gt.get("notes", []):
        if not n.get("head"):
            probs.append(f"cut: note {n['id']} m{n['measure']} has no head in the image")
    for o in gt.get("objects", []):
        if o.get("foreign") or o["cls"] not in NEEDED:
            continue
        c = o.get("clipped")
        if c is not None and c < VISIBLE_MIN:
            probs.append(f"cut: {o['name']} {o.get('owner')} only {c:.2f} visible")
    return probs
