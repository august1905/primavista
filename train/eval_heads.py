"""Notehead attributes on the bench: the v2 network's PointHead against what
the assembler concludes for the same notes.

    python train/eval_heads.py [--workers 2] [--limit N] [--out heads.json]

The model is reader.load_model's (set PRIMAVISTA_MODEL to a v2 checkpoint).
Every bench line is read as eval_notes does (alone, no context); each truth
note (from the line's json) is matched to the nearest assembler head and the
nearest notehead detection (within 0.4 interline). Per degradation kind it
prints, on the notes both found, the share right of:

    beams   beam / flag count (0..4, 4 = four or more) from the written value
    stem    stem direction (none / up / down)
    pos     staff position (half spaces above the bottom staff line)
    dots    augmentation dots (0..2)
    grace   grace note or not

The assembler's values: its head's stem (direction, beams = max(beam
count, flags)), dots and staff step; grace = a small head."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
BENCH = os.path.join(os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data"), "bench")
NAMES = ("beams", "stem", "pos", "dots", "grace")
BEAMS_OF_WDUR = {"8": 1, "16": 2, "32": 3, "64": 4, "128": 4, "256": 4}
STEMS = ("none", "up", "down")


def truth_notes(gt):
    out = []
    for n in gt.get("notes", []):
        hb = n.get("head")
        if n.get("kind", "note") != "note" or not hb or n.get("visible") is False or n.get("pos") is None:
            continue
        out.append({"x": (hb[0] + hb[2]) / 2, "y": (hb[1] + hb[3]) / 2, "staff": n.get("staff"),
                    "beams": BEAMS_OF_WDUR.get(str(n.get("wdur")), 0),
                    "stem": STEMS.index(n["stem_dir"]) if n.get("stem_dir") in STEMS else 0,
                    "pos": int(round(float(n["pos"]))), "dots": min(int(n.get("dots") or 0), 2),
                    "grace": int(bool(n.get("grace")))})
    return out


def one(stem):
    import numpy as np
    import torch
    from primavista import assemble, detections, net, reader
    with open(stem + ".json", encoding="utf-8") as f:
        gt = json.load(f)
    kind = (gt.get("degradation") or {}).get("kind", "clean")
    il = float((gt.get("layout") or {}).get("S", 20.0))
    cap = {}
    real_infer, real_assemble = net.infer, assemble.assemble

    def infer(*a, **k):
        cap["out"] = real_infer(*a, **k)
        return cap["out"]

    def asm(*a, **k):
        res = real_assemble(*a, **k)
        cap["asm"] = res[2]
        return res

    net.infer, assemble.assemble = infer, asm
    try:
        model = reader.load_model(log=lambda *_: None)
        torch.set_num_threads(3)
        reader.read_array(detections.read_gray(stem + ".png"), model)
    except Exception as e:  # noqa: BLE001
        return os.path.basename(stem), kind, None, f"{type(e).__name__}: {e}"
    finally:
        net.infer, assemble.assemble = real_infer, real_assemble
    tn = truth_notes(gt)
    a, out = cap.get("asm"), cap.get("out") or {}
    heads = list(getattr(a, "heads", []) or [])
    staves = getattr(getattr(a, "sys", None), "staves", None) or []
    nh = [(o, at) for o, at in zip(out.get("objects", []), out.get("attrs") or [None] * len(out.get("objects", [])))
          if o[1].startswith("notehead_") and o[6] >= 0.35]
    tol2 = (0.4 * il) ** 2
    rows = []
    for t in tn:
        r = {"truth": {k: t[k] for k in NAMES}}
        if heads:
            d = [(h.x - t["x"]) ** 2 + (h.y - t["y"]) ** 2 for h in heads]
            k = int(np.argmin(d))
            if d[k] <= tol2:
                h = heads[k]
                s = h.stems[0][0] if h.stems else None
                r["asm"] = {"beams": min(4, max(s.beams if s.beam is not None else 0, s.flags)) if s else 0,
                            "stem": STEMS.index(s.dir) if s is not None and s.dir in STEMS else 0,
                            "step": h.step, "staff": h.staff, "dots": min(int(h.dots or 0), 2),
                            "grace": int(bool(h.small))}
        if nh:
            d = [(o[2] - t["x"]) ** 2 + (o[3] - t["y"]) ** 2 for o, _ in nh]
            k = int(np.argmin(d))
            if d[k] <= tol2 and nh[k][1]:
                at = nh[k][1]
                r["net"] = {"beams": at["beams"], "stem": STEMS.index(at["stem"]), "pos": at["pos"],
                            "dots": at["dots"], "grace": int(at["grace"])}
        rows.append(r)
    return os.path.basename(stem), kind, {"rows": rows, "n_staves": len(staves)}, ""


def pos_of_step(rows):
    """The assembler's staff step convention: pos = a * step + b, fitted (the
    pair with most agreement among a = +-1, b = -16..16)."""
    best = (0, 1, 0)
    for a in (1, -1):
        for b in range(-16, 17):
            n = sum(1 for r in rows if "asm" in r and r["asm"]["step"] is not None
                    and a * r["asm"]["step"] + b == r["truth"]["pos"])
            best = max(best, (n, a, b))
    return best[1], best[2]


def summarize(got):
    rows_all = [r for _, _, res, _ in got if res for r in res["rows"]]
    a, b = pos_of_step(rows_all)
    out = {"step_to_pos": [a, b]}
    for kind in ("clean", "scan", "video", "all"):
        rows = [r for _, k, res, _ in got if res and kind in (k, "all") for r in res["rows"]]
        both = [r for r in rows if "asm" in r and "net" in r]
        s = {"truth_notes": len(rows), "found_by_asm": sum("asm" in r for r in rows),
             "found_by_net": sum("net" in r for r in rows), "both": len(both)}
        for name in NAMES:
            def asm_v(r):
                if name == "pos":
                    st = r["asm"]["step"]
                    return None if st is None else a * st + b
                return r["asm"][name]
            fa = [r for r in rows if "asm" in r]
            s["asm_all_" + name] = round(sum(asm_v(r) == r["truth"][name] for r in fa) / max(1, len(fa)), 4)
            fn = [r for r in rows if "net" in r]
            s["net_all_" + name] = round(sum(r["net"][name] == r["truth"][name] for r in fn) / max(1, len(fn)), 4)
            s["net_" + name] = round(sum(r["net"][name] == r["truth"][name] for r in both) / max(1, len(both)), 4)
            s["asm_" + name] = round(sum(asm_v(r) == r["truth"][name] for r in both) / max(1, len(both)), 4)
            # where the two disagree, who is right
            dis = [r for r in both if r["net"][name] != asm_v(r)]
            s["disagree_" + name] = {"n": len(dis), "net_right": sum(r["net"][name] == r["truth"][name] for r in dis),
                                     "asm_right": sum(asm_v(r) == r["truth"][name] for r in dis)}
        out[kind] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    stems = sorted(os.path.join(BENCH, f[:-5]) for f in os.listdir(BENCH) if f.endswith(".json") and f[:-5].isdigit())
    if a.limit:
        stems = stems[:a.limit]
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(ex.map(one, stems))
    for i, _, _, err in got:
        if err:
            print(f"{i}: {err}", file=sys.stderr)
    sm = summarize(got)
    print(f"assembler step -> pos: pos = {sm['step_to_pos'][0]} * step + {sm['step_to_pos'][1]}")
    for kind in ("clean", "scan", "video", "all"):
        s = sm[kind]
        print(f"{kind:6} truth {s['truth_notes']:5} both {s['both']:5} | " + "  ".join(
            f"{n} net {s['net_' + n]:.4f} asm {s['asm_' + n]:.4f}" for n in NAMES))
        print(f"{'':6} found: asm {s['found_by_asm']:5} net {s['found_by_net']:5} | " + "  ".join(
            f"{n} net {s['net_all_' + n]:.4f} asm {s['asm_all_' + n]:.4f}" for n in NAMES))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"summary": sm, "lines": got}, f)


if __name__ == "__main__":
    main()
