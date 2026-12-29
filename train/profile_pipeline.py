"""Where the reading time goes, per stage, on the CPU.

    python train/profile_pipeline.py [--lines 40] [--threads 1 4] [--backend onnx] [--cprofile 15]

Measures, for each thread count:
* cold start: a fresh process importing primavista, loading the model and
  reading one line (import, model load and first read timed apart);
* per line (bench lines, read warm): staff search, network (input
  preparation, forward pass, peak decoding, mask resizing), assembly and
  rhythm solving, writing (MusicXML, alternatives, report);
* per page (examples/page.png, and --pages): page preparation, the systems,
  joining, the whole read.
--cprofile N also prints the N functions with the most own time outside the
network. Results print as a table; --out writes them as JSON."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
BENCH = os.path.join(os.environ.get("PRIMAVISTA_DATA") or os.path.join(ROOT, "data"), "bench")

COLD = r"""
import time, sys, json
t0 = time.perf_counter()
import primavista.api, primavista.reader, primavista.detections
t1 = time.perf_counter()
m = primavista.reader.load_model(log=lambda *_: None)
t2 = time.perf_counter()
g = primavista.detections.read_gray(sys.argv[1])
primavista.reader.read_array(g, m, state={})
t3 = time.perf_counter()
print(json.dumps({"import": t1 - t0, "model": t2 - t1, "first_line": t3 - t2, "backend": m.backend,
                  "torch_imported": "torch" in sys.modules}))
"""


def cold_start(line, threads, backend):
    env = dict(os.environ, PRIMAVISTA_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               PRIMAVISTA_BACKEND=backend, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", COLD, line], env=env, capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    d = json.loads(r.stdout.strip().splitlines()[-1])
    d["process"] = wall
    return d


def per_line(lines, model, reps=1):
    """Stage seconds per line, warm: reader.read_array (staff search,
    network, rescue and staff fitting, assembly) and write_outputs, with
    the network's own split (input preparation, forward pass, peak
    decoding, masks) taken from every network call of the line."""
    from primavista import backends, detections, reader
    keys = ("staff", "net_prep", "net_forward", "net_decode", "net_masks", "net_calls", "rescue_fit",
            "assemble", "write", "total")
    out = {k: [] for k in keys}
    calls = []
    real = backends.infer

    def spy(m, img, **kw):
        o = real(m, img, **kw)
        calls.append(o["timing"])
        return o
    backends.infer = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(reps):
                for p in lines:
                    g = detections.read_gray(p)
                    calls.clear()
                    t0 = time.perf_counter()
                    try:
                        res, _, tm = reader.read_array(g, model, state={})
                    except ValueError:
                        continue
                    t1 = time.perf_counter()
                    reader.write_outputs(res, tmp, "x", tm, source="x")
                    t2 = time.perf_counter()
                    net = {k: sum(c[k] for c in calls) for k in ("prep", "net", "decode", "masks")}
                    net_all = sum(c.get("total", sum(c[k] for k in ("prep", "net", "decode", "masks")))
                                  for c in calls)
                    out["staff"].append(tm["staff"])
                    out["net_prep"].append(net["prep"])
                    out["net_forward"].append(net["net"])
                    out["net_decode"].append(net["decode"])
                    out["net_masks"].append(net["masks"])
                    out["net_calls"].append(len(calls))
                    out["rescue_fit"].append((t1 - t0) - tm["staff"] - tm["assemble"] - net_all)
                    out["assemble"].append(tm["assemble"])
                    out["write"].append(t2 - t1)
                    out["total"].append(t2 - t0)
    finally:
        backends.infer = real
    return out


def per_page(pages_, model):
    from primavista import api, pages
    out = []
    for p in pages_:
        t0 = time.perf_counter()
        n = 0
        for src in pages.iter_pages([p]):
            pg = pages.prepare_page(src, None)
            n += len(pg.crops())
        t1 = time.perf_counter()
        s = api.read(p, backend=model.backend)          # (the model is loaded: reader.load_model's cache)
        t2 = time.perf_counter()
        out.append({"page": os.path.basename(p), "systems": n, "prepare": t1 - t0, "read_total": t2 - t1,
                    "net": s.timing.get("net", 0), "staff": s.timing.get("staff", 0),
                    "assemble": s.timing.get("assemble", 0), "write": s.timing.get("write", 0)})
    return out


def profile(lines, model, top):
    """cProfile of everything but the network (its outputs are computed
    first and replayed)."""
    import cProfile
    import pstats
    from primavista import backends, detections, reader
    pre = []
    real = backends.infer
    for p in lines:
        g = detections.read_gray(p)
        cache = []

        def keep(m, img, **kw):
            o = real(m, img, **kw)
            cache.append(o)
            return o
        backends.infer = keep
        try:
            reader.read_array(g, model, state={})
        except ValueError:
            continue
        finally:
            backends.infer = real
        pre.append((g, cache))
    pr = cProfile.Profile()
    with tempfile.TemporaryDirectory() as tmp:
        for g, cache in pre:
            it = iter(cache)
            backends.infer = lambda m, img, **kw: next(it)
            try:
                pr.enable()
                res, _, tm = reader.read_array(g, model, state={})
                reader.write_outputs(res, tmp, "x", tm, source="x")
                pr.disable()
            finally:
                backends.infer = real
    st = pstats.Stats(pr)
    rows = []
    for (fn, line, name), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append((tt, ct, nc, f"{os.path.basename(fn)}:{line}({name})"))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    print(f"\nown time outside the network over {len(pre)} lines: {total:.2f} s")
    for tt, ct, nc, name in rows[:top]:
        print(f"  {tt:7.3f} s own {ct:7.3f} s cum {nc:8d} calls  {name}")
    cum = sorted(rows, key=lambda r: -r[1])[:top]
    print("by cumulative time:")
    for tt, ct, nc, name in cum:
        print(f"  {ct:7.3f} s cum {tt:7.3f} s own {nc:8d} calls  {name}")
    return [{"own": tt, "cum": ct, "calls": nc, "fn": name} for tt, ct, nc, name in rows[:top]]


def summary(d):
    return {k: {"mean": statistics.mean(v), "median": statistics.median(v)} for k, v in d.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lines", type=int, default=40, help="bench lines to time (spread over the bench)")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--backend", default="onnx")
    ap.add_argument("--pages", nargs="*", default=[os.path.join(ROOT, "examples", "page.png")])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--cprofile", type=int, default=0, metavar="N")
    ap.add_argument("--no-cold", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    stems = sorted(f for f in os.listdir(BENCH) if f.endswith(".png") and f[:-4].isdigit())
    lines = [os.path.join(BENCH, f) for f in stems[::max(1, len(stems) // a.lines)]][:a.lines]
    result = {"lines": len(lines), "backend": a.backend, "runs": []}
    for th in a.threads:
        os.environ["PRIMAVISTA_THREADS"] = str(th)
        os.environ["OMP_NUM_THREADS"] = str(th)
        run = {"threads": th}
        if not a.no_cold:
            run["cold"] = [cold_start(lines[0], th, a.backend) for _ in range(2)]
        from primavista import reader
        reader._model = None                              # load again with this thread count
        model = reader.load_model(backend=a.backend, log=lambda *_: None)
        try:
            import torch
            torch.set_num_threads(th)
        except ImportError:
            pass
        per_line(lines[:3], model)                        # warm-up
        per_page(a.pages[:1], model)
        run["line"] = summary(per_line(lines, model, a.reps))
        run["page"] = per_page(a.pages, model)
        result["runs"].append(run)
        print(f"\n== {a.backend}, {th} thread(s), {len(lines)} lines")
        if "cold" in run:
            c = min(run["cold"], key=lambda x: x["process"])
            print(f"cold start: process {c['process']:.2f} s = import {c['import']:.2f} + model "
                  f"{c['model']:.2f} + first line {c['first_line']:.2f} (torch imported: {c['torch_imported']})")
        for k, v in run["line"].items():
            if k == "net_calls":
                print(f"  {k:12} mean {v['mean']:7.2f} network calls per line")
            else:
                print(f"  {k:12} mean {v['mean'] * 1000:7.1f} ms   median {v['median'] * 1000:7.1f} ms")
        for pg in run["page"]:
            print(f"  page {pg['page']}: {pg['systems']} systems, prepare {pg['prepare']:.2f} s, "
                  f"whole read {pg['read_total']:.2f} s (net {pg['net']:.2f}, staff {pg['staff']:.2f}, "
                  f"assembly {pg['assemble']:.2f}, write {pg['write']:.2f})")
    if a.cprofile:
        from primavista import reader
        result["cprofile"] = profile(lines, reader.load_model(backend=a.backend, log=lambda *_: None), a.cprofile)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
