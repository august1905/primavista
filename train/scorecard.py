"""One command scores a model on the evaluation benches and files the result.

    python train/scorecard.py --model FILE [--baseline REF] [--ablation] [--label TEXT]

Reads bench_v2 (and with --ablation the 1,000-line ablation bench) twice:
every line alone, and in context (the key and meter in force carried in, as
when a piece is read in order). Prints note F1, exact bars and missed notes
per degradation, each with a 95% bootstrap interval over lines, and, against
a baseline, the paired difference with its own 95% interval (both runs
resampled on the same lines, so line difficulty cancels out). Appends one
record to <data>/results/results.jsonl: model hash, git commit, bench
versions, scores, CPU seconds per line; every line's counts go to
<data>/results/lines/<record id>.json (what later paired comparisons use).

--baseline REF picks an earlier record: its id, a unique id prefix, its
label, "last" (the newest record), or "model:<sha256 prefix>" (the newest
record of that model). Default: the newest record of the shipped model,
when there is one. --benches names other bench folders under <data>.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
DATA = os.environ.get("PRIMAVISTA_DATA") or os.path.join(os.path.dirname(HERE), "data")
RESULTS = os.path.join(DATA, "results")
SHIPPED = os.path.join(os.path.dirname(HERE), "primavista", "models", "reader.safetensors")
KINDS = ("clean", "scan", "video", "all")
METRICS = ("note_f1", "exact_bars", "missed")
MODES = ("alone", "context")


# ---------------------------------------------------------------- per line
def per_line(got):
    """eval_notes results -> compact per-line counts (what bootstraps need)."""
    out = []
    for lid, kind, c, err in got:
        out.append({"id": lid, "kind": kind, "n_truth": int(c.get("n_truth", 0)),
                    "n_pred": int(c.get("n_pred", 0)), "tp": int(c.get("tp_po", 0)),
                    "bars": int(c.get("bars_truth", 0)), "exact": int(c.get("bar_exact", 0)),
                    "failed": int(c.get("read_failed", 0)) or int(bool(err)),
                    "cpu_s": float(c.get("cpu_s", 0.0)), "wall_s": float(c.get("wall_s", 0.0))})
    return out


def metrics(lines):
    """Note F1 (pitch + onset, as scoring.summarize), exact-bar rate, missed
    notes, lines, failed reads, CPU and wall seconds per line."""
    nt = sum(x["n_truth"] for x in lines)
    npr = sum(x["n_pred"] for x in lines)
    tp = sum(x["tp"] for x in lines)
    p = tp / npr if npr else 0.0
    r = tp / nt if nt else 0.0
    n = max(1, len(lines))
    return {"note_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "exact_bars": sum(x["exact"] for x in lines) / max(1, sum(x["bars"] for x in lines)),
            "missed": nt - tp, "lines": len(lines), "failed": sum(x["failed"] for x in lines),
            "cpu_s_per_line": sum(x["cpu_s"] for x in lines) / n,
            "wall_s_per_line": sum(x["wall_s"] for x in lines) / n}


def by_kind(lines):
    return {k: [x for x in lines if k == "all" or x["kind"] == k] for k in KINDS}


def _arrays(lines):
    import numpy as np
    return {k: np.array([x[k] for x in lines], np.float64) for k in ("n_truth", "n_pred", "tp", "bars", "exact")}


def _metric_draws(arr, idx):
    """Each metric for every row of resampled line indices idx (B x n)."""
    import numpy as np
    nt, npr, tp = arr["n_truth"][idx].sum(1), arr["n_pred"][idx].sum(1), arr["tp"][idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(npr > 0, tp / npr, 0.0)
        r = np.where(nt > 0, tp / nt, 0.0)
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
        bars = arr["bars"][idx].sum(1)
        ex = np.where(bars > 0, arr["exact"][idx].sum(1) / np.maximum(bars, 1), 0.0)
    return {"note_f1": f1, "exact_bars": ex, "missed": nt - tp}


def bootstrap(lines, B=2000, seed=0, alpha=0.05):
    """{metric: (lo, hi)}: percentile interval over lines resampled with replacement."""
    import numpy as np
    if not lines:
        return {m: (0.0, 0.0) for m in METRICS}
    idx = np.random.default_rng(seed).integers(0, len(lines), (B, len(lines)))
    d = _metric_draws(_arrays(lines), idx)
    return {m: (float(np.quantile(d[m], alpha / 2)), float(np.quantile(d[m], 1 - alpha / 2))) for m in METRICS}


def paired_bootstrap(new, old, B=2000, seed=0, alpha=0.05):
    """Paired difference new - old on the lines both have (matched by id):
    {metric: {"delta", "lo", "hi", "n"}}. The same resampled lines go into
    both sides, so only the models' difference varies."""
    import numpy as np
    old_by = {x["id"]: x for x in old}
    pairs = [(x, old_by[x["id"]]) for x in new if x["id"] in old_by]
    if not pairs:
        return {m: {"delta": None, "lo": None, "hi": None, "n": 0} for m in METRICS}
    a_l, b_l = [p[0] for p in pairs], [p[1] for p in pairs]
    a, b = metrics(a_l), metrics(b_l)
    idx = np.random.default_rng(seed).integers(0, len(pairs), (B, len(pairs)))
    da, db = _metric_draws(_arrays(a_l), idx), _metric_draws(_arrays(b_l), idx)
    out = {}
    for m in METRICS:
        diff = da[m] - db[m]
        out[m] = {"delta": a[m] - b[m], "lo": float(np.quantile(diff, alpha / 2)),
                  "hi": float(np.quantile(diff, 1 - alpha / 2)), "n": len(pairs)}
    return out


# ---------------------------------------------------------------- records
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_state(repo=None):
    repo = repo or os.path.dirname(HERE)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                timeout=20).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True, timeout=20).stdout.strip())
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True,
                                text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "branch": None}
    return {"commit": commit or None, "dirty": dirty, "branch": branch or None}


def bench_version(bench_dir):
    """Name, line count and a hash of the bench's manifest (its data version)."""
    man = os.path.join(bench_dir, "manifest.jsonl")
    v = {"name": os.path.basename(os.path.normpath(bench_dir))}
    if os.path.exists(man):
        v["manifest_sha256"] = sha256(man)[:16]
        with open(man, encoding="utf-8") as f:
            v["lines"] = sum(1 for _ in f)
    info = os.path.join(bench_dir, "info.json")
    if os.path.exists(info):
        with open(info, encoding="utf-8") as f:
            v["made"] = json.load(f).get("made")
    return v


def make_record(model_path, scores, benches, label=None, git=None, settings=None, now=None, model_hash=None):
    now = now or datetime.datetime.now()
    h = model_hash or sha256(model_path)
    rid = now.strftime("%Y%m%d-%H%M%S") + "-" + h[:8]
    return {"id": rid, "time": now.isoformat(timespec="seconds"), "label": label,
            "model": {"file": os.path.basename(model_path), "sha256": h,
                      "shipped": os.path.exists(SHIPPED) and h == sha256(SHIPPED)},
            "git": git if git is not None else git_state(), "benches": benches,
            "settings": settings or {}, "scores": scores}


def append_record(rec, lines_by_run, results=RESULTS):
    """Append rec to results.jsonl; every line's counts to lines/<id>.json."""
    os.makedirs(os.path.join(results, "lines"), exist_ok=True)
    rel = os.path.join("lines", rec["id"] + ".json")
    with open(os.path.join(results, rel), "w", encoding="utf-8") as f:
        json.dump(lines_by_run, f, separators=(",", ":"))
    rec = dict(rec, lines_file=rel.replace("\\", "/"))
    with open(os.path.join(results, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load_records(results=RESULTS):
    p = os.path.join(results, "results.jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_record(ref, results=RESULTS, records=None):
    """An earlier record by id, unique id prefix, label, "last" or
    "model:<sha256 prefix>" (newest first). None if nothing matches."""
    recs = records if records is not None else load_records(results)
    if not recs or not ref:
        return None
    if ref == "last":
        return recs[-1]
    if ref.startswith("model:"):
        pre = ref[6:]
        hits = [r for r in recs if r["model"]["sha256"].startswith(pre)]
        return hits[-1] if hits else None
    exact = [r for r in recs if r["id"] == ref]
    if exact:
        return exact[-1]
    pre = [r for r in recs if r["id"].startswith(ref)]
    if len(pre) == 1:
        return pre[0]
    lab = [r for r in recs if r.get("label") == ref]
    return lab[-1] if lab else None


def record_lines(rec, results=RESULTS):
    with open(os.path.join(results, rec["lines_file"]), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- report
def bench_groups(bench_dir):
    """{line id: [groups]} from a bench manifest: its stratum and every true
    feature (make_eval benches); {} for a bench without them (bench v1)."""
    man = os.path.join(bench_dir, "manifest.jsonl")
    out = {}
    if not os.path.exists(man):
        return out
    with open(man, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            g = []
            if r.get("stratum"):
                g.append("stratum:" + r["stratum"])
            g += ["has:" + k for k, v in (r.get("features") or {}).items() if v is True]
            if g:
                out[r["id"]] = g
    return out


def summarize_groups(lines, groups, B=500, seed=0):
    """Note F1 / exact bars / missed (with 95% intervals) per stratum and
    per feature, for benches that record them."""
    by = {}
    for x in lines:
        for g in groups.get(x["id"], ()):
            by.setdefault(g, []).append(x)
    out = {}
    for g in sorted(by):
        m, ci = metrics(by[g]), bootstrap(by[g], B, seed)
        out[g] = {"lines": m["lines"], "note_f1": round(m["note_f1"], 4),
                  "note_f1_ci": [round(v, 4) for v in ci["note_f1"]],
                  "exact_bars": round(m["exact_bars"], 4), "missed": m["missed"]}
    return out


def format_groups(summary):
    return "\n".join(f"    {g:24} {s['lines']:4} lines  note F1 {s['note_f1']:.4f} [{s['note_f1_ci'][0]:.4f}, "
                     f"{s['note_f1_ci'][1]:.4f}]  exact bars {s['exact_bars']:.4f}  missed {s['missed']}"
                     for g, s in summary.items())


def summarize_run(lines, B=2000, seed=0):
    out = {}
    for k, ls in by_kind(lines).items():
        if not ls:
            continue
        m = metrics(ls)
        ci = bootstrap(ls, B, seed)
        out[k] = {"note_f1": round(m["note_f1"], 4), "note_f1_ci": [round(v, 4) for v in ci["note_f1"]],
                  "exact_bars": round(m["exact_bars"], 4), "exact_bars_ci": [round(v, 4) for v in ci["exact_bars"]],
                  "missed": m["missed"], "missed_ci": [round(v) for v in ci["missed"]],
                  "lines": m["lines"], "failed": m["failed"],
                  "cpu_s_per_line": round(m["cpu_s_per_line"], 3), "wall_s_per_line": round(m["wall_s_per_line"], 3)}
    return out


def compare_runs(new, old, B=2000, seed=0):
    nk, ok = by_kind(new), by_kind(old)
    out = {}
    for k in KINDS:
        if nk[k] and ok[k]:
            d = paired_bootstrap(nk[k], ok[k], B, seed)
            out[k] = {m: {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in d[m].items()} for m in METRICS}
    return out


def format_table(name, summary, deltas=None):
    rows = [f"{name}"]
    for k, s in summary.items():
        line = (f"  {k:6} {s['lines']:4} lines  note F1 {s['note_f1']:.4f} [{s['note_f1_ci'][0]:.4f}, "
                f"{s['note_f1_ci'][1]:.4f}]  exact bars {s['exact_bars']:.4f} [{s['exact_bars_ci'][0]:.4f}, "
                f"{s['exact_bars_ci'][1]:.4f}]  missed {s['missed']:5d} [{s['missed_ci'][0]}, {s['missed_ci'][1]}]"
                f"  failed {s['failed']}  cpu {s['cpu_s_per_line']:.2f} s/line")
        rows.append(line)
        if deltas and k in deltas:
            d = deltas[k]
            rows.append(f"  {'':6} vs base   dF1 {d['note_f1']['delta']:+.4f} [{d['note_f1']['lo']:+.4f}, "
                        f"{d['note_f1']['hi']:+.4f}]  dbars {d['exact_bars']['delta']:+.4f} "
                        f"[{d['exact_bars']['lo']:+.4f}, {d['exact_bars']['hi']:+.4f}]  dmissed "
                        f"{d['missed']['delta']:+d} [{d['missed']['lo']:+.0f}, {d['missed']['hi']:+.0f}]"
                        + ("  *" if d["note_f1"]["lo"] > 0 or d["note_f1"]["hi"] < 0 else ""))
    return "\n".join(rows)


def main():
    import eval_notes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=SHIPPED)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--ablation", action="store_true", help="also the 1,000-line ablation bench")
    ap.add_argument("--benches", nargs="*", default=None, help="bench folders under <data> (default bench_v2)")
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    ap.add_argument("--label", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--no-record", action="store_true", help="print only, append nothing")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    benches = a.benches or ["bench_v2"] + (["ablation"] if a.ablation else [])
    model = os.path.abspath(a.model)
    mhash = sha256(model)
    base = None
    if a.baseline:
        base = find_record(a.baseline)
        if base is None:
            raise SystemExit(f"no record matches {a.baseline!r} in {RESULTS}")
    elif os.path.exists(SHIPPED):
        base = find_record("model:" + sha256(SHIPPED))
    base_lines = record_lines(base) if base else {}
    scores, lines_by_run, versions = {}, {}, {}
    for b in benches:
        bdir = os.path.join(DATA, b)
        versions[b] = bench_version(bdir)
        for mode in a.modes:
            got = eval_notes.run(bdir, mode == "context", a.workers, model, a.threads)
            ls = per_line(got)
            key = f"{b}/{mode}"
            lines_by_run[key] = ls
            summ = summarize_run(ls, a.boot)
            scores[key] = summ
            deltas = None
            if base and key in base_lines and base["benches"].get(b, {}).get("manifest_sha256") == \
                    versions[b].get("manifest_sha256"):
                deltas = compare_runs(ls, base_lines[key], a.boot)
                scores[key + ":vs_base"] = deltas
            print(format_table(key, summ, deltas), flush=True)
            groups = bench_groups(bdir)
            if groups:
                scores[key + ":groups"] = summarize_groups(ls, groups, min(a.boot, 500))
                print(format_groups(scores[key + ":groups"]), flush=True)
    settings = {"workers": a.workers, "threads": a.threads, "boot": a.boot,
                "baseline": base["id"] if base else None}
    rec = make_record(model, scores, versions, a.label, settings=settings, model_hash=mhash)
    if not a.no_record:
        rec = append_record(rec, lines_by_run)
        print(f"recorded {rec['id']} in {os.path.join(RESULTS, 'results.jsonl')}")


if __name__ == "__main__":
    main()
