"""Learned bar selector for the fused reading: for every bar where the sequence
reader and the detector + solver read differently, which of the two to keep.

    python train/bar_select.py --rows rows.jsonl --seq <seq run>/<set>/pred \
        --det-bars <detector run>/<set>/pred --out sel.json [--write <run>]

--rows comes from train/seq_fuse.py --rows (one line per aligned bar where
the readings differ: the bar indices, the fusion features, among them the
sequence model's log-probability change when the detector's bar is swapped in,
the edit distance of each bar to the aligned true bar, and the bars' tokens).
Added here, per bar:

- the sequence reader's own doubt: whether its other beams (the N-best in
  <id>.tokens.json) read the bar the same, or as the detector does, and the
  log-probability margin of its best reading over the next;
- the solver's view of the detector's bar (<id>.bars.json, written beside
  the detector's MusicXML by a reading that keeps them): cost, calibrated
  bar confidence, gap to the next reading and the bar features behind the
  confidence (dropped and unread events, short or overfull voices, ...);
- the bars' shape: notes, rests, chords, voices, tuplets, accidentals.

The selector is fitted on bars where the two readings are not equally far
from the truth (weight: how much farther), with folds grouped by piece: each
piece is read with a selector fitted on the other pieces. Reported, as the
LMX scorer counts (edits / gold tokens over the set): the sequence reading,
the swap rule (the detector's bar where only it adds up), the learned
selectors, and the bar label oracle; paired by piece against the swap rule
(--pair compares any two). --ablate refits the trees without each feature
group.

A set measured once (a test set) is never fitted on: --save writes the
--choose selector, fitted on every labelled bar of the fitting set, as plain
JSON (Saved applies it with numpy only), and --load applies that file to the
set (--models "" fits nothing there). --fit-from fits on another set in the
same run.

Measured (31 Dec 2026; pilot sequence reader + detector r3; SER, lower is
better). OLiMPiC dev, 5 folds by piece: swap 12.11, trees 11.27 (paired
-0.84, CI -1.10..-0.60), bar oracle 9.75; the sequence model's log-prob of
the detector's bar is worth 0.48 of that, the solver's per-bar features
nothing (+0.03, CI -0.09..+0.15: left out). olimpic_test, measured once with
the trees fitted on all of dev (55 features, saved JSON): 11.45 vs swap 12.39
(paired by piece -0.93, CI -1.45..-0.49; 479 systems better, 250 worse); on
the 1,422 systems sharing little with any training score 11.50 vs 12.44
(-0.94, CI -1.48..-0.49).
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

import numpy as np  # noqa: E402

from primavista.seq import tokens as T  # noqa: E402

SWAP = "swap"
ROW_FEATS = ["seq_adds", "det_adds", "agree", "len_ratio", "dlp", "dlp_total"]


# ------------------------------------------------------------------ bar shape
def shape(bar):
    """Counts of a bar's note groups: notes, rests, chord notes, voices,
    tuplet notes, accidentals, backups, tokens."""
    gs = T.note_groups(bar)
    out = Counter()
    voices = set()
    for g in gs:
        k = g["kind"]
        if k == "attr" or k is None:
            continue
        if g.get("voice"):
            voices.add(g["voice"])
        if k == "backup":
            out["backup"] += 1
        elif k == "forward":
            out["forward"] += 1
        elif k == "rest":
            out["rest"] += 1
        else:
            out["note"] += 1
            if "chord" in g["prefixes"]:
                out["chord"] += 1
            if any(s in T.ACCIDENTALS for s in g["suffixes"]):
                out["acc"] += 1
            if "grace" in g["prefixes"] or "grace:slash" in g["prefixes"]:
                out["grace"] += 1
        if any(s in T.TMOD for s in g["suffixes"]):
            out["tup"] += 1
    out["voices"] = len(voices)
    out["tokens"] = len(bar)
    return out


# feature groups (names or name prefixes), for --ablate
GROUPS = {"fusion": ["seq_adds", "det_adds", "agree", "len_ratio"], "lp": ["dlp", "dlp_total"],
          "beams": ["beam_", "lp_margin", "lp_per_tok"], "timing": ["seq_end", "det_end", "seq_off", "det_off",
                                                                   "seq_ok", "det_ok", "pitch_agree", "onset_agree",
                                                                   "dur_agree"],
          "shape": ["seq_note", "seq_rest", "seq_chord", "seq_voices", "seq_tup", "seq_acc", "seq_backup",
                    "seq_grace", "seq_tokens", "det_note", "det_rest", "det_chord", "det_voices", "det_tup",
                    "det_acc", "det_backup", "det_grace", "det_tokens", "d_"],
          "solver": ["has_solver", "s_", "sf_"], "system": ["sys_"], "position": ["first", "last"]}
SHAPE_KEYS = ["note", "rest", "chord", "voices", "tup", "acc", "backup", "grace", "tokens"]


# ------------------------------------------------------------------ seq beams
def _align_eq(A, B):
    """Monotone alignment of bar lists by equality (gaps cost 1, mismatch 1):
    {index in A: index in B}."""
    n, m = len(A), len(B)
    if n == m:
        return {i: i for i in range(n)}
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (A[i - 1] != B[j - 1]))
    out, i, j = {}, n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (A[i - 1] != B[j - 1]):
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def beam_info(hyps):
    """The best beam's bars, and for each other beam its bars aligned to them."""
    if not hyps:
        return [], [], []
    S = T.split_measures(hyps[0]["tokens"].split())
    others = []
    for h in hyps[1:]:
        B = T.split_measures(h["tokens"].split())
        others.append((B, _align_eq(S, B)))
    lps = [float(h.get("logp", 0.0)) for h in hyps]
    return S, others, lps


# ------------------------------------------------------------------ features
def det_bar_feats(bars, j):
    """The solver's view of the detector's bar j (bars: <id>.bars.json)."""
    if not bars or j >= len(bars):
        return {"has_solver": 0.0}
    b = bars[j]
    cost = b.get("cost") or 0.0
    alts = [a for a in (b.get("alts") or []) if a is not None]
    f = {"has_solver": 1.0, "s_cost": float(cost), "s_conf": float(b.get("conf") or 0.0),
         "s_heur": float(b.get("heur") or 0.0), "s_nread": float(b.get("n_read") or 0),
         "s_altgap": float(min(alts) - cost) if alts else 20.0,
         "s_unsolved": float("unsolved" in (b.get("status") or "")),
         "s_pickup": float(bool(b.get("pickup")))}
    for k, v in (b.get("feat") or {}).items():
        if v is not None and k not in ("cost", "heur"):
            f["sf_" + k] = float(v)
    return f


def _f1(a, b):
    if not a and not b:
        return 1.0
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def timing_feats(sb, db, mode):
    """How long each bar runs (quarters) against the system's usual bar
    length, and how far the two agree on pitches alone and on onsets alone."""
    f = {}
    ns, nd = [], []
    for tag, bar in (("seq", sb), ("det", db)):
        try:
            tm = T.measure_timing(bar)
            end, ok = float(tm["end"]), True
            notes = T.notes_of(bar)
        except Exception:  # noqa: BLE001 - an unreadable bar
            end, ok, notes = 0.0, False, []
        f[tag + "_end"] = end
        f[tag + "_off"] = abs(end - mode) if mode else 0.0
        f[tag + "_ok"] = float(ok)
        (ns if tag == "seq" else nd).extend(notes)
    f["pitch_agree"] = _f1(Counter(p for _, p, _, _ in ns), Counter(p for _, p, _, _ in nd))
    f["onset_agree"] = _f1(Counter(o for o, _, _, _ in ns), Counter(o for o, _, _, _ in nd))
    f["dur_agree"] = _f1(Counter((o, d) for o, _, _, d in ns), Counter((o, d) for o, _, _, d in nd))
    return f


def bar_mode(S):
    """The most common bar length of a reading (quarters), 0 if none."""
    ends = []
    for b in S:
        try:
            ends.append(float(T.measure_timing(b)["end"]))
        except Exception:  # noqa: BLE001
            pass
    return Counter(ends).most_common(1)[0][0] if ends else 0.0


def row_feats(r, S, others, lps, bars, mode=0.0):
    f = {k: float(r["f"].get(k, 0.0)) for k in ROW_FEATS}
    i, j = r["i"], r["j"]
    sb, db = r["seq_bar"].split(), r["det_bar"].split()
    f.update(timing_feats(sb, db, mode))
    # the sequence reader's other beams on this bar
    keep = det = 0
    for B, al in others:
        k = al.get(i)
        if k is None:
            continue
        keep += B[k] == sb
        det += B[k] == db
    n = max(1, len(others))
    f["beam_keep"] = keep / n
    f["beam_det"] = det / n
    f["beam_n"] = float(len(others))
    f["lp_margin"] = (lps[0] - lps[1]) if len(lps) > 1 else 10.0
    f["lp_per_tok"] = lps[0] / max(1, sum(len(b) for b in S)) if lps else 0.0
    f["first"] = float(i == 0)
    f["last"] = float(i == len(S) - 1)
    hs, hd = shape(sb), shape(db)
    for k in SHAPE_KEYS:
        f["seq_" + k] = float(hs[k])
        f["det_" + k] = float(hd[k])
        f["d_" + k] = float(hd[k] - hs[k])
    f.update(det_bar_feats(bars, j))
    return f


# ------------------------------------------------------------------ models
class Logistic:
    """L2 logistic regression on standardised features (weighted)."""

    def __init__(self, feats, l2=1.0):
        self.feats, self.l2 = feats, l2

    def fit(self, X, y, w):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.m = LogisticRegression(C=1.0 / self.l2, max_iter=2000)
        self.m.fit((X - self.mu) / self.sd, y, sample_weight=w)
        return self

    def prob(self, X):
        return self.m.predict_proba((X - self.mu) / self.sd)[:, 1]

    def params(self):
        return {"kind": "logistic", "feats": self.feats, "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                "w": self.m.coef_[0].tolist(), "b": float(self.m.intercept_[0])}


class Trees:
    """Gradient-boosted trees (weighted), shallow and few: ~4k labelled bars."""

    def __init__(self, feats):
        self.feats = feats

    def fit(self, X, y, w):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        self.m.fit(X, y, sample_weight=w)
        return self

    def prob(self, X):
        return self.m.predict_proba(X)[:, 1]

    def params(self):
        """The fitted trees as plain lists (Saved reads them back without
        scikit-learn): per tree its nodes [feature, threshold, NaN goes left,
        left, right, leaf, value]; probability = sigmoid(baseline + leaves)."""
        trees = []
        for it in self.m._predictors:
            for pr in it:
                trees.append([[int(n["feature_idx"]), float(n["num_threshold"]), bool(n["missing_go_to_left"]),
                               int(n["left"]), int(n["right"]), bool(n["is_leaf"]), float(n["value"])]
                              for n in pr.nodes])
        return {"kind": "trees", "feats": self.feats, "baseline": float(np.ravel(self.m._baseline_prediction)[0]),
                "trees": trees}


class Saved:
    """A selector saved by --save (Trees.params / Logistic.params), applied
    with numpy only."""

    def __init__(self, d):
        self.d, self.feats = d, d["feats"]

    def raw(self, x):
        d = self.d
        if d["kind"] == "logistic":
            z = (np.asarray(x) - np.asarray(d["mu"])) / np.asarray(d["sd"])
            return float(z @ np.asarray(d["w"]) + d["b"])
        t = d["baseline"]
        for nodes in d["trees"]:
            k = 0
            while not nodes[k][5]:
                f, thr, nan_left, left, right = nodes[k][:5]
                v = x[f]
                k = (left if nan_left else right) if v != v else (left if v <= thr else right)
            t += nodes[k][6]
        return t

    def prob(self, X):
        return np.array([1.0 / (1.0 + np.exp(-self.raw(x))) for x in np.asarray(X, dtype=np.float64)])


def matrix(rows, feats):
    return np.array([[r["x"].get(q, 0.0) for q in feats] for r in rows], dtype=np.float64)


def labelled(rows):
    return [r for r in rows if r["label"] is not None and r["label"]["eD"] != r["label"]["eS"]]


# ------------------------------------------------------------------ scoring
def fused_tokens(sysinfo, take):
    """The sequence reading with the detector's bar swapped in where take(row)."""
    S = list(sysinfo["S"])
    for r in sysinfo["rows"]:
        if take(r):
            S[r["i"]] = r["det_bar"].split()
    return sysinfo["S_pre"] + T.join_measures(S)


def paired(edits_a, edits_b, golds, pieces, n=2000, seed=0):
    """Bootstrap by piece of SER(b) - SER(a): (diff, lo, hi), in points."""
    by = defaultdict(lambda: [0, 0, 0])
    for ea, eb, g, p in zip(edits_a, edits_b, golds, pieces):
        by[p][0] += ea
        by[p][1] += eb
        by[p][2] += g
    P = list(by.values())
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [P[rng.randrange(len(P))] for _ in P]
        g = sum(x[2] for x in s)
        diffs.append(100.0 * (sum(x[1] for x in s) - sum(x[0] for x in s)) / max(1, g))
    diffs.sort()
    g = sum(x[2] for x in P)
    d = 100.0 * (sum(x[1] for x in P) - sum(x[0] for x in P)) / max(1, g)
    return round(d, 3), round(diffs[int(0.025 * n)], 3), round(diffs[int(0.975 * n)], 3)


def load_systems(data, set_name, rows_path, seq_dir, bars_dir):
    """Every system the sequence run read, with its rows (bars where the
    readings differ) and their features."""
    import real_bench as RB
    items = {it["id"]: it for it in RB.load_items(os.path.abspath(data), set_name, 0, 0)}
    rows_by = defaultdict(list)
    with open(rows_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows_by[r["id"]].append(r)
    ids = sorted(i for i in items if os.path.isfile(os.path.join(seq_dir, i + ".tokens.json")))
    systems = []
    for sid in ids:
        with open(os.path.join(seq_dir, sid + ".tokens.json"), encoding="utf-8") as f:
            hyps = json.load(f)[0]
        S, others, lps = beam_info(hyps)
        seq = hyps[0]["tokens"].split() if hyps else []
        pre = seq[:seq.index("measure")] if "measure" in seq else list(seq)
        bars = None
        if bars_dir:
            p = os.path.join(bars_dir, sid + ".bars.json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    bars = json.load(f)
        with open(items[sid]["lmx"], encoding="utf-8") as f:
            gold = f.read().split()
        rows = rows_by.get(sid, [])
        mode = bar_mode(S) if rows else 0.0
        for r in rows:
            r["x"] = row_feats(r, S, others, lps, bars, mode)
        # the system as a whole: how many bars the readings differ in, and
        # how often each reading's differing bars add up there
        if rows:
            sysf = {"sys_differ": len(rows) / max(1, len(S)), "sys_rows": float(len(rows)),
                    "sys_seq_adds": sum(r["f"].get("seq_adds", 0.0) for r in rows) / len(rows),
                    "sys_det_adds": sum(r["f"].get("det_adds", 0.0) for r in rows) / len(rows),
                    "sys_agree": sum(r["f"].get("agree", 0.0) for r in rows) / len(rows)}
            for r in rows:
                r["x"].update(sysf)
        systems.append({"id": sid, "piece": sid.split("_")[0], "S": S, "S_pre": pre, "rows": rows,
                        "gold": gold, "seq": seq})
    return systems


def fit(make, rows):
    """A selector fitted on the labelled rows (weight: how much worse the
    wrong bar is)."""
    train = labelled(rows)
    m = make()
    y = np.array([float(r["label"]["eD"] < r["label"]["eS"]) for r in train])
    w = np.array([abs(r["label"]["eD"] - r["label"]["eS"]) for r in train], dtype=np.float64)
    return m.fit(matrix(train, m.feats), y, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="olimpic_dev")
    ap.add_argument("--data", default=os.path.join(os.environ.get("PRIMAVISTA_DATA", ""), "real_bench"))
    ap.add_argument("--rows", required=True, help="seq_fuse.py --rows output")
    ap.add_argument("--seq", required=True, help="the sequence run's pred folder (<id>.tokens.json)")
    ap.add_argument("--det-bars", help="folder of the detector's <id>.bars.json (solver features)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--exclude", help="ids to leave out of the report (one per line), e.g. contaminated items")
    ap.add_argument("--out", required=True, help="summary JSON")
    ap.add_argument("--write", help="results folder: write the chosen selector's fused MusicXML there")
    ap.add_argument("--choose", default="trees_all", help="which reading --write writes")
    ap.add_argument("--dump", help="write every bar's features, cross-validated probabilities and label here")
    ap.add_argument("--ablate", action="store_true", help="also fit the trees without each feature group")
    ap.add_argument("--save", help="write the --choose selector, fitted on every labelled bar of the fitting "
                                   "set, to this JSON")
    ap.add_argument("--load", action="append", default=[], metavar="[NAME=]PATH",
                    help="apply a selector saved by --save (no fitting) as the reading NAME (default 'loaded', "
                         "then 'loaded2', ...); repeatable, to pair two frozen selectors on one set")
    ap.add_argument("--pair", action="append", default=[], metavar="A:B",
                    help="also compare reading B with reading A, paired by piece (repeatable)")
    ap.add_argument("--models", help="fit only these selectors (comma-separated), e.g. the one frozen for a test "
                                     "set; seq, swap and the label oracle are always scored")
    ap.add_argument("--fit-from", nargs=4, metavar=("SET", "ROWS", "SEQ", "DET_BARS"),
                    help="fit every selector on all of another set (olimpic_dev) and apply it to --set "
                         "(a test set, measured once): no fitting on --set")
    a = ap.parse_args()
    systems = load_systems(a.data, a.set, a.rows, a.seq, a.det_bars)
    allrows = [r for s in systems for r in s["rows"]]
    feats_all = sorted({k for r in allrows for k in r["x"]})
    feats_noseq = [k for k in feats_all if k not in ("dlp", "dlp_total")]
    print(f"{len(systems)} systems, {len(allrows)} bars where the readings differ, "
          f"{len(labelled(allrows))} labelled, {len(feats_all)} features", flush=True)

    fit_rows = None
    if a.fit_from:
        fs, fr, fq, fb = a.fit_from
        fit_rows = [r for s_ in load_systems(a.data, fs, fr, fq, fb) for r in s_["rows"]]
        feats_all = sorted({k for r in fit_rows for k in r["x"]})
        feats_noseq = [k for k in feats_all if k not in ("dlp", "dlp_total")]
        print(f"fitted on {fs}: {len(labelled(fit_rows))} labelled bars", flush=True)
    pieces = sorted({s["piece"] for s in systems})
    random.Random(0).shuffle(pieces)
    fold_of = {p: k % a.folds for k, p in enumerate(pieces)}
    models = {"logit6": lambda: Logistic(ROW_FEATS), "logit_all": lambda: Logistic(feats_all),
              "trees_all": lambda: Trees(feats_all), "trees_nolp": lambda: Trees(feats_noseq)}
    if a.ablate:                          # trees without one group of features at a time
        for gname, pref in GROUPS.items():
            fs = [q for q in feats_all if not any(q == p_ or q.startswith(p_) for p_ in pref)]
            if len(fs) < len(feats_all):
                models["trees_no_" + gname] = (lambda fs=fs: Trees(fs))
    all_models = dict(models)
    if a.models is not None:
        want = [n for n in a.models.split(",") if n]
        unknown = [n for n in want if n not in models]
        if unknown:
            raise SystemExit(f"unknown selectors {unknown}: {sorted(models)}")
        models = {n: models[n] for n in want}
    loaded = []
    for k, spec in enumerate(a.load):
        name, path = spec.split("=", 1) if "=" in spec else ("loaded" if k == 0 else f"loaded{k + 1}", spec)
        with open(path, encoding="utf-8") as f:
            saved = Saved(json.load(f))
        for r, q in zip(allrows, saved.prob(matrix(allrows, saved.feats))):
            r.setdefault("p", {})[name] = float(q)
        loaded.append(name)
    if a.save:
        m = fit(all_models[a.choose], fit_rows if fit_rows is not None else allrows)
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(dict(m.params(), name=a.choose, fitted_on=(a.fit_from[0] if a.fit_from else a.set),
                           labelled=len(labelled(fit_rows if fit_rows is not None else allrows))), f)
        print("saved", a.choose, "to", a.save, flush=True)
    for name, make in models.items():
        # folds by piece; fitted on another set: one "fold", all of this set
        for k in ([None] if fit_rows is not None else range(a.folds)):
            if k is None:
                test, m = allrows, fit(make, fit_rows)
            else:
                test = [r for s in systems if fold_of[s["piece"]] == k for r in s["rows"]]
                if not test:
                    continue
                m = fit(make, [r for s in systems if fold_of[s["piece"]] != k for r in s["rows"]])
            if not test:
                continue
            p = m.prob(matrix(test, m.feats))
            for r, q in zip(test, p):
                r.setdefault("p", {})[name] = float(q)

    readings = {
        "seq": lambda r: False,
        SWAP: lambda r: r["f"]["det_adds"] > r["f"]["seq_adds"],
        "label_oracle": lambda r: r["label"] is not None and r["label"]["eD"] < r["label"]["eS"],
    }
    for name in list(models) + loaded:
        readings[name] = (lambda r, n=name: r.get("p", {}).get(n, 0.0) > 0.5)
    excl = set()
    if a.exclude:
        with open(a.exclude, encoding="utf-8") as f:
            excl = set(f.read().split())
    golds = [len(s["gold"]) for s in systems]
    pcs = [s["piece"] for s in systems]
    keep = [s["id"] not in excl for s in systems]
    edits = {}
    for name, take in readings.items():
        edits[name] = [T.edit_distance(fused_tokens(s, take), s["gold"]) for s in systems]
        print(f"  {name}: {100.0 * sum(edits[name]) / sum(golds):.3f}", flush=True)
    res = {"set": a.set, "systems": len(systems), "bars_differ": len(allrows), "labelled": len(labelled(allrows)),
           "folds": a.folds, "features": feats_all, "ser": {}, "ser_kept": {}, "vs_swap": {}, "vs_swap_kept": {}}
    G, Gk = sum(golds), sum(g for g, k in zip(golds, keep) if k)
    for name, e in edits.items():
        res["ser"][name] = round(100.0 * sum(e) / G, 3)
        res["ser_kept"][name] = round(100.0 * sum(x for x, k in zip(e, keep) if k) / max(1, Gk), 3)
        if name != SWAP:
            res["vs_swap"][name] = paired(edits[SWAP], e, golds, pcs)
            res["vs_swap_kept"][name] = paired([x for x, k in zip(edits[SWAP], keep) if k],
                                               [x for x, k in zip(e, keep) if k],
                                               [g for g, k in zip(golds, keep) if k],
                                               [p for p, k in zip(pcs, keep) if k])
    res["pairs"] = {}
    for pr in a.pair:
        x, y = pr.split(":")
        res["pairs"][pr] = {"all": paired(edits[x], edits[y], golds, pcs),
                            "kept": paired([e for e, k in zip(edits[x], keep) if k], [e for e, k in zip(edits[y], keep) if k],
                                           [g for g, k in zip(golds, keep) if k], [p for p, k in zip(pcs, keep) if k])}
    # choice accuracy on labelled bars, weighted by what a wrong choice costs
    lab = labelled(allrows)
    res["choice"] = {}
    for name, take in readings.items():
        good = sum(abs(r["label"]["eD"] - r["label"]["eS"]) for r in lab
                   if take(r) == (r["label"]["eD"] < r["label"]["eS"]))
        res["choice"][name] = round(good / max(1, sum(abs(r["label"]["eD"] - r["label"]["eS"]) for r in lab)), 4)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    if a.dump:
        with open(a.dump, "w", encoding="utf-8", newline="\n") as f:
            for r in allrows:
                f.write(json.dumps({k: r.get(k) for k in ("id", "i", "j", "x", "p", "label", "seq_bar", "det_bar",
                                                          "gold_bar")}) + "\n")
    print(json.dumps({k: res[k] for k in ("ser", "ser_kept", "vs_swap", "vs_swap_kept", "pairs", "choice")}, indent=1))
    if a.write:
        os.makedirs(os.path.join(a.write, a.set, "pred"), exist_ok=True)
        take = readings[a.choose]
        for s in systems:
            with open(os.path.join(a.write, a.set, "pred", s["id"] + ".musicxml"), "w", encoding="utf-8") as f:
                f.write(T.tokens_to_musicxml(fused_tokens(s, take)))


if __name__ == "__main__":
    main()
