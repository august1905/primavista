"""Fusion prototype: combine the sequence reader's reading with the detector +
solver reading bar by bar, and measure whether the fused reading beats both.

    python train/seq_fuse.py --set olimpic_dev --det <results>/<detector run> \
        --seq <results>/<seq run> --model seq.safetensors --out <results>/<fused run>

Both runs must have read the set with train/real_bench.py (the seq run with
--engine seq, which keeps <id>.tokens.json). Per system:

1. the detector's MusicXML is normalised and linearised exactly as the LMX
   scorer does; the sequence reading's best beam is the backbone;
2. bars of the two readings are aligned by dynamic programming on note
   agreement (pitch + onset);
3. for every aligned pair the choice "keep the sequence bar / take the
   detector bar" is made from: does each bar add up to the meter, how far do
   their notes agree, and how much the sequence model's log-probability of
   the whole system changes when the detector's bar is swapped in (a
   context-aware rescoring by the model);
4. rules: never swap (sequence alone), swap when only the detector's bar adds
   up, and a logistic rule fitted with folds grouped by piece (honest:
   each piece is scored by a rule fitted on other pieces; with too few
   labelled bars to fit one, the base reading is kept); plus the bar oracle:
   swaps kept one by one only where they lower the system's edit distance to
   the truth, so it is never worse than its base;
5. a sequence reading that ran into the length limit (runaway decoding, e.g.
   the same token repeated) is a failed reading: the detector's is used.

SER = sum of edits / sum of gold tokens over the set (as the LMX scorer).
The fused MusicXML goes to <out>/<set>/pred, so real_bench.py can score it
with the official tools: real_bench.py --run <fused run> --no-read.
"""
import argparse
import io
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

import numpy as np  # noqa: E402

import realbench_convert as conv  # noqa: E402
from primavista.seq import tokens as T  # noqa: E402
from primavista.seq.lmx import Linearizer  # noqa: E402


def linearize_prediction(path):
    """A reader's MusicXML -> LMX tokens, as train/realbench_lmx.py does."""
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            root = conv.normalize(ET.fromstring(f.read()))
        part = root.find("part")
        if part is None:
            return []
        lin = Linearizer(errout=io.StringIO(), fail_on_unknown_tokens=False)
        lin.process_part(part)
        return list(lin.output_tokens)
    except Exception:  # noqa: BLE001 - unreadable = empty, as the scorer counts it
        return []


def meters(bars):
    """The meter in force in each bar."""
    out, m = [], None
    for b in bars:
        tm = T.measure_timing(b, m)
        m = tm["meter"]
        out.append(m)
    return out


def arith_violations(tokens):
    """Bars of a reading whose length is wrong: the meter's length when a time
    signature is in force, else the length of the bar before (from the third
    bar on); the last bar may be short, the first may be a pickup. On OLiMPiC
    dev truth 1.4 % of bars break this rule (77 of 5,475)."""
    bars = T.split_measures(tokens)
    meter, lens, bad = None, [], 0
    for j, b in enumerate(bars):
        tm = T.measure_timing(b, meter)
        meter = tm["meter"] or meter
        L = tm["end"]
        ref = tm["full"] if tm["full"] else (lens[-1] if j >= 2 else None)
        last = j == len(bars) - 1
        if tm["neg"] or L == 0 or (ref is not None and j > 0 and (L > ref if last else L != ref)):
            bad += 1
        lens.append(L)
    return bad


def note_keys(bar, meter):
    return Counter((on, p) for on, p, acc, d in T.notes_of(bar, meter))


def agreement(a, b):
    """F1 of two bars' (onset, pitch) multisets; 1 when both are empty."""
    if not a and not b:
        return 1.0
    inter = sum((a & b).values())
    return 2 * inter / max(1, sum(a.values()) + sum(b.values()))


def align(A, B, cost):
    """Monotone alignment of bar lists A and B: [(i, j)] pairs, gaps cost 1."""
    n, m = len(A), len(B)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + cost(i - 1, j - 1))
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + cost(i - 1, j - 1):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


# ------------------------------------------------------------------ per item
def item_candidates(gold, det, seq, model_scores=None):
    """Bars and features of one system. model_scores(list of token lists) ->
    list of total log-probs (optional)."""
    G, Dt, S = T.split_measures(gold), T.split_measures(det), T.split_measures(seq)
    mG, mD, mS = meters(G), meters(Dt), meters(S)
    nG = [note_keys(b, m) for b, m in zip(G, mG)]
    nD = [note_keys(b, m) for b, m in zip(Dt, mD)]
    nS = [note_keys(b, m) for b, m in zip(S, mS)]
    pairs = align(S, Dt, lambda i, j: 1 - agreement(nS[i], nD[j]))
    gold_of = dict(align(S, G, lambda i, j: 1 - agreement(nS[i], nG[j])))
    pre = lambda t: t[:t.index("measure")] if "measure" in t else list(t)  # noqa: E731
    swaps = []
    for i, j in pairs:
        if S[i] == Dt[j]:
            continue
        swaps.append((i, j))
    lp0, lps = None, []
    if model_scores is not None and S:
        systems = [seq] + [T.join_measures(S[:i] + [Dt[j]] + S[i + 1:]) for i, j in swaps]
        res = model_scores(systems)
        lp0, lps = res[0], res[1:]
    rows = []
    for k, (i, j) in enumerate(swaps):
        tS, tD = T.measure_timing(S[i], mS[i - 1] if i else None), T.measure_timing(Dt[j], mD[j - 1] if j else None)
        f = {"seq_adds": float(tS["adds_up"]), "det_adds": float(tD["adds_up"]),
             "agree": agreement(nS[i], nD[j]),
             "len_ratio": len(Dt[j]) / max(1, len(S[i])),
             "dlp": (lps[k] - lp0) / max(1, len(Dt[j])) if lps else 0.0,
             "dlp_total": (lps[k] - lp0) if lps else 0.0}
        g = gold_of.get(i)
        label = None
        if g is not None:
            eS, eD = T.edit_distance(S[i], G[g]), T.edit_distance(Dt[j], G[g])
            label = {"eS": eS, "eD": eD}
        rows.append({"k": k, "i": i, "j": j, "f": f, "label": label})
    return {"S": S, "D": Dt, "rows": rows, "S_pre": pre(seq), "D_pre": pre(det)}


def fuse(c, choose, base="seq"):
    """base "seq": the sequence reading with the chosen detector bars swapped
    in; base "det": the detector's reading with the sequence bars swapped in
    where the detector's are not chosen. (Bars only one reading has are kept
    from the base.)"""
    if base == "det":
        D = list(c["D"])
        for r in c["rows"]:
            if not choose(r):
                D[r["j"]] = c["S"][r["i"]]
        return c.get("D_pre", []) + T.join_measures(D)
    S = list(c["S"])
    for r in c["rows"]:
        if choose(r):
            S[r["i"]] = c["D"][r["j"]]
    return c.get("S_pre", []) + T.join_measures(S)


def greedy_oracle(c, gold, base="seq"):
    """The bar oracle: starting from the base reading, each candidate swap is
    kept only if it lowers the system's edit distance to the truth. Never
    worse than the base (a per-bar label can be: bars of a long, wrong
    reading are aligned arbitrarily)."""
    keep_base = (lambda r: False) if base == "seq" else (lambda r: True)
    chosen = set()
    best = T.edit_distance(fuse(c, keep_base, base), gold)
    for k in range(len(c["rows"])):
        trial = chosen ^ {k}
        if base == "seq":
            ch = lambda r, t=trial: r["k"] in t  # noqa: E731
        else:
            ch = lambda r, t=trial: r["k"] not in t  # noqa: E731
        e = T.edit_distance(fuse(c, ch, base), gold)
        if e < best:
            best, chosen = e, trial
    return best


def runaway(tokens, cap):
    """A reading that filled the decoder's length limit did not finish."""
    return len(tokens) >= cap - 2


FEATS = ["seq_adds", "det_adds", "agree", "len_ratio", "dlp", "dlp_total"]


def fit_logistic(X, y, l2=1.0, iters=500, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return lambda x: 1 / (1 + np.exp(-(((np.asarray(x) - mu) / sd) @ w + b))), (w / sd).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="olimpic_dev")
    ap.add_argument("--data", default=os.path.join(os.environ.get("PRIMAVISTA_DATA", ""), "real_bench"))
    ap.add_argument("--det", required=True, help="results folder of the detector run")
    ap.add_argument("--seq", required=True, help="results folder of the seq run (--engine seq)")
    ap.add_argument("--model", help="the seq model, for context rescoring (optional)")
    ap.add_argument("--out", required=True, help="results folder of the fused run")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import real_bench as RB
    items = RB.load_items(os.path.abspath(a.data), a.set, 0, 0)
    det_pred = os.path.join(a.det, a.set, "pred")
    seq_pred = os.path.join(a.seq, a.set, "pred")
    items = [it for it in items if os.path.isfile(os.path.join(seq_pred, it["id"] + ".tokens.json"))
             and os.path.isfile(os.path.join(det_pred, it["id"] + ".musicxml"))]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(items)} items read by both", flush=True)

    scorer, cap = None, 1024
    if a.model:
        import torch
        from primavista import detections
        from primavista.seq import model as M, read as R
        torch.set_num_threads(a.threads)
        model = M.load(a.model, "cuda" if torch.cuda.is_available() else "cpu")
        cap = model.cfg.max_len
        dev = next(model.parameters()).device

    cands, golds, dets, seqs, seq_arith = [], [], [], [], []
    for n, it in enumerate(items):
        with open(it["lmx"], encoding="utf-8") as f:
            gold = f.read().split()
        det = linearize_prediction(os.path.join(det_pred, it["id"] + ".musicxml"))
        with open(os.path.join(seq_pred, it["id"] + ".tokens.json"), encoding="utf-8") as f:
            hyps = json.load(f)[0]
        seq = hyps[0]["tokens"].split() if hyps else []
        # among the N-best, the first whose bars add up (fewest violations)
        ranked = sorted(range(len(hyps)), key=lambda k: (arith_violations(hyps[k]["tokens"].split()), k))
        seq_arith.append(hyps[ranked[0]]["tokens"].split() if hyps else [])
        if a.model:
            gray = detections.read_gray(it["image"])
            try:
                crop, _ = R.system_crop(gray)
                img, mask = R.batch_images([R.to_input(crop, model.cfg)], model.cfg.height)
                img, mask = torch.from_numpy(img).to(dev), torch.from_numpy(mask).to(dev)

                def scorer(systems, img=img, mask=mask):
                    ids = [[T.TOK2ID[t] for t in s if t in T.TOK2ID][:model.cfg.max_len - 2] for s in systems]
                    return [lp for lp, _ in model.score(img, ids, mask)]
            except Exception:  # noqa: BLE001 - no crop: no rescoring for this item
                scorer = None
        cands.append(item_candidates(gold, det, seq, scorer))
        golds.append(gold)
        dets.append(det)
        seqs.append(seq)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(items)}", flush=True)

    def ser(preds):
        return 100.0 * sum(T.edit_distance(p, g) for p, g in zip(preds, golds)) / max(1, sum(map(len, golds)))

    res = {"items": len(items), "gold_tokens": sum(map(len, golds)),
           "detector": ser(dets), "seq": ser(seqs), "seq_nbest_arith": ser(seq_arith),
           "arith_bad_bars": {"gold": sum(map(arith_violations, golds)), "detector": sum(map(arith_violations, dets)),
                              "seq": sum(map(arith_violations, seqs))},
           "system_oracle": 100.0 * sum(min(T.edit_distance(d, g), T.edit_distance(s, g))
                                        for d, s, g in zip(dets, seqs, golds)) / max(1, sum(map(len, golds)))}
    res["swap_if_only_det_adds_up"] = ser([fuse(c, lambda r: r["f"]["det_adds"] > r["f"]["seq_adds"]) for c in cands])
    G = max(1, sum(map(len, golds)))
    res["bar_oracle"] = 100.0 * sum(greedy_oracle(c, g) for c, g in zip(cands, golds)) / G
    # logistic rule, folds grouped by piece
    piece = [it["id"].split("_")[0] for it in items]
    pieces = sorted(set(piece))
    random.Random(0).shuffle(pieces)
    fold_of = {p: k % a.folds for k, p in enumerate(pieces)}
    fused = [None] * len(items)
    fused_det = [None] * len(items)
    weights = []
    for k in range(a.folds):
        X, y = [], []
        for c, p in zip(cands, piece):
            if fold_of[p] == k:
                continue
            for r in c["rows"]:
                if r["label"] is not None and r["label"]["eD"] != r["label"]["eS"]:
                    X.append([r["f"][q] for q in FEATS])
                    y.append(float(r["label"]["eD"] < r["label"]["eS"]))
        prob = None                       # too few labelled bars: keep the base reading
        if len(set(y)) == 2:
            prob, w = fit_logistic(np.array(X), np.array(y))
            weights.append(dict(zip(FEATS, w)))
        for i, (c, p) in enumerate(zip(cands, piece)):
            if fold_of[p] != k:
                continue
            if runaway(seqs[i], cap):     # a failed sequence reading: the detector's
                fused[i] = fused_det[i] = dets[i]
            elif prob is None:
                fused[i], fused_det[i] = fuse(c, lambda r: False), fuse(c, lambda r: True, base="det")
            else:
                ch = (lambda r: float(prob([r["f"][q] for q in FEATS])) > 0.5)
                fused[i] = fuse(c, ch)
                fused_det[i] = fuse(c, ch, base="det")
    res["fused_logistic_cv"] = ser(fused)
    res["fused_logistic_cv_det_base"] = ser(fused_det)
    res["bar_oracle_det_base"] = 100.0 * sum(greedy_oracle(c, g, "det") for c, g in zip(cands, golds)) / G
    res["seq_runaway"] = sum(runaway(q, cap) for q in seqs)
    res["written"] = "seq base"
    if res["fused_logistic_cv_det_base"] < res["fused_logistic_cv"]:
        fused, res["written"] = fused_det, "det base"
    res["weights"] = weights
    res["swap_rows"] = sum(len(c["rows"]) for c in cands)
    res["rescored"] = bool(a.model)
    os.makedirs(os.path.join(a.out, a.set, "pred"), exist_ok=True)
    for it, toks in zip(items, fused):
        with open(os.path.join(a.out, a.set, "pred", it["id"] + ".musicxml"), "w", encoding="utf-8") as f:
            f.write(T.tokens_to_musicxml(toks))
    with open(os.path.join(a.out, f"fusion_{a.set}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
