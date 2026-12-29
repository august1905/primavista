"""Learn the rhythm solver's costs and the bar confidence from N-best lists.

    python train/learn_costs.py --train lists.jsonl [--test bench_lists.jsonl]
                                [--l2 1.0] [--out primavista/models/costs.json]
                                [--conf-train lists2.jsonl] [--keep-weights]

The lists come from attribution.py --lists: per bar, the solver's readings
(cost features, cost, number of events read differently from the truth) and
the bar's confidence features with its exactness.

* Costs: an N-best reranker. A reading's cost is w . features; the
  probability of the readings of a bar is a softmax over -cost, and the loss
  is -log P(a right reading), summed over bars whose list holds one (the
  softmax's sharpness tau is learned with the weights), plus
  l2 * sum((w - hand) / max(1, hand))^2: the weights move from today's hand
  weights only as far as the data asks. Weights stay >= 0 (those set
  negative by hand stay <= 0) so the solver's search bounds hold.
* Bar confidence: logistic regression on the bar features (_bar_features),
  then an isotonic map fitted on held-out bars (calibration). Reported:
  expected calibration error, Brier score, and the share of wrong bars among
  the 10% least confident, against the solver's heuristic confidence.

--out writes {"weights": ..., "conf": ...}; costs.py loads it (the hand
weights stay the fallback for any weight not in it)."""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
from primavista import costs  # noqa: E402

CONF_FEATURES = ["events", "no_meter", "cost", "gap", "p_top", "unsolved", "misread", "dropped", "f_short",
                 "f_short_edge", "f_short_pickup", "f_early_end", "f_staff_incomplete", "f_gap", "f_late",
                 "f_column", "f_overfull", "f_split", "chains", "head_min", "head_mean", "pconf_min",
                 "pconf_mean", "notes", "staves", "heur", "meter_inferred"]


def load(paths):
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


# ----------------------------------------------------------------------------- reranker
def lists_matrix(recs, names):
    """[(F (n, k) features, good (n,) bool, bad counts)] of bars whose list
    holds a right reading and another."""
    idx = {k: i for i, k in enumerate(names)}
    out = []
    for r in recs:
        rd = r.get("readings")
        if not rd or len(rd) < 2 or not any(x["bad"] == 0 for x in rd):
            continue
        F = np.zeros((len(rd), len(names)))
        for i, x in enumerate(rd):
            for k, v in x["f"].items():
                if k in idx:
                    F[i, idx[k]] = v
        out.append((F, np.array([x["bad"] == 0 for x in rd]), np.array([x["bad"] for x in rd])))
    return out


def objective(x, lists, hand, scale, l2):
    """Listwise loss and its gradient. x = weights + [log tau]: a reading's
    probability is softmax(-tau * cost) over its bar's list (tau, learned,
    keeps the sharpness of the softmax apart from the weights' scale)."""
    w, lt = x[:-1], x[-1]
    tau = math.exp(lt)
    loss, gw, glt = 0.0, np.zeros_like(w), 0.0
    for F, good, _ in lists:
        s = -tau * (F @ w)
        m = s.max()
        e = np.exp(s - m)
        Z = e.sum()
        Zg = e[good].sum()
        loss += -(math.log(Zg) - math.log(Z))
        p = e / Z
        pg = np.where(good, e / Zg, 0.0)
        # d(-log Zg + log Z)/dw = tau (pg - p) . F   (ds/dw = -tau F)
        gw += tau * ((pg - p) @ F)
        glt += float((p - pg) @ s)
    d = (w - hand) / scale
    loss += float((l2 * d ** 2).sum())
    gw += 2 * l2 * d / scale
    return loss, np.append(gw, glt)


def top1(w, lists):
    """Share of bars whose cheapest reading is right, and the wrong events of
    the cheapest readings."""
    ok, bad = 0, 0
    for F, good, b in lists:
        i = int(np.argmin(F @ w))
        ok += bool(good[i])
        bad += int(b[i])
    return ok / max(1, len(lists)), bad


def fit_weights(lists, names, l2, l2_new=None):
    """l2: the pull toward the hand weights; l2_new (default l2): that of
    the features set 0 by hand (new ones, nothing to keep)."""
    from scipy.optimize import minimize
    hand = np.array([costs.HAND[k] for k in names], float)
    scale = np.maximum(1.0, np.abs(hand))
    l2 = np.where(hand == 0, l2 if l2_new is None else l2_new, l2)
    bounds = [(None, 0.0) if h < 0 else (0.0, None) for h in hand] + [(-5.0, 5.0)]
    r = minimize(objective, np.append(hand, 0.0), args=(lists, hand, scale, l2), jac=True, method="L-BFGS-B",
                 bounds=bounds, options={"maxiter": 1000})
    return r.x[:-1], r


# ----------------------------------------------------------------------------- confidence
def conf_xy(recs):
    X, y, h = [], [], []
    for r in recs:
        f = r.get("conf")
        if not f or r.get("exact") is None:
            continue
        X.append([float(f.get(k, 0.0)) for k in CONF_FEATURES])
        y.append(int(r["exact"]))
        h.append(float(r.get("heur", f.get("heur", 0.0))))
    return np.array(X), np.array(y), np.array(h)


def ece(p, y, bins=10):
    """Expected calibration error (equal-width bins)."""
    e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (p >= lo) & ((p < hi) if b < bins - 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def doubt_share(p, y, frac=0.10):
    """Share of the wrong bars found among the frac least confident bars."""
    n = max(1, int(round(frac * len(p))))
    order = np.argsort(p, kind="stable")
    wrong = (y == 0)
    return wrong[order[:n]].sum() / max(1, wrong.sum())


def conf_report(name, p, y):
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(1 - y, 1 - p) if 0 < y.sum() < len(y) else float("nan")
    print(f"  {name:28} ECE {ece(p, y):.4f}  Brier {np.mean((p - y) ** 2):.4f}  AUROC(wrong) {auc:.3f}  "
          f"wrong bars in the 10% most doubtful {doubt_share(p, y):.3f}")


def fit_conf(X, y, seed=0, C=0.01):
    """Logistic regression (fitted on 2/3 of the bars) + isotonic map (fitted
    on the other third). Returns the costs.json "conf" spec."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    a, b = idx[: 2 * len(y) // 3], idx[2 * len(y) // 3:]
    mu, sd = X[a].mean(0), X[a].std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    lr = LogisticRegression(C=C, max_iter=5000).fit((X[a] - mu) / sd, y[a])
    z = lr.decision_function((X[b] - mu) / sd)
    pb = 1 / (1 + np.exp(-z))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(pb, y[b])
    xs, ys = list(map(float, iso.X_thresholds_)), list(map(float, iso.y_thresholds_))
    return {"features": CONF_FEATURES, "mean": mu.tolist(), "scale": sd.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "iso_x": xs, "iso_y": ys}


def apply_conf(spec, X):
    costs.use_conf(spec)
    m = costs.conf_model()
    out = np.array([m(dict(zip(CONF_FEATURES, row))) for row in X])
    costs.use_conf(None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--l2-new", type=float, default=None, help="L2 of the features 0 by hand (default --l2)")
    ap.add_argument("--conf-train", nargs="*", default=None,
                    help="lists read with the learned weights, for the confidence (default: --train)")
    ap.add_argument("--keep-weights", action="store_true", help="only fit the confidence; keep the hand weights")
    ap.add_argument("--weights", help="a costs.json whose weights to keep (with --keep-weights)")
    ap.add_argument("--conf-c", type=float, default=0.01, help="inverse L2 strength of the confidence's regression")
    ap.add_argument("--out")
    a = ap.parse_args()
    costs.use(None)
    tr, te = load(a.train), load(a.test) if a.test else []
    names = [k for k in costs.NAMES]
    Ltr, Lte = lists_matrix(tr, names), lists_matrix(te, names)
    print(f"bars: train {len(tr)} ({len(Ltr)} with a right reading among >= 2), test {len(te)} ({len(Lte)})")
    hand = np.array([costs.HAND[k] for k in names], float)
    out = {}
    if a.weights:
        with open(a.weights, encoding="utf-8") as f:
            out["weights"] = json.load(f).get("weights", {})
    if not a.keep_weights and Ltr:
        w, res = fit_weights(Ltr, names, a.l2, a.l2_new)
        print(f"reranker: {res.message}  loss (tau 1) hand "
              f"{objective(np.append(hand, 0.0), Ltr, hand, np.maximum(1, abs(hand)), np.full(len(hand), a.l2))[0]:.1f}"
              f" -> {res.fun:.1f} (tau {math.exp(res.x[-1]):.2f})")
        for nm, L in (("train", Ltr), ("test", Lte)):
            if L:
                h1, hb = top1(hand, L)
                l1, lb = top1(w, L)
                print(f"  {nm}: top-1 right {h1:.4f} -> {l1:.4f}; wrong events {hb} -> {lb}")
        moved = sorted(((abs(w[i] - hand[i]), names[i], hand[i], w[i]) for i in range(len(names))), reverse=True)
        print("  largest moves: " + ", ".join(f"{n} {h:g}->{v:.2f}" for d, n, h, v in moved[:12] if d > 1e-3))
        out["weights"] = {n: round(float(v), 4) for n, v in zip(names, w)}
    ctr = load(a.conf_train) if a.conf_train else tr
    X, y, h = conf_xy(ctr)
    if len(y) > 50:
        spec = fit_conf(X, y, C=a.conf_c)
        out["conf"] = spec
        print(f"confidence: {len(y)} bars ({(1 - y.mean()):.3f} wrong)")
        if te:
            Xt, yt, ht = conf_xy(te)
            print(f" test bars {len(yt)} ({(1 - yt.mean()):.3f} wrong):")
            conf_report("heuristic (m.conf)", ht, yt)
            conf_report("calibrated", apply_conf(spec, Xt), yt)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
