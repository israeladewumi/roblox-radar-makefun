"""Iteration 2: richer features + model variants, LOSO-CV."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import game_features, week_features
from fit import score_of, DISC, S, KIT, IN, REF


def load_all2():
    data = []
    for i in range(1, 13):
        cid = f"p{i:02d}"
        snap = json.load(open(os.path.join(IN, cid + ".in")))
        ref = json.load(open(os.path.join(REF, cid + ".out")))
        wk = week_features(snap["games"])
        games = []
        for g in snap["games"]:
            f = game_features(g)
            f.update(wk)
            f["id"] = g["id"]
            f["y"] = 1 if g["id"] in set(ref["breakouts"]) else 0
            f["final"] = ref["outcomes"].get(g["id"])
            f["elig"] = g["visits"] < 25000
            games.append(f)
        # within-snapshot rank percentiles among eligible
        elig = [g for g in games if g["elig"]]
        for key in ("level", "slope", "favr", "sess", "last3"):
            vals = sorted(g[key] for g in elig)
            for g in games:
                g["pct_" + key] = sum(1 for v in vals if v <= g[key]) / max(1, len(vals))
        for g in games:
            # exponential-continuation projection with 10-day growth half-life damping
            lvl = max(g["fit_level"], 0.0)
            sl = g["slope"]
            tot = 0.0
            for t in range(1, 31):
                damp = 0.5 ** (t / 10.0)
                tot += lvl * math.exp(sl * t * damp) if sl > 0 else lvl * math.exp(sl * t)
            g["proj_margin"] = math.log(max(g["visits"] + tot, 1.0) / 100000.0)
            g["proj_margin_flat"] = math.log(max(g["visits"] + 30 * g["level"], 1.0) / 100000.0)
            g["slope_x_level"] = g["slope"] * g["log_level"]
            g["drift2"] = g["log_drift"] ** 2
            g["young"] = 1.0 if g["age"] <= 5 else 0.0
            g["young_level"] = g["young"] * g["log_lastday"]
        data.append((cid, games, set(ref["breakouts"])))
    return data


FEATS = ["log_level", "log_last3", "log_lastday", "slope", "slope_recent", "accel",
         "favr", "sess", "log_age", "log_visits", "spike_share", "cons",
         "recent_ratio", "n_nz", "log_need_ratio", "log_drift", "fav_per_recent",
         "slope_known", "pct_level", "pct_slope", "pct_favr", "pct_sess",
         "proj_margin", "proj_margin_flat", "slope_x_level", "drift2",
         "young", "young_level"]
INTER = [("slope", "favr"), ("slope", "log_drift"), ("log_level", "log_drift"),
         ("slope", "cons"), ("favr", "sess"), ("proj_margin", "log_drift"),
         ("slope", "pct_level")]


def design(rows, mu=None, sd=None):
    X = np.array([[r[k] for k in FEATS] for r in rows], dtype=float)
    inter = np.array([[r[a] * r[b] for a, b in INTER] for r in rows], dtype=float)
    X = np.hstack([X, inter])
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def fit_logistic(X, y, lam=3.0, iters=400, lr=0.3, w_pos=1.0):
    n, m = X.shape
    w = np.zeros(m)
    base = max(y.mean(), 1e-4)
    b = math.log(base / (1 - base))
    sw = np.where(y > 0.5, w_pos, 1.0)
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = X.T @ (sw * (p - y)) / sw.sum() + lam * w / n
        gb = (sw * (p - y)).sum() / sw.sum()
        w -= lr * gw
        b -= lr * gb
    return w, b


def fit_growth(rows, lam=30.0):
    sub = [r for r in rows if r["final"] is not None and r["level"] >= 5]
    X, mu, sd = design(sub)
    y = np.array([math.log((r["final"] - r["visits"]) / 30.0 + 1.0) - math.log(r["level"] + 1.0)
                  for r in sub])
    A = X.T @ X + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, X.T @ (y - y.mean()))
    b = float(y.mean())
    resid = y - (X @ w + b)
    sig = {}
    for lo, hi in [(-9, 0.03), (0.03, 0.1), (0.1, 9)]:
        rr = [resid[i] for i, r in enumerate(sub) if lo <= r["slope"] < hi]
        sig[(lo, hi)] = float(np.std(rr)) if len(rr) > 20 else float(np.std(resid))
    return w, b, mu, sd, sig


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def growth_probs(rows, model):
    w, b, mu, sd, sig = model
    X, _, _ = design(rows, mu, sd)
    yhat = X @ w + b
    out = []
    for r, yh in zip(rows, yhat):
        fut_daily = math.exp(math.log(r["level"] + 1.0) + yh) - 1.0
        total = r["visits"] + 30.0 * max(fut_daily, 0.0)
        margin = math.log(max(total, 1.0) / 100000.0)
        s = sig[(-9, 0.03)] if r["slope"] < 0.03 else sig[(0.03, 0.1)] if r["slope"] < 0.1 else sig[(0.1, 9)]
        out.append(phi(margin / max(s, 0.3)))
    return out


def choose_k(probs_sorted, drift=1.0, mc=6000, seed=7):
    rng = np.random.default_rng(seed)
    ps = np.array([min(max(p, 0.0), 0.999) for p in probs_sorted[:40]])
    if len(ps) == 0:
        return 0
    draws = (rng.random((mc, len(ps))) < ps[None, :]).astype(float)
    tail_mean = sum(probs_sorted[40:])
    tail = rng.poisson(tail_mean, size=mc) if tail_mean > 0 else np.zeros(mc)
    tcount = draws.sum(axis=1) + tail
    # week-kind prior on P(nothing): drift <=0.87 strongly suggests nothing-week
    p0_prior = 1.0 / (1.0 + math.exp((drift - 0.885) / 0.012))
    p0 = max(float((tcount == 0).mean()), 0.85 * p0_prior)
    best_k, best_e = 0, p0
    disc = np.array(DISC)
    # if nothing-week likely, expected score of picks scales down
    scale = 1.0 - 0.85 * p0_prior
    for k in range(1, 11):
        num = draws[:, :k] @ disc[:k]
        den = np.array([S[max(k, min(int(t), 10))] for t in tcount])
        e = float((num / den).mean()) * scale
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def evaluate(data, kind, lam=3.0, w_pos=1.0, verbose=False):
    total_pts = 0
    scores = []
    for held in range(len(data)):
        train = [g for j, (_, gs, _) in enumerate(data) if j != held for g in gs]
        cid, games, T = data[held]
        elig = [g for g in games if g["elig"]]
        drift = elig[0]["drift"] if elig else 1.0
        tr = [g for g in train if g["elig"]]
        X, mu, sd = design(tr)
        y = np.array([g["y"] for g in tr], dtype=float)
        w, b = fit_logistic(X, y, lam=lam, w_pos=w_pos)
        Xte, _, _ = design(elig, mu, sd)
        pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
        pg = growth_probs(elig, fit_growth(train))
        if kind == "logistic":
            probs = pl
        elif kind == "growth":
            probs = pg
        elif kind == "blend":
            probs = [math.sqrt(max(a, 1e-9) * max(c, 1e-9)) for a, c in zip(pl, pg)]
        elif kind == "blend_rank":
            rl = {i: r for r, i in enumerate(sorted(range(len(pl)), key=lambda i: -pl[i]))}
            rg = {i: r for r, i in enumerate(sorted(range(len(pg)), key=lambda i: -pg[i]))}
            probs = [1.0 / (1 + rl[i] + rg[i]) for i in range(len(pl))]
            # rescale to prob-like for k choice: use blend probs sorted by rank order
            order = sorted(range(len(elig)), key=lambda i: -probs[i])
            pb = [math.sqrt(max(pl[i], 1e-9) * max(pg[i], 1e-9)) for i in order]
            ranked = [elig[i]["id"] for i in order]
            k = choose_k(pb, drift)
            picks = ranked[:k]
            sc = score_of(picks, T)
            pts = sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)
            total_pts += pts
            scores.append(sc)
            if verbose:
                print(f"  {cid}: |T|={len(T)} k={k} score={sc:.3f} pts={pts}")
            continue
        order = sorted(range(len(elig)), key=lambda i: -probs[i])
        ranked = [elig[i]["id"] for i in order]
        psorted = [probs[i] for i in order]
        k = choose_k(psorted, drift)
        picks = ranked[:k]
        sc = score_of(picks, T)
        pts = sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)
        total_pts += pts
        scores.append(sc)
        if verbose:
            print(f"  {cid}: |T|={len(T)} k={k} score={sc:.3f} pts={pts} top_p={psorted[0]:.3f}")
    return total_pts, scores


if __name__ == "__main__":
    data = load_all2()
    for kind, lam, wp in [("logistic", 3.0, 1.0), ("growth", 3.0, 1.0),
                          ("blend", 3.0, 1.0), ("blend", 1.0, 1.0),
                          ("blend", 10.0, 1.0), ("blend", 3.0, 3.0),
                          ("blend_rank", 3.0, 1.0)]:
        pts, sc = evaluate(data, kind, lam, wp, verbose=(kind == "blend" and lam == 3.0 and wp == 1.0))
        print(f"{kind} lam={lam} wpos={wp}: bar-passes={pts} mean={np.mean(sc):.3f} scores={[round(s,2) for s in sc]}")
