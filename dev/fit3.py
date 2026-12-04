"""Iteration 3: velocity features, calibrated blend, expected-points k choice."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import game_features, week_features
from fit import score_of, DISC, S, IN, REF


def load_all3():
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
        elig = [g for g in games if g["elig"]]
        for key in ("level", "slope", "favr", "sess", "last3"):
            vals = sorted(g[key] for g in elig)
            for g in games:
                g["pct_" + key] = sum(1 for v in vals if v <= g[key]) / max(1, len(vals))
        for g in games:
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
            g["log_vel"] = math.log1p(g["visits"] / max(g["age"], 1.0))
            g["log_sum14_nz"] = math.log1p(g["sum14"] / max(g["n_nz"], 1.0))
            g["lastday_share"] = g["lastday"] / g["sum14"] if g["sum14"] > 0 else 0.0
            g["slope_pos"] = max(g["slope"], 0.0)
            g["slope_neg"] = min(g["slope"], 0.0)
            g["sess_x_slope"] = g["sess"] * g["slope_pos"]
            g["favr_x_slope"] = g["favr"] * g["slope_pos"]
        data.append((cid, games, set(ref["breakouts"])))
    return data


FEATS = ["log_level", "log_last3", "log_lastday", "slope", "slope_recent", "accel",
         "favr", "sess", "log_age", "log_visits", "spike_share", "cons",
         "recent_ratio", "n_nz", "log_need_ratio", "log_drift", "fav_per_recent",
         "slope_known", "pct_level", "pct_slope", "pct_favr", "pct_sess",
         "proj_margin", "proj_margin_flat", "slope_x_level", "drift2",
         "young", "young_level", "log_vel", "log_sum14_nz", "lastday_share",
         "slope_pos", "slope_neg", "sess_x_slope", "favr_x_slope"]
INTER = [("slope", "favr"), ("slope", "log_drift"), ("log_level", "log_drift"),
         ("slope", "cons"), ("favr", "sess"), ("proj_margin", "log_drift"),
         ("slope", "pct_level"), ("log_vel", "young")]


def design(rows, mu=None, sd=None):
    X = np.array([[r[k] for k in FEATS] for r in rows], dtype=float)
    inter = np.array([[r[a] * r[b] for a, b in INTER] for r in rows], dtype=float)
    X = np.hstack([X, inter])
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def fit_logistic(X, y, lam=3.0, iters=500, lr=0.3, w_pos=3.0):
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


def fit_growth(rows, lam=30.0, vmax=60000):
    sub = [r for r in rows if r["final"] is not None and r["level"] >= 5 and r["visits"] < vmax]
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


def calibrate(ps, ys):
    """Fit logit shift/scale (a*logit+b) minimising logloss on train."""
    ps = np.clip(np.array(ps), 1e-6, 1 - 1e-6)
    z = np.log(ps / (1 - ps))
    best = (1e18, 1.0, 0.0)
    for a in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5):
        for b in (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9):
            p = 1 / (1 + np.exp(-(a * z + b)))
            ll = -np.mean(ys * np.log(p + 1e-12) + (1 - ys) * np.log(1 - p + 1e-12))
            if ll < best[0]:
                best = (ll, a, b)
    return best[1], best[2]


def choose_k_points(probs_sorted, drift=1.0, mc=8000, seed=7):
    """Maximise expected hidden points: breakout test 6pts at uniform bar in
    {0.2,0.4,0.6}; nothing test 5pts for empty list."""
    rng = np.random.default_rng(seed)
    ps = np.array([min(max(p, 0.0), 0.999) for p in probs_sorted[:40]])
    if len(ps) == 0:
        return 0
    draws = (rng.random((mc, len(ps))) < ps[None, :]).astype(float)
    tail_mean = sum(probs_sorted[40:])
    tail = rng.poisson(tail_mean, size=mc) if tail_mean > 0 else np.zeros(mc)
    tcount = draws.sum(axis=1) + tail
    # nothing-week prior from drift: force T=0 in that share of draws
    p0_prior = 1.0 / (1.0 + math.exp((drift - 0.885) / 0.012))
    force0 = rng.random(mc) < 0.8 * p0_prior
    tcount = np.where(force0, 0, tcount)
    draws = np.where(force0[:, None], 0.0, draws)
    disc = np.array(DISC)
    best_k = 0
    best_e = 5.0 * float((tcount == 0).mean())
    for k in range(1, 11):
        num = draws[:, :k] @ disc[:k]
        den = np.array([S[max(k, min(int(t), 10))] for t in tcount])
        sc = np.where(tcount > 0, num / den, 0.0)
        e = 2.0 * float(((sc >= 0.2).mean() + (sc >= 0.4).mean() + (sc >= 0.6).mean()))
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def evaluate(data, lam=3.0, w_pos=3.0, vmax=60000, calib=True, verbose=False):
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
        gmodel = fit_growth(train, vmax=vmax)
        # train blend for calibration
        pl_tr = list(1 / (1 + np.exp(-(X @ w + b))))
        pg_tr = growth_probs(tr, gmodel)
        pb_tr = [math.sqrt(max(a, 1e-9) * max(c, 1e-9)) for a, c in zip(pl_tr, pg_tr)]
        a_cal, b_cal = calibrate(pb_tr, y) if calib else (1.0, 0.0)
        Xte, _, _ = design(elig, mu, sd)
        pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
        pg = growth_probs(elig, gmodel)
        probs = []
        for a_, c_ in zip(pl, pg):
            p = math.sqrt(max(a_, 1e-9) * max(c_, 1e-9))
            p = min(max(p, 1e-6), 1 - 1e-6)
            z = math.log(p / (1 - p))
            probs.append(1 / (1 + math.exp(-(a_cal * z + b_cal))))
        order = sorted(range(len(elig)), key=lambda i: -probs[i])
        ranked = [elig[i]["id"] for i in order]
        psorted = [probs[i] for i in order]
        k = choose_k_points(psorted, drift)
        picks = ranked[:k]
        sc = score_of(picks, T)
        pts = sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)
        total_pts += pts
        scores.append(sc)
        if verbose:
            print(f"  {cid}: |T|={len(T)} k={k} score={sc:.3f} pts={pts} top_p={psorted[0]:.3f} sum_p={sum(psorted):.2f}")
    return total_pts, scores


if __name__ == "__main__":
    data = load_all3()
    for lam, wp, vm, cal in [(3.0, 3.0, 60000, True), (3.0, 5.0, 60000, True),
                             (3.0, 3.0, 10**9, True), (3.0, 3.0, 60000, False),
                             (1.0, 3.0, 60000, True), (6.0, 3.0, 60000, True)]:
        pts, sc = evaluate(data, lam, wp, vm, cal, verbose=(wp == 3.0 and vm == 60000 and cal and lam == 3.0))
        print(f"lam={lam} wpos={wp} vmax={vm} calib={cal}: bar-passes={pts} mean={np.mean(sc):.3f} scores={[round(s,2) for s in sc]}")
