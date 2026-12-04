"""Fit candidate models on the 12 practice snapshots; LOSO-CV evaluation
using the real test scoring (bars 0.2/0.4/0.6 + nothing-week rule)."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import game_features, week_features

KIT = os.path.expanduser(
    "~/workspace/makefun/kit-radar-roblox/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
IN = os.path.join(KIT, "examples/input")
REF = os.path.join(KIT, "examples/reference")

DISC = [1.0 / math.log2(i + 2) for i in range(10)]  # rank1 -> 1/log2(2)=1
S = [0.0]
for v in DISC:
    S.append(S[-1] + v)


def score_of(picks, T):
    if not T:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    num = sum(DISC[i] for i, p in enumerate(picks) if p in T)
    den = S[max(len(picks), min(len(T), 10))]
    return num / den


def load_all():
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
        data.append((cid, games, set(ref["breakouts"])))
    return data


FEATS = ["log_level", "log_last3", "log_lastday", "slope", "slope_recent", "accel",
         "favr", "sess", "log_age", "log_visits", "spike_share", "cons",
         "recent_ratio", "n_nz", "log_need_ratio", "log_drift", "fav_per_recent",
         "slope_known"]
# interactions appended in design()
INTER = [("slope", "favr"), ("slope", "log_drift"), ("log_level", "log_drift"),
         ("slope", "cons"), ("favr", "sess")]


def design(rows, mu=None, sd=None):
    X = np.array([[r[k] for k in FEATS] for r in rows], dtype=float)
    inter = np.array([[r[a] * r[b] for a, b in INTER] for r in rows], dtype=float)
    X = np.hstack([X, inter])
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def fit_logistic(X, y, lam=3.0, iters=300, lr=0.3):
    n, m = X.shape
    w = np.zeros(m)
    b = math.log(max(y.mean(), 1e-4) / (1 - max(y.mean(), 1e-4)))
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = X.T @ (p - y) / n + lam * w / n
        gb = (p - y).mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def fit_growth(rows):
    """Ridge regression: log(fut_daily+1) - log(level+1) on features.
    Returns (w, b, mu, sd, sigma_by_bucket)."""
    sub = [r for r in rows if r["final"] is not None and r["level"] >= 5]
    X, mu, sd = design(sub)
    y = np.array([math.log((r["final"] - r["visits"]) / 30.0 + 1.0) - math.log(r["level"] + 1.0)
                  for r in sub])
    lam = 30.0
    A = X.T @ X + lam * np.eye(X.shape[1])
    w = np.linalg.solve(A, X.T @ (y - y.mean()))
    b = float(y.mean())
    resid = y - (X @ w + b)
    # sigma by |slope| bucket: high slope -> wider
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


def choose_k(probs_sorted, p0_floor=0.0, mc=4000, seed=7):
    """Pick list length maximising expected score under independent Bernoullis."""
    rng = np.random.default_rng(seed)
    ps = np.array(probs_sorted[:40])
    if len(ps) == 0:
        return 0
    draws = (rng.random((mc, len(ps))) < ps[None, :]).astype(float)
    # tail: remaining candidates contribute to |T| only
    tail_p = probs_sorted[40:]
    tail_mean = sum(tail_p)
    tail = rng.poisson(tail_mean, size=mc) if tail_mean > 0 else np.zeros(mc)
    tcount = draws.sum(axis=1) + tail
    best_k, best_e = 0, float((tcount == 0).mean())
    if p0_floor:
        best_e = max(best_e, p0_floor)
    disc = np.array(DISC)
    for k in range(1, 11):
        num = draws[:, :k] @ disc[:k]
        den = np.array([S[max(k, min(int(t), 10))] for t in tcount])
        e = float((num / den).mean())
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def evaluate(data, model_kind, k_rule="mc", verbose=False):
    """LOSO: train on 11 snapshots, test on the held-out one."""
    total_pts = 0
    detail = []
    for held in range(len(data)):
        train = [g for j, (_, gs, _) in enumerate(data) if j != held for g in gs]
        cid, games, T = data[held]
        elig = [g for g in games if g["elig"]]
        if model_kind == "logistic":
            tr = [g for g in train if g["elig"]]
            X, mu, sd = design(tr)
            y = np.array([g["y"] for g in tr], dtype=float)
            w, b = fit_logistic(X, y)
            Xte, _, _ = design(elig, mu, sd)
            probs = list(1 / (1 + np.exp(-(Xte @ w + b))))
        elif model_kind == "growth":
            model = fit_growth(train)
            probs = growth_probs(elig, model)
        elif model_kind == "blend":
            tr = [g for g in train if g["elig"]]
            X, mu, sd = design(tr)
            y = np.array([g["y"] for g in tr], dtype=float)
            w, b = fit_logistic(X, y)
            Xte, _, _ = design(elig, mu, sd)
            pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
            pg = growth_probs(elig, fit_growth(train))
            probs = [math.sqrt(max(a, 1e-9) * max(c, 1e-9)) for a, c in zip(pl, pg)]
        elif model_kind == "last3":
            probs = [g["last3"] for g in elig]
        order = sorted(range(len(elig)), key=lambda i: -probs[i])
        ranked = [elig[i]["id"] for i in order]
        psorted = [probs[i] for i in order]
        if k_rule == "mc":
            k = choose_k([min(max(p, 0.0), 0.999) for p in psorted])
        elif k_rule == "fixed10":
            k = 10
        elif k_rule == "thresh":
            k = sum(1 for p in psorted if p >= 0.2)
            k = min(k, 10)
        picks = ranked[:k]
        sc = score_of(picks, T)
        # hidden-style points: bars spread; count passes at each bar
        pts = sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)
        total_pts += pts
        detail.append((cid, len(T), k, sc, pts))
        if verbose:
            print(f"  {cid}: |T|={len(T)} k={k} score={sc:.3f} bar-passes={pts} picks={picks[:5]}")
    return total_pts, detail


if __name__ == "__main__":
    data = load_all()
    for kind in ["last3", "logistic", "growth", "blend"]:
        for kr in ["mc", "fixed10"]:
            if kind == "last3" and kr == "mc":
                continue
            pts, det = evaluate(data, kind, kr, verbose=(kr == "mc"))
            print(f"{kind} + {kr}: bar-passes={pts}  scores={[round(d[3],2) for d in det]}")
