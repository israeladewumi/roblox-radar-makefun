"""Robustness: practice-trained blend evaluated on synthetic weeks, and
synthetic-trained blend evaluated on practice weeks."""
import math, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import game_features, week_features
from fit import score_of
from fit3 import choose_k_points, calibrate
from fit4 import load_all4, design, fit_logistic, fit_growth, growth_probs
from synth import gen_snapshot


def enrich(games_raw, T):
    wk = week_features(games_raw)
    games = []
    for g in games_raw:
        f = game_features(g)
        f.update(wk)
        f["id"] = g["id"]
        f["y"] = 1 if g["id"] in T else 0
        f["final"] = g.get("_final")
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
        g["young_sess"] = g["young"] * g["sess"]
        g["young_favr"] = g["young"] * g["favr"]
        g["young_slopeneg"] = g["young"] * g["slope_neg"]
    return games


def train_blend(train_games, alpha=0.35):
    tr = [g for g in train_games if g["elig"]]
    X, mu, sd = design(tr)
    y = np.array([g["y"] for g in tr], dtype=float)
    w, b = fit_logistic(X, y, lam=3.0, w_pos=3.0)
    gmodel = fit_growth(train_games)
    pl_tr = list(1 / (1 + np.exp(-(X @ w + b))))
    pg_tr = growth_probs(tr, gmodel)
    pb = [max(a, 1e-9) ** alpha * max(c, 1e-9) ** (1 - alpha) for a, c in zip(pl_tr, pg_tr)]
    a_cal, b_cal = calibrate(pb, y)
    return (w, b, mu, sd, gmodel, a_cal, b_cal, alpha)


def predict(model, games):
    w, b, mu, sd, gmodel, a_cal, b_cal, alpha = model
    elig = [g for g in games if g["elig"]]
    Xte, _, _ = design(elig, mu, sd)
    pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
    pg = growth_probs(elig, gmodel)
    probs = []
    for a_, c_ in zip(pl, pg):
        p = max(a_, 1e-9) ** alpha * max(c_, 1e-9) ** (1 - alpha)
        p = min(max(p, 1e-6), 1 - 1e-6)
        z = math.log(p / (1 - p))
        probs.append(1 / (1 + math.exp(-(a_cal * z + b_cal))))
    order = sorted(range(len(elig)), key=lambda i: -probs[i])
    ranked = [elig[i]["id"] for i in order]
    psorted = [probs[i] for i in order]
    drift = elig[0]["drift"] if elig else 1.0
    k = choose_k_points(psorted, drift)
    return ranked[:k]


def bar_passes(sc, T):
    return sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)


if __name__ == "__main__":
    practice = load_all4()
    train_games = [g for _, gs, _ in practice for g in gs]
    model = train_blend(train_games)
    print("=== practice-trained -> synthetic (10 weeks/kind) ===")
    rng = random.Random(123)
    tot_pts, tot_max, all_sc = 0, 0, []
    for kind in ("quiet", "normal", "viral", "nothing"):
        pts_k, sc_k = 0, []
        for _ in range(10):
            raw, T = gen_snapshot(rng, kind)
            games = enrich(raw, T)
            picks = predict(model, games)
            sc = score_of(picks, T)
            pts_k += bar_passes(sc, T)
            sc_k.append(sc)
        mx = 30 if kind != "nothing" else 10
        tot_pts += pts_k
        tot_max += mx
        all_sc += sc_k
        print(f"  {kind}: bar-passes {pts_k}/{mx} mean score {np.mean(sc_k):.3f} scores={[round(s,2) for s in sc_k]}")
    print(f"  TOTAL {tot_pts}/{tot_max} mean {np.mean(all_sc):.3f}")

    print("=== synthetic-trained -> practice ===")
    rng2 = random.Random(999)
    synth_train = []
    for kind in ("quiet", "normal", "viral", "nothing"):
        for _ in range(12):
            raw, T = gen_snapshot(rng2, kind)
            synth_train += enrich(raw, T)
    smodel = train_blend(synth_train)
    tot = 0
    for cid, games, T in practice:
        picks = predict(smodel, games)
        sc = score_of(picks, T)
        tot += bar_passes(sc, T)
        print(f"  {cid}: |T|={len(T)} score={sc:.3f}")
    print(f"  TOTAL bar-passes {tot}/30")
