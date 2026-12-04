"""Inspect ranking misses on p01/p02/p05/p06 under the fit3 model (LOSO)."""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit3 import load_all3, design, fit_logistic, fit_growth, growth_probs, calibrate

data = load_all3()
for held in range(len(data)):
    cid, games, T = data[held]
    if cid not in ("p01", "p02", "p05", "p06"):
        continue
    train = [g for j, (_, gs, _) in enumerate(data) if j != held for g in gs]
    elig = [g for g in games if g["elig"]]
    tr = [g for g in train if g["elig"]]
    X, mu, sd = design(tr)
    y = np.array([g["y"] for g in tr], dtype=float)
    w, b = fit_logistic(X, y, lam=3.0, w_pos=3.0)
    gmodel = fit_growth(train)
    pl_tr = list(1 / (1 + np.exp(-(X @ w + b))))
    pg_tr = growth_probs(tr, gmodel)
    pb_tr = [math.sqrt(max(a, 1e-9) * max(c, 1e-9)) for a, c in zip(pl_tr, pg_tr)]
    a_cal, b_cal = calibrate(pb_tr, y)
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
    print(f"\n=== {cid} (|T|={len(T)}) top 12 ===")
    for r, i in enumerate(order[:12]):
        g = elig[i]
        mark = " <-- BREAKOUT" if g["y"] else ""
        print(f" {r+1:>2}. p={probs[i]:.3f} (pl={pl[i]:.3f} pg={pg[i]:.3f}) visits={g['visits']:.0f} "
              f"last3={g['last3']:.0f} slope={g['slope']:.3f} favr={g['favr']:.3f} sess={g['sess']} "
              f"age={g['age']:.0f} spike={g['spike_share']:.2f} cons={g['cons']:.2f} final={g['final']}{mark}")
    print(" breakouts ranked below 12:")
    for r, i in enumerate(order):
        g = elig[i]
        if g["y"] and r >= 12:
            print(f" {r+1:>2}. p={probs[i]:.3f} (pl={pl[i]:.3f} pg={pg[i]:.3f}) visits={g['visits']:.0f} "
                  f"last3={g['last3']:.0f} slope={g['slope']:.3f} favr={g['favr']:.3f} sess={g['sess']} "
                  f"age={g['age']:.0f} spike={g['spike_share']:.2f} cons={g['cons']:.2f} final={g['final']}")
