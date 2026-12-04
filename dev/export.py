"""Train final model on all 12 practice snapshots; export weights for main.py."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit3 import calibrate
from fit4 import load_all4, design, fit_logistic, fit_growth, growth_probs, FEATS, INTER

ALPHA = 0.35


def main():
    data = load_all4()
    train = [g for _, gs, _ in data for g in gs]
    tr = [g for g in train if g["elig"]]
    X, mu, sd = design(tr)
    y = np.array([g["y"] for g in tr], dtype=float)
    w, b = fit_logistic(X, y, lam=3.0, w_pos=3.0)
    gw, gb, gmu, gsd, sig = fit_growth(train)
    pl_tr = list(1 / (1 + np.exp(-(X @ w + b))))
    pg_tr = growth_probs(tr, (gw, gb, gmu, gsd, sig))
    pb = [max(a, 1e-9) ** ALPHA * max(c, 1e-9) ** (1 - ALPHA) for a, c in zip(pl_tr, pg_tr)]
    a_cal, b_cal = calibrate(pb, y)
    weights = {
        "feats": FEATS,
        "inter": [list(p) for p in INTER],
        "alpha": ALPHA,
        "logistic": {"w": [round(float(v), 6) for v in w], "b": round(float(b), 6),
                     "mu": [round(float(v), 6) for v in mu], "sd": [round(float(v), 6) for v in sd]},
        "growth": {"w": [round(float(v), 6) for v in gw], "b": round(float(gb), 6),
                   "mu": [round(float(v), 6) for v in gmu], "sd": [round(float(v), 6) for v in gsd],
                   "sig_lo": round(sig[(-9, 0.03)], 6), "sig_mid": round(sig[(0.03, 0.1)], 6),
                   "sig_hi": round(sig[(0.1, 9)], 6)},
        "calib": {"a": a_cal, "b": b_cal},
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")
    json.dump(weights, open(out, "w"), indent=1)
    print("wrote", out, "calib", a_cal, b_cal)
    # in-sample sanity: scores on practice (optimistic)
    from fit import score_of
    from fit3 import choose_k_points
    for cid, games, T in data:
        elig = [g for g in games if g["elig"]]
        Xte, _, _ = design(elig, mu, sd)
        pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
        pg = growth_probs(elig, (gw, gb, gmu, gsd, sig))
        probs = []
        for a_, c_ in zip(pl, pg):
            p = max(a_, 1e-9) ** ALPHA * max(c_, 1e-9) ** (1 - ALPHA)
            p = min(max(p, 1e-6), 1 - 1e-6)
            z = math.log(p / (1 - p))
            probs.append(1 / (1 + math.exp(-(a_cal * z + b_cal))))
        order = sorted(range(len(elig)), key=lambda i: -probs[i])
        ranked = [elig[i]["id"] for i in order]
        psorted = [probs[i] for i in order]
        k = choose_k_points(psorted, elig[0]["drift"])
        print(cid, "k=", k, "score=", round(score_of(ranked[:k], T), 3))


if __name__ == "__main__":
    main()
