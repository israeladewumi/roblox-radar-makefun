"""Iteration 5: small GBDT (logistic loss) vs blend; sigma scaling."""
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit import score_of
from fit3 import choose_k_points, calibrate
from fit4 import load_all4, design, fit_logistic, fit_growth, growth_probs, FEATS, INTER


class Node:
    __slots__ = ("feat", "thr", "left", "right", "val")

    def __init__(self):
        self.feat = -1
        self.thr = 0.0
        self.left = None
        self.right = None
        self.val = 0.0


def _best_split(X, g, h, idx, min_leaf=20):
    best = None
    G = g[idx].sum()
    H = h[idx].sum()
    base = G * G / (H + 1.0)
    for f in range(X.shape[1]):
        order = idx[np.argsort(X[idx, f])]
        xs = X[order, f]
        gs = g[order]
        hs = h[order]
        GL = np.cumsum(gs)
        HL = np.cumsum(hs)
        for t in range(min_leaf, len(order) - min_leaf):
            if xs[t] == xs[t - 1]:
                continue
            gl, hl = GL[t - 1], HL[t - 1]
            gr, hr = G - gl, H - hl
            gain = gl * gl / (hl + 1.0) + gr * gr / (hr + 1.0) - base
            if best is None or gain > best[0]:
                best = (gain, f, 0.5 * (xs[t] + xs[t - 1]))
    return best


def _build(X, g, h, idx, depth):
    node = Node()
    G = g[idx].sum()
    H = h[idx].sum()
    node.val = -G / (H + 1.0)
    if depth == 0 or len(idx) < 40:
        return node
    sp = _best_split(X, g, h, idx)
    if sp is None or sp[0] <= 0:
        return node
    _, f, thr = sp
    node.feat = f
    node.thr = float(thr)
    left = idx[X[idx, f] <= thr]
    right = idx[X[idx, f] > thr]
    if len(left) < 20 or len(right) < 20:
        node.feat = -1
        return node
    node.left = _build(X, g, h, left, depth - 1)
    node.right = _build(X, g, h, right, depth - 1)
    return node


def _predict_tree(node, X, idx, out):
    if node.feat < 0:
        out[idx] += node.val
        return
    left = idx[X[idx, node.feat] <= node.thr]
    right = idx[X[idx, node.feat] > node.thr]
    if len(left):
        _predict_tree(node.left, X, left, out)
    if len(right):
        _predict_tree(node.right, X, right, out)


def fit_gbdt(X, y, n_trees=160, lr=0.08, depth=3, w_pos=3.0, seed=3):
    rng = np.random.default_rng(seed)
    base = max(y.mean(), 1e-4)
    b0 = math.log(base / (1 - base))
    F = np.full(len(y), b0)
    sw = np.where(y > 0.5, w_pos, 1.0)
    trees = []
    for _ in range(n_trees):
        p = 1 / (1 + np.exp(-F))
        g = sw * (p - y)
        h = sw * p * (1 - p) + 1e-6
        idx = rng.choice(len(y), size=int(0.8 * len(y)), replace=False)
        tree = _build(X, g, h, idx, depth)
        upd = np.zeros(len(y))
        _predict_tree(tree, X, np.arange(len(y)), upd)
        F += lr * upd
        trees.append(tree)
    return trees, b0, lr


def gbdt_probs(trees, b0, lr, X):
    F = np.full(X.shape[0], b0)
    for t in trees:
        upd = np.zeros(X.shape[0])
        _predict_tree(t, X, np.arange(X.shape[0]), upd)
        F += lr * upd
    return list(1 / (1 + np.exp(-F)))


def evaluate(data, kind="gbdt", alpha=0.4, sigma_scale=1.0, verbose=False):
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
        Xte, _, _ = design(elig, mu, sd)
        gmodel = fit_growth(train)
        if sigma_scale != 1.0:
            w_, b_, mu_, sd_, sig = gmodel
            sig = {k: v * sigma_scale for k, v in sig.items()}
            gmodel = (w_, b_, mu_, sd_, sig)
        pg = growth_probs(elig, gmodel)
        pg_tr = growth_probs(tr, gmodel)
        if kind == "gbdt":
            trees, b0, lr = fit_gbdt(X, y)
            pl = gbdt_probs(trees, b0, lr, Xte)
            pl_tr = gbdt_probs(trees, b0, lr, X)
        else:
            w, b = fit_logistic(X, y, lam=3.0, w_pos=3.0)
            pl = list(1 / (1 + np.exp(-(Xte @ w + b))))
            pl_tr = list(1 / (1 + np.exp(-(X @ w + b))))

        def blend(a_list, c_list):
            return [max(a, 1e-9) ** alpha * max(c, 1e-9) ** (1 - alpha)
                    for a, c in zip(a_list, c_list)]

        a_cal, b_cal = calibrate(blend(pl_tr, pg_tr), y)
        probs = []
        for p in blend(pl, pg):
            p = min(max(p, 1e-6), 1 - 1e-6)
            z = math.log(p / (1 - p))
            probs.append(1 / (1 + math.exp(-(a_cal * z + b_cal))))
        order = sorted(range(len(elig)), key=lambda i: -probs[i])
        ranked = [elig[i]["id"] for i in order]
        psorted = [probs[i] for i in order]
        k = choose_k_points(psorted, drift)
        sc = score_of(ranked[:k], T)
        pts = sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)
        total_pts += pts
        scores.append(sc)
        if verbose:
            print(f"  {cid}: |T|={len(T)} k={k} score={sc:.3f} pts={pts}")
    return total_pts, scores


if __name__ == "__main__":
    data = load_all4()
    for kind, alpha, ss in [("gbdt", 0.4, 1.0), ("gbdt", 0.6, 1.0), ("gbdt", 1.0, 1.0),
                            ("blend", 0.25, 0.8), ("blend", 0.25, 1.25),
                            ("blend", 0.35, 1.0)]:
        pts, sc = evaluate(data, kind, alpha, ss, verbose=(kind == "gbdt" and alpha == 0.4))
        print(f"{kind} alpha={alpha} sigma_scale={ss}: bar-passes={pts} mean={np.mean(sc):.3f} scores={[round(s,2) for s in sc]}")
