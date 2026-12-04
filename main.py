#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games under 25k visits by breakout odds.

Reads a snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, deterministic.
"""
import bisect
import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted parameters (trained offline on the 12 public practice snapshots;
# validated leave-one-snapshot-out). Filled in by the training run.
# --------------------------------------------------------------------------
FEATS = []          # ordered feature names used by the linear models
STD_MU = []         # per-feature mean
STD_SD = []         # per-feature sd
LOG_W = []          # logistic weights [intercept, ...]
RIDGE_W = []        # growth-ridge weights [intercept, ...]
RIDGE_BUCKETS = []  # [(pred_threshold, resid_mean, resid_sd), ...]
DAMP_IDX = []       # feature indices for the damped-projection model
DAMP_MU = []
DAMP_SD = []
DAMP_W = []
GBM_MODELS = []     # [(base_logit, lr, [tree, ...]), ...]; tree = flat node lists
LOG_DRIFT_B = 0.0   # drift-intercept slope for the logistic model
BLEND = {"log": 0.2, "ridge": 0.4, "damp": 0.1, "gbm": 0.3}
CAL = [0.0, 1.0, 0.0]  # calibration: sigmoid(a + b*z + c*z^2)
KIND_SD = 0.045

# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def ols_fit(xs, ys):
    n = len(xs)
    if n < 2:
        return (ys[0] if ys else 0.0), 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 0 else 0.0
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return a, b, r2


def wls_slope(xs, ys, ws):
    sw = sum(ws)
    if sw <= 0 or len(xs) < 2:
        return 0.0
    mx = sum(w * x for x, w in zip(xs, ws)) / sw
    my = sum(w * y for y, w in zip(ys, ws)) / sw
    den = sum(w * (x - mx) ** 2 for x, w in zip(xs, ws))
    if den <= 0:
        return 0.0
    return sum(w * (x - mx) * (y - my) for x, y, w in zip(xs, ys, ws)) / den


def as_float(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def snapshot_drift(games):
    """Median log ratio (last 7 days / first 7 days) among established games."""
    logs = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if as_float(g.get("visits", 0)) < 25000:
            continue
        d = [as_float(x) for x in (g.get("daily_visits") or [])]
        if len(d) >= 14:
            a = sum(d[:7])
            b = sum(d[7:14])
            if a > 0 and b > 0:
                logs.append(math.log(b / a))
    if not logs:
        return 0.0
    logs.sort()
    m = len(logs)
    return logs[m // 2] if m % 2 else 0.5 * (logs[m // 2 - 1] + logs[m // 2])


def game_features(g, drift):
    d = [max(0.0, as_float(x)) for x in (g.get("daily_visits") or [])]
    if len(d) > 14:
        d = d[-14:]
    n = len(d)
    visits = as_float(g.get("visits", 0))
    favs = as_float(g.get("favorites", 0))
    sess = as_float(g.get("avg_session_min", 0))
    age = as_float(g.get("days_since_release", 14), 14.0)
    if n == 0:
        d = [0.0]
        n = 1
    dp = [0.0] * (14 - n) + d if n < 14 else d
    nz = [(i, v) for i, v in enumerate(dp) if v > 0]
    nz_vals = [v for _, v in nz]
    nz_idx = [i for i, _ in nz]
    total14 = sum(dp)
    lvl3 = sum(dp[-3:]) / 3.0
    lvl7 = sum(dp[-7:]) / 7.0
    last = dp[-1]
    mx_day = max(dp)
    need = max(100000.0 - visits, 1.0) / 30.0
    f = {}
    f["log_visits"] = math.log1p(max(visits, 0.0))
    f["visits_frac"] = visits / 25000.0
    f["need_log"] = math.log(need)
    f["log_lvl3"] = math.log1p(lvl3)
    f["log_lvl7"] = math.log1p(lvl7)
    f["log_last"] = math.log1p(last)
    f["log_vel"] = math.log(lvl3 / need) if lvl3 > 0 else -6.0
    f["nz_count"] = float(len(nz_vals))
    f["age_log"] = math.log(max(age, 1.0))
    f["young"] = 1.0 if age <= 14 else 0.0
    f["fav_share"] = favs / max(visits, 1.0)
    f["log_fav_share"] = math.log(max(f["fav_share"], 1e-4))
    f["sess"] = sess
    f["log_sess"] = math.log(max(sess, 0.1))
    f["stay"] = f["log_fav_share"] + 0.7 * f["log_sess"]
    xs_all = list(range(14))
    f["slope_all"] = ols_slope(xs_all, [math.log1p(v) for v in dp])
    if len(nz_vals) >= 2:
        logs_nz = [math.log(v) for v in nz_vals]
        a, b, r2 = ols_fit(nz_idx, logs_nz)
        f["slope_nz"] = b
        f["r2_nz"] = r2
        f["slope_pois"] = wls_slope(nz_idx, logs_nz, nz_vals)
        k = min(7, len(nz_vals))
        f["slope_rec"] = ols_slope(nz_idx[-k:], logs_nz[-k:])
        k5 = min(5, len(nz_vals))
        f["slope_rec5"] = ols_slope(nz_idx[-k5:], logs_nz[-k5:])
        h = max(2, len(nz_vals) // 2)
        f["slope_early"] = ols_slope(nz_idx[:h], logs_nz[:h])
        f["accel"] = f["slope_rec"] - f["slope_early"]
        fit_end = math.exp(a + b * 13)
        f["trend_resid"] = math.log(max(lvl3, 0.5) / max(fit_end, 0.5))
        f["fit_end_log"] = math.log(max(fit_end, 0.5))
    else:
        f["slope_nz"] = 0.0
        f["r2_nz"] = 0.0
        f["slope_pois"] = 0.0
        f["slope_rec"] = 0.0
        f["slope_rec5"] = 0.0
        f["slope_early"] = 0.0
        f["accel"] = 0.0
        f["trend_resid"] = 0.0
        f["fit_end_log"] = math.log(max(lvl3, 0.5))
    if nz_vals:
        f["log_launch_lvl"] = math.log1p(sum(nz_vals[:3]) / min(3, len(nz_vals)))
        f["days_since_launch"] = float(13 - nz_idx[0] + 1)
        rec_nz = sum(nz_vals[-3:]) / min(3, len(nz_vals))
        launch_lvl = sum(nz_vals[:3]) / min(3, len(nz_vals))
        f["log_fade"] = math.log(max(rec_nz / max(launch_lvl, 1.0), 1e-3))
    else:
        f["log_launch_lvl"] = 0.0
        f["days_since_launch"] = 0.0
        f["log_fade"] = -6.0
    f["spike_share"] = mx_day / max(total14, 1.0)
    peak_i = dp.index(mx_day) if mx_day > 0 else 13
    f["peak_age"] = float(13 - peak_i)
    f["post_peak_ratio"] = (lvl3 / mx_day) if mx_day > 0 else 0.0
    if len(nz_vals) >= 2:
        ups = sum(1 for i in range(1, len(nz_vals)) if nz_vals[i] >= nz_vals[i - 1])
        f["consistency"] = ups / (len(nz_vals) - 1)
        m = sum(nz_vals) / len(nz_vals)
        var = sum((v - m) ** 2 for v in nz_vals) / len(nz_vals)
        f["cv"] = math.sqrt(var) / max(m, 1.0)
    else:
        f["consistency"] = 0.0
        f["cv"] = 0.0
    f["clean_slope"] = f["slope_nz"] * f["consistency"] * (1.0 - f["spike_share"])
    f["clean_slope_rec"] = f["slope_rec"] * f["consistency"] * (1.0 - f["spike_share"])
    f["growth_7_7"] = math.log((sum(dp[7:]) + 1.0) / (sum(dp[:7]) + 1.0))
    f["growth_3_7"] = math.log((lvl3 + 1.0) / (lvl7 + 1.0))
    f["last_vs_prev3"] = (
        math.log((last + 1.0) / ((sum(dp[-4:-1]) / 3.0) + 1.0)) if n >= 4 else 0.0
    )
    f["drift"] = drift
    f["slope_x_drift"] = f["slope_nz"] * drift
    f["slope_rec_x_drift"] = f["slope_rec"] * drift
    f["slope_x_stay"] = f["slope_nz"] * f["stay"]
    f["clean_x_stay"] = f["clean_slope"] * f["stay"]
    f["lvl_x_stay"] = f["log_lvl3"] * f["stay"]
    f["launch_x_sess"] = f["log_launch_lvl"] * f["log_sess"]
    f["young_x_lvl"] = f["young"] * f["log_lvl3"]
    f["young_x_launch"] = f["young"] * f["log_launch_lvl"]
    f["vel_x_slope"] = f["log_vel"] * f["slope_rec"]
    # Damped exponential projections of the next 30 days.
    drift_slope = drift / 7.0
    ev = min(1.0, len(nz_vals) / 10.0) * min(1.0, math.log1p(total14) / 8.0)
    s0 = ev * f["slope_rec"] + (1.0 - ev) * drift_slope
    s0 = max(min(s0, 0.45), -0.2)
    for tag, damp_days in (("p30", 30.0), ("p15", 15.0)):
        decay = math.exp(-1.0 / damp_days)
        r = max(lvl3, 0.3)
        s = s0
        tot = 0.0
        for _ in range(30):
            r = r * math.exp(s)
            tot += r
            s = drift_slope + (s - drift_slope) * decay
        f["proj_" + tag] = math.log(max((visits + tot) / 100000.0, 1e-6))
    f["proj_gap"] = f["proj_p30"] - f["proj_p15"]
    # Mechanistic margin features: the constant log-slope that would just
    # break out from the current level, and our slope's margin over it.
    rate = max(lvl3, 0.3)
    target = max(100000.0 - visits, 1.0)

    def proj_sum(s):
        return rate * sum(math.exp(s * t) for t in range(1, 31))

    lo, hi = -0.3, 0.6
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if proj_sum(mid) < target:
            lo = mid
        else:
            hi = mid
    s_req = 0.5 * (lo + hi)
    f["slope_req"] = s_req
    f["slope_margin"] = f["slope_rec"] - s_req
    f["slope_margin_clean"] = f["clean_slope_rec"] - s_req
    f["slope_margin_x_stay"] = f["slope_margin"] * f["stay"]
    f["proj_x_stay"] = f["proj_p30"] * f["stay"]
    f["proj_x_drift"] = f["proj_p30"] * drift
    f["launch_x_stay"] = f["log_launch_lvl"] * f["stay"]
    f["young_x_stay"] = f["young"] * f["stay"]
    launch_lvl = sum(nz_vals[:3]) / min(3, len(nz_vals)) if nz_vals else 0.0
    rec_nz = sum(nz_vals[-3:]) / min(3, len(nz_vals)) if nz_vals else 0.0
    f["launch_vel"] = math.log(max(launch_lvl, 0.3) / need) if nz_vals else -6.0
    f["rec_vel"] = math.log(max(rec_nz, 0.3) / need) if nz_vals else -6.0
    if len(nz_vals) >= 2:
        ws = [math.exp((i - 13) / 5.0) for i in nz_idx]
        f["slope_wrec"] = wls_slope(nz_idx, [math.log(v) for v in nz_vals], ws)
    else:
        f["slope_wrec"] = 0.0
    f["margin_wrec"] = f["slope_wrec"] - s_req
    return f


def snapshot_rows(snap):
    games = snap.get("games", []) if isinstance(snap, dict) else []
    if not isinstance(games, list):
        games = []
    drift = snapshot_drift(games)
    rows = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        visits = as_float(g.get("visits", 0))
        if visits >= 25000:
            continue
        rows.append((gid, game_features(g, drift), visits))
    if rows:
        for key in ("log_lvl3", "slope_nz", "fav_share", "proj_p30", "clean_slope", "sess"):
            vals = sorted(r[1][key] for r in rows)
            m = len(vals)
            for _, f, _ in rows:
                f["pct_" + key] = bisect.bisect_left(vals, f[key]) / max(m - 1, 1)
    return rows, drift

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def linear_z(w, xs):
    return w[0] + sum(w[j + 1] * xs[j] for j in range(len(xs)))


def gbm_tree_z(tree, xs):
    # tree: [feats, thrs, lefts, rights, vals]; node 0 is the root; feat<0 = leaf
    feats, thrs, lefts, rights, vals = tree
    i = 0
    while feats[i] >= 0:
        i = lefts[i] if xs[feats[i]] <= thrs[i] else rights[i]
    return vals[i]


def breakout_probs(rows):
    probs = []
    wsum = sum(BLEND.values())
    for gid, f, visits in rows:
        x = [f.get(k, 0.0) for k in FEATS]
        xs = [(x[j] - STD_MU[j]) / STD_SD[j] for j in range(len(FEATS))]
        z = 0.0
        z += BLEND.get("log", 0.0) * (linear_z(LOG_W, xs) + LOG_DRIFT_B * f.get("drift", 0.0))
        # growth ridge -> probability via residual spread
        pred = linear_z(RIDGE_W, xs)
        mu, sd = RIDGE_BUCKETS[-1][1], RIDGE_BUCKETS[-1][2]
        for thr, bmu, bsd in RIDGE_BUCKETS:
            if pred <= thr:
                mu, sd = bmu, bsd
                break
        need_log = math.log1p(max(100000.0 - visits, 1.0))
        p_ridge = 1.0 - norm_cdf((need_log - (pred + mu)) / sd)
        z += BLEND.get("ridge", 0.0) * logit(p_ridge)
        # damped-projection model
        xd = [(x[DAMP_IDX[j]] - DAMP_MU[j]) / DAMP_SD[j] for j in range(len(DAMP_IDX))]
        z += BLEND.get("damp", 0.0) * linear_z(DAMP_W, xd)
        # gradient-boosted ensemble
        if GBM_MODELS and BLEND.get("gbm", 0.0) > 0:
            gz = 0.0
            for base, lr, trees in GBM_MODELS:
                gz += base + lr * sum(gbm_tree_z(t, xs) for t in trees)
            z += BLEND["gbm"] * (gz / len(GBM_MODELS))
        z /= wsum
        probs.append(sigmoid(CAL[0] + CAL[1] * z + CAL[2] * z * z))
    return probs

# --------------------------------------------------------------------------
# List selection: maximise expected test points
# --------------------------------------------------------------------------

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
S = [0.0]
for _w in W:
    S.append(S[-1] + _w)

KIND_RANGES = {"nothing": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
KIND_PRIOR = {"nothing": 2 / 17, "quiet": 6 / 17, "normal": 3 / 17, "viral": 6 / 17}
KIND_CENTER = {"nothing": -0.157, "quiet": -0.06, "normal": 0.008, "viral": 0.199}


def kind_posterior(drift):
    post = {}
    for k, c in KIND_CENTER.items():
        post[k] = KIND_PRIOR[k] * math.exp(-0.5 * ((drift - c) / KIND_SD) ** 2)
    tot = sum(post.values())
    return {k: v / tot for k, v in post.items()}


def poisson_binomial(ps, cap=20):
    dist = [1.0] + [0.0] * cap
    for p in ps:
        nd = [0.0] * (cap + 1)
        for t in range(cap + 1):
            if dist[t] == 0.0:
                continue
            nd[t] += dist[t] * (1.0 - p)
            nd[min(t + 1, cap)] += dist[t] * p
        dist = nd
    return dist


def choose_list(ranked, drift):
    """ranked: [(id, p), ...] sorted by p desc. Returns the pick list.

    For each candidate length k, the expected points are computed exactly:
    pick-hit subsets are grouped by hit count with a prob-weighted CDF of
    earned discount weight, combined with a Poisson-binomial count of
    breakouts among the non-picks, conditioned on each week kind's breakout
    range under the drift-based kind posterior.
    """
    post = kind_posterior(drift)
    ids = [r[0] for r in ranked]
    ps = [r[1] for r in ranked]
    n = len(ps)
    best_k = 0
    best_ep = -1.0
    for k in range(0, min(10, n) + 1):
        picks_p = ps[:k]
        xdist = poisson_binomial(ps[k:], cap=20)
        by_hits = {}
        for mask in range(1 << k):
            prob = 1.0
            earned = 0.0
            hits = 0
            for i in range(k):
                if mask >> i & 1:
                    prob *= picks_p[i]
                    earned += W[i]
                    hits += 1
                else:
                    prob *= 1.0 - picks_p[i]
            by_hits.setdefault(hits, []).append((earned, prob))
        cdf = {}
        ph_of = {}
        for h, lst in by_hits.items():
            lst.sort()
            suf = [0.0] * (len(lst) + 1)
            for i in range(len(lst) - 1, -1, -1):
                suf[i] = suf[i + 1] + lst[i][1]
            cdf[h] = ([e for e, _ in lst], suf)
            ph_of[h] = suf[0]

        def prob_ge(h, thr):
            es, suf = cdf[h]
            return suf[bisect.bisect_left(es, thr)]

        ep = 0.0
        for kind, pk in post.items():
            if pk <= 0.0:
                continue
            if kind == "nothing":
                ep += pk * (5.0 if k == 0 else 0.0)
                continue
            lo, hi = KIND_RANGES[kind]
            denom_w = 0.0
            numer = 0.0
            for h, ph in ph_of.items():
                for x in range(21):
                    t = h + x
                    if t < lo or t > hi:
                        continue
                    wgt = ph * xdist[x]
                    denom_w += wgt
                    if k == 0 or ph <= 0.0:
                        continue
                    den = S[max(k, min(t, 10))]
                    pts = 6.0 * (
                        prob_ge(h, 0.2 * den)
                        + prob_ge(h, 0.4 * den)
                        + prob_ge(h, 0.6 * den)
                    ) / ph
                    numer += wgt * pts
            if denom_w > 1e-12:
                ep += pk * (numer / denom_w)
        if ep > best_ep:
            best_ep = ep
            best_k = k
    return ids[:best_k]

# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def rank_snapshot(snap):
    rows, drift = snapshot_rows(snap)
    if not rows:
        return []
    probs = breakout_probs(rows)
    ranked = sorted(zip([r[0] for r in rows], probs), key=lambda t: -t[1])
    return choose_list(ranked, drift)


def process_file(in_path, out_path):
    picks = []
    try:
        with open(in_path, "rb") as fh:
            raw = fh.read()
        snap = json.loads(raw.decode("utf-8-sig", errors="replace"))
        picks = rank_snapshot(snap)
    except Exception:
        picks = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    except Exception:
        pass


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        names = []
    cases = [nm for nm in names if nm.endswith(".in")]
    if not cases and names:
        cases = names
    for nm in cases:
        stem = nm[:-3] if nm.endswith(".in") else nm
        process_file(os.path.join(in_dir, nm), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
