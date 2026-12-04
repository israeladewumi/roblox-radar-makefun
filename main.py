"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out: the games likeliest to pass 100,000 visits within 30 days.

Model: a blend of two fitted views of the same 14-day history.
  1. A regularised logistic model of breakout probability on trend, level,
     staying-power (favorites share, session length), spike and consistency
     features, with snapshot-level platform drift as context.
  2. A growth-projection model: a ridge regression of realised 30-day
     growth on the same features, turned into a breakout probability from
     the projected margin over 100,000 visits and the residual spread.
The three probabilities are combined geometrically (0.3 / 0.6 / 0.1) and
calibrated. The list length maximises expected test points under the
scoring rule (discounted correct picks, bars at 0.2/0.4/0.6, empty list
for a week where nothing breaks out), computed exactly by subset
enumeration over the top candidates combined with the Poisson-binomial
hit-count distribution of the rest, under a drift-based nothing-week
prior.

Fitted offline on the kit's 12 practice snapshots (leave-one-snapshot-out
validation in dev/); weights are embedded below. Pure standard library.
"""
import json
import math
import os
import sys

DISC = [1.0 / math.log2(i + 2) for i in range(10)]
S = [0.0]
for _v in DISC:
    S.append(S[-1] + _v)


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _ols_slope(pts):
    if len(pts) < 3:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return None
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(g):
    d = [float(v) for v in (g.get("daily_visits") or [])]
    n = len(d)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 1)
    if n == 0:
        d = [0.0]
        n = 1
    last3 = sum(d[-3:]) / min(3, n)
    last5 = d[-5:]
    last7 = sum(d[-7:]) / min(7, n)
    med5 = _median(last5)
    lastday = d[-1]
    sum14 = sum(d)
    mx = max(d)
    nz = [v for v in d if v > 0]
    n_nz = len(nz)
    med_nz = _median(nz) if nz else 0.0
    # nonzero-based recent level: pre-release zeros must not dilute a launch
    last3nz = sum(nz[-3:]) / len(nz[-3:]) if nz else 0.0
    med5nz = _median(nz[-5:]) if nz else 0.0
    level = 0.5 * last3nz + 0.5 * med5nz
    peak_age = float((n - 1) - max(range(n), key=lambda i: d[i])) if n else 0.0
    post_peak_ratio = (last3nz / mx) if mx > 0 else 0.0
    pts = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0]
    slope = _ols_slope(pts)
    half = max(3, n // 2)
    pts_recent = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0 and i >= n - half]
    slope_recent = _ols_slope(pts_recent)
    pts_early = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0 and i < half]
    slope_early = _ols_slope(pts_early)
    fit_level = None
    if slope is not None and len(pts) >= 3:
        mx_ = sum(p[0] for p in pts) / len(pts)
        my_ = sum(p[1] for p in pts) / len(pts)
        fit_level = math.expm1(my_ + slope * (n - 1 - mx_))
    need = max((100000.0 - visits) / 30.0, 1.0)
    favr = fav / visits if visits > 0 else 0.0
    spike_share = mx / sum14 if sum14 > 0 else 0.0
    cons = (sum(1 for v in last5 if v >= 0.5 * max(last3, 1.0)) / len(last5)) if last5 else 0.0
    base = d[:-3] if n > 3 else []
    base_nz = [v for v in base if v > 0]
    base_mean = sum(base_nz) / len(base_nz) if base_nz else 0.0
    recent_ratio = last3 / base_mean if base_mean > 0 else (3.0 if last3 > 0 else 0.0)
    return {
        "visits": visits,
        "log_visits": math.log1p(visits),
        "favr": favr,
        "sess": sess,
        "age": age,
        "log_age": math.log(age) if age > 0 else 0.0,
        "last3": last3,
        "last7": last7,
        "med5": med5,
        "lastday": lastday,
        "level": level,
        "fit_level": fit_level if fit_level is not None else level,
        "log_level": math.log1p(level),
        "log_last3": math.log1p(last3),
        "log_lastday": math.log1p(lastday),
        "slope": slope if slope is not None else 0.0,
        "slope_known": 1.0 if slope is not None else 0.0,
        "slope_recent": slope_recent if slope_recent is not None else (slope or 0.0),
        "accel": (slope_recent - slope_early) if (slope_recent is not None and slope_early is not None) else 0.0,
        "spike_share": spike_share,
        "spike_ratio": (mx / med_nz) if med_nz > 0 else (10.0 if mx > 0 else 0.0),
        "cons": cons,
        "recent_ratio": min(recent_ratio, 10.0),
        "n_nz": float(n_nz),
        "sum14": sum14,
        "need": need,
        "log_need_ratio": math.log((level + 1.0) / need),
        "fav_per_recent": min(fav / sum14, 2.0) if sum14 > 0 else 0.0,
        "last3nz": last3nz,
        "log_last3nz": math.log1p(last3nz),
        "peak_age": peak_age,
        "post_peak_ratio": post_peak_ratio,
        "slope_shrunk": (slope if slope is not None else 0.0) * n_nz / (n_nz + 4.0),
        "first_nz": nz[0] if nz else 0.0,
        "log_first_nz": math.log1p(nz[0]) if nz else 0.0,
    }


def week_features(games):
    """Snapshot-level context: platform drift from established games."""
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) >= 14 and float(g.get("visits") or 0) >= 25000:
            f7 = sum(d[:7]) / 7.0
            if f7 > 0:
                ratios.append((sum(d[-7:]) / 7.0) / f7)
    if not ratios:
        for g in games:
            d = g.get("daily_visits") or []
            if len(d) >= 14:
                f7 = sum(d[:7]) / 7.0
                if f7 >= 50:
                    ratios.append((sum(d[-7:]) / 7.0) / f7)
    drift = _median(ratios) if ratios else 1.0
    return {"drift": drift, "log_drift": math.log(max(drift, 0.05)),
            "drift_known": 1.0 if ratios else 0.0}


def enrich(games_raw):
    wk = week_features(games_raw)
    games = []
    for g in games_raw:
        if not isinstance(g, dict) or "id" not in g:
            continue
        f = game_features(g)
        f.update(wk)
        f["id"] = str(g["id"])
        f["elig"] = f["visits"] < 25000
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
        g["clean_slope"] = g["slope_pos"] * g["cons"] * (1.0 - g["spike_share"])
        g["slope_sq"] = min(g["slope_pos"] ** 2, 0.09)
        g["clean_x_favr"] = g["clean_slope"] * g["favr"]
        g["clean_x_drift"] = g["clean_slope"] * g["log_drift"]
    return games


FEATS = ["log_level", "log_last3", "log_lastday", "slope", "slope_recent", "accel",
         "favr", "sess", "log_age", "log_visits", "spike_share", "cons",
         "recent_ratio", "n_nz", "log_need_ratio", "log_drift", "fav_per_recent",
         "slope_known", "pct_level", "pct_slope", "pct_favr", "pct_sess",
         "proj_margin", "proj_margin_flat", "slope_x_level", "drift2",
         "young", "young_level", "log_vel", "log_sum14_nz", "lastday_share",
         "slope_pos", "slope_neg", "sess_x_slope", "favr_x_slope",
         "log_last3nz", "peak_age", "post_peak_ratio", "slope_shrunk",
         "log_first_nz", "young_sess", "young_favr", "young_slopeneg",
         "clean_slope", "slope_sq", "clean_x_favr", "clean_x_drift"]
INTER = [("slope", "favr"), ("slope", "log_drift"), ("log_level", "log_drift"),
         ("slope", "cons"), ("favr", "sess"), ("proj_margin", "log_drift"),
         ("slope", "pct_level"), ("log_vel", "young"), ("slope_shrunk", "favr"),
         ("post_peak_ratio", "slope_pos"), ("clean_slope", "log_level")]

# Fitted weights (dev/export2.py: logistic + growth ridge on the 12 practice
# snapshots; three-way geometric blend 0.3/0.6/0.1 with an exponential-
# projection component; logit calibration 0.7/-0.3).
WA, WB, WC, SIG_EXP = 0.3, 0.6, 0.1, 0.9
CAL_A, CAL_B = 0.7, -0.3
LB = -4.581813
GB = -0.135947
SIG_LO, SIG_MID, SIG_HI = 0.546618, 0.532543, 0.654158
LW = [0.054082,0.020347,0.23615,-0.1725,0.023599,-0.35578,0.14608,0.026665,0.032465,0.099866,-0.082666,
    0.008047,-0.093536,0.37845,0.048416,0.33898,-0.1517,0.003996,0.27449,-0.43639,0.40463,0.39807,0.17497,
    0.09631,0.1653,-0.22925,-0.052592,-0.003958,0.054673,-0.016671,0.52074,-0.30153,0.10325,-0.10582,-0.17164,
    0.085114,0.036494,0.56918,-0.065834,0.1291,0.21835,0.093279,-0.19549,0.011232,-0.10664,0.42689,-0.24925,
    -0.25424,0.20741,0.4943,0.053044,-0.21544,-0.13454,0.47536,-0.017391,0.051826,0.28278,0.62667,]
LMU = [4.7326,4.7122,4.7275,0.014945,0.014251,0.009975,0.052467,13.899,3.5728,8.0603,0.2059,0.90443,1.597,
    11.932,-3.3132,-0.003641,0.26576,0.94366,0.50292,0.50414,0.5026,0.5045,-2.4942,-2.4995,0.093774,0.017831,
    0.14366,0.83715,4.5273,4.7271,0.14269,0.037536,-0.022591,0.52906,0.001988,4.7502,5.4628,0.66573,0.011908,
    4.5497,1.9213,0.00753,-0.005321,0.023623,0.005314,0.001238,0.001574,0.000838,0.003305,-0.01986,0.010026,
    0.86782,0.018409,0.012156,0.84128,0.000649,0.024789,0.12645,]
LSD = [1.5391,1.5461,1.571,0.085962,0.14197,0.14011,0.029847,7.7481,1.5817,1.315,0.1832,0.2132,1.6879,4.0278,
    1.5703,0.13348,0.40153,0.23059,0.28829,0.28875,0.28866,0.28828,1.2845,1.214,0.49942,0.016283,0.35074,
    2.0807,1.5988,1.5128,0.17876,0.063261,0.041128,1.0407,0.003985,1.5602,4.7122,0.22325,0.060481,1.5545,
    5.5137,0.021821,0.028389,0.038956,0.012999,0.002403,0.006848,0.005137,0.012113,0.66221,0.074086,0.8429,
    0.3745,0.062142,2.0908,0.003598,0.04471,0.22442,]
GW = [-0.14075,0.083625,0.14714,-0.10189,0.1092,-0.12167,0.048296,-0.030219,-0.099554,-0.017528,-0.18321,
    0.011485,-0.15477,0.18799,-0.028628,-0.11279,-0.10833,0.021094,0.021828,-0.098842,0.037413,0.079324,
    0.28158,-0.08612,-0.11525,-0.029016,0.12324,-0.13886,0.043895,-0.23457,0.39827,-0.26077,0.19997,0.054698,
    -0.14866,-0.007351,-0.01877,0.077779,-0.11758,-0.068358,0.11193,0.052959,-0.12874,-0.087317,-0.12888,
    0.11748,0.070875,0.12475,0.064504,0.14555,0.12845,-0.041393,-0.029674,0.047224,-0.16568,0.018795,0.54527,
    -0.081729,]
GMU = [4.9436,4.9289,4.9322,0.015854,0.014272,0.010611,0.051838,13.895,3.8387,8.5655,0.19984,0.91075,1.5882,
    12.243,-3.0231,-0.006452,0.35171,0.95212,0.53671,0.50648,0.49636,0.50378,-2.0869,-2.0966,0.10305,0.017691,
    0.12208,0.7114,4.7522,4.9407,0.13337,0.037349,-0.021495,0.52326,0.001956,4.9612,5.6162,0.65634,0.012581,
    4.7535,1.6327,0.006399,-0.004522,0.023067,0.005296,0.001199,0.001537,0.000869,0.003296,-0.034267,0.010539,
    0.85769,0.021592,0.013333,0.71491,0.000674,0.023733,0.12673,]
GSD = [1.4292,1.4449,1.4559,0.084447,0.14785,0.15009,0.029599,7.752,1.6538,1.4719,0.17686,0.2069,1.7474,
    3.7863,1.4867,0.13285,0.5081,0.21351,0.2783,0.28436,0.28795,0.28871,1.2732,1.2049,0.50318,0.016241,
    0.32737,1.9412,1.4514,1.4039,0.16871,0.063113,0.039272,1.0284,0.003931,1.4529,4.6687,0.22409,0.060166,
    1.4426,5.1289,0.020295,0.026239,0.03817,0.012926,0.002338,0.006721,0.005009,0.011957,0.68181,0.072555,
    0.83557,0.32662,0.062886,1.9506,0.003551,0.043324,0.22384,]


def _design_row(g):
    row = [g[k] for k in FEATS]
    row += [g[a] * g[b] for a, b in INTER]
    return row


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def predict_probs(elig):
    probs = []
    for g in elig:
        x = _design_row(g)
        zl = LB + sum(w * (v - m) / s for w, v, m, s in zip(LW, x, LMU, LSD))
        pl = 1.0 / (1.0 + math.exp(-max(min(zl, 30.0), -30.0)))
        yh = GB + sum(w * (v - m) / s for w, v, m, s in zip(GW, x, GMU, GSD))
        base = g["fit_level"] if g["slope"] > 0 else g["level"]
        fut_daily = math.exp(math.log(base + 1.0) + yh) - 1.0
        total = g["visits"] + 30.0 * max(fut_daily, 0.0)
        margin = math.log(max(total, 1.0) / 100000.0)
        sig = SIG_LO if g["slope"] < 0.03 else SIG_MID if g["slope"] < 0.1 else SIG_HI
        pg = _phi(margin / max(sig, 0.3))
        pe = _phi(g["proj_margin"] / SIG_EXP)
        p = max(pl, 1e-9) ** WA * max(pg, 1e-9) ** WB * max(pe, 1e-9) ** WC
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        z = math.log(p / (1.0 - p))
        probs.append(1.0 / (1.0 + math.exp(-(CAL_A * z + CAL_B))))
    return probs


def choose_k(probs_sorted, drift, drift_known=True):
    """List length maximising expected hidden points, computed exactly.

    Week-kind mixture: with probability p0 the week is a nothing week
    (drift-based; 2/17 base rate when drift is unobserved) and the empty
    list scores; otherwise candidates break out independently with the
    fitted probabilities, conditioned on at least one success (15 of 17
    hidden weeks have breakouts). For each list length k <= 10 the
    distribution of the discounted hit sum over the top-k is enumerated
    over subsets, combined with the Poisson-binomial hit-count
    distribution of the remaining candidates, and the expected points
    2 * (P(score>=0.2) + P(score>=0.4) + P(score>=0.6)) are evaluated
    in closed form.
    """
    ps = [min(max(p, 0.0), 0.999) for p in probs_sorted]
    n = len(ps)
    if n == 0:
        return 0
    p0 = 1.0 / (1.0 + math.exp((drift - 0.885) / 0.012)) if drift_known else 2.0 / 17.0
    # suffix hit-count distributions, counts capped at 11 (11 means >= 11)
    suf = [[0.0] * 12 for _ in range(n + 1)]
    suf[n][0] = 1.0
    for i in range(n - 1, -1, -1):
        p = ps[i]
        row, nxt = suf[i], suf[i + 1]
        for c in range(12):
            row[c] = nxt[c] * (1.0 - p) + (nxt[c - 1] * p if c > 0 else 0.0)
        row[11] += nxt[11] * p
    p_none = suf[0][0]
    cond = (1.0 - p0) / max(1.0 - p_none, 1e-12)
    best_k = 0
    best_e = 5.0 * p0
    kmax = min(10, n)
    for k in range(1, kmax + 1):
        rest = suf[k]
        bar_prob = [0.0, 0.0, 0.0]
        for mask in range(1 << k):
            prob = 1.0
            w = 0.0
            h = 0
            for i in range(k):
                if mask & (1 << i):
                    prob *= ps[i]
                    w += DISC[i]
                    h += 1
                else:
                    prob *= 1.0 - ps[i]
            if prob <= 0.0 or w <= 0.0:
                continue
            for t_rest in range(12):
                pr = rest[t_rest]
                if pr <= 0.0:
                    continue
                t = h + t_rest
                sc = w / S[max(k, min(t, 10))]
                joint = prob * pr
                if sc >= 0.2:
                    bar_prob[0] += joint
                if sc >= 0.4:
                    bar_prob[1] += joint
                if sc >= 0.6:
                    bar_prob[2] += joint
        e = 2.0 * cond * sum(bar_prob)
        if e > best_e:
            best_e = e
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games_raw = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games_raw, list):
        return []
    games = enrich(games_raw)
    elig = [g for g in games if g["elig"]]
    if not elig:
        return []
    probs = predict_probs(elig)
    order = sorted(range(len(elig)), key=lambda i: (-probs[i], elig[i]["id"]))
    ranked = [elig[i]["id"] for i in order]
    psorted = [probs[i] for i in order]
    drift = elig[0]["drift"]
    k = choose_k(psorted, drift, bool(elig[0].get("drift_known")))
    return ranked[:k]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    args = sys.argv[1:]
    if len(args) >= 2:
        pairs = [(args[0], args[1])]
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        pairs = []
        for name in names:
            if name.endswith(".in"):
                pairs.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, name[:-3] + ".out")))
    for in_path, out_path in pairs:
        try:
            with open(in_path, "rb") as fh:
                text = fh.read().decode("utf-8-sig")
            snapshot = json.loads(text)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        payload = json.dumps({"ranked": ranked})
        try:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(payload + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
