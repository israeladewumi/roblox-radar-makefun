import json
import math
import os
import sys


def _f(x, default=0.0):
    try:
        v = float(x)
    except Exception:
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return v


def clean_game(g):
    if not isinstance(g, dict):
        return None
    gid = g.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    vis = _f(g.get("visits"), 0.0)
    fav = _f(g.get("favorites"), 0.0)
    sess = _f(g.get("avg_session_min"), 0.0)
    age = _f(g.get("days_since_release"), 30.0)
    dv = g.get("daily_visits")
    d = []
    if isinstance(dv, list):
        for x in dv:
            v = _f(x, 0.0)
            d.append(v if v > 0 else 0.0)
    if vis < 0:
        vis = 0.0
    if fav < 0:
        fav = 0.0
    if sess < 0:
        sess = 0.0
    if age < 1:
        age = 1.0
    return (gid, vis, fav, sess, age, d)


def _ols(pts):
    n = len(pts)
    if n < 2:
        return 0.0, (pts[0][1] if pts else 0.0), 0.0, 0.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    sl = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den > 0 else 0.0
    ss = sum((p[1] - my) ** 2 for p in pts)
    res = sum((p[1] - (my + sl * (p[0] - mx))) ** 2 for p in pts)
    r2 = 1.0 - res / ss if ss > 1e-12 else 0.0
    return sl, my - sl * mx, r2, math.sqrt(res / n)


def _geom(lvl, s, m):
    if m <= 0 or lvl <= 0:
        return 0.0
    if abs(s) < 1e-12:
        return lvl * m
    es = math.exp(s)
    if s > 0:
        tc = int(14.0 / s)
        if tc < m:
            part = lvl * es * (math.exp(s * tc) - 1.0) / (es - 1.0) if tc > 0 else 0.0
            return part + lvl * math.exp(14.0) * (m - tc)
    return lvl * es * (math.exp(s * m) - 1.0) / (es - 1.0)


def _proj(lvl, s, days=30, grow=None, decay=0.15):
    if grow is None:
        grow = days
    tot = _geom(lvl, s, grow)
    if days > grow:
        peak = lvl * math.exp(min(s * grow, 14.0))
        m = days - grow
        ed = math.exp(-decay)
        tot += peak * ed * (1.0 - math.exp(-decay * m)) / (1.0 - ed)
    return tot


def _slope_req(lvl, need):
    if lvl <= 0:
        return 1.0
    lo, hi = -0.5, 1.2
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _proj(lvl, mid) < need:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _dneed(lvl, s, need):
    if lvl <= 0:
        return 60.0
    if _geom(lvl, s, 60) < need:
        return 60.0
    lo, hi = 1, 60
    while lo < hi:
        mid = (lo + hi) // 2
        if _geom(lvl, s, mid) >= need:
            hi = mid
        else:
            lo = mid + 1
    return float(lo)


def _med(v):
    if not v:
        return 0.0
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def drift_of(games):
    ratios = []
    slopes = []
    for g in games:
        vis, d = g[1], g[5]
        if vis >= 25000 and len(d) >= 6:
            a = sum(d[:3]) / 3.0
            b = sum(d[-3:]) / 3.0
            if a > 0:
                ratios.append(math.log((b + 1.0) / (a + 1.0)))
            pts = [(i, math.log(x + 1.0)) for i, x in enumerate(d) if x > 0]
            if len(pts) >= 4:
                slopes.append(_ols(pts)[0])
    return _med(ratios), _med(slopes), len(ratios)


def game_feats(g, drift, drifts):
    gid, vis, favn, sess, age, d = g
    n = len(d)
    lvl3 = sum(d[-3:]) / max(1, min(3, n)) if n else 0.0
    last1 = d[-1] if n else 0.0
    pts = [(i, math.log(x + 1.0)) for i, x in enumerate(d) if x > 0]
    nnz = len(pts)
    slope, _ic, r2, resid = _ols(pts)
    if nnz >= 2:
        ws = [math.sqrt(d[int(p[0])]) + 1.0 for p in pts]
        sw = sum(ws)
        mx = sum(w * p[0] for w, p in zip(ws, pts)) / sw
        my = sum(w * p[1] for w, p in zip(ws, pts)) / sw
        den = sum(w * (p[0] - mx) ** 2 for w, p in zip(ws, pts))
        slope_w = sum(w * (p[0] - mx) * (p[1] - my) for w, p in zip(ws, pts)) / den if den > 0 else slope
    else:
        slope_w = slope
    pts_r = [p for p in pts if p[0] >= n - 7]
    pts_e = [p for p in pts if p[0] < n - 7]
    slope_r = _ols(pts_r)[0] if len(pts_r) >= 2 else slope
    slope_e = _ols(pts_e)[0] if len(pts_e) >= 2 else slope
    accel = slope_r - slope_e if (len(pts_r) >= 2 and len(pts_e) >= 2) else 0.0
    jumps = []
    ups = 0.0
    pairs = 0
    for i in range(1, n):
        if d[i - 1] > 0 and d[i] > 0:
            jumps.append(math.log(d[i] + 1.0) - math.log(d[i - 1] + 1.0))
            pairs += 1
            if d[i] > d[i - 1]:
                ups += 1
            elif d[i] == d[i - 1]:
                ups += 0.5
    mj = max(jumps) if jumps else 0.0
    upfrac = ups / pairs if pairs else 0.5
    sd = sum(d)
    spike = (max(d) / sd) if sd > 0 else 0.0
    r2c = r2 if r2 > 0 else 0.0
    clean = slope * r2c / (1.0 + max(0.0, mj - 0.9) * 1.5)
    slope_r2 = slope * r2c
    fav = favn / vis if vis > 0 else 0.0
    if fav > 1:
        fav = 1.0
    logfav = math.log(fav + 0.002)
    logsess = math.log(sess + 0.3)
    stay = (logfav - math.log(0.05)) + 0.8 * (logsess - math.log(12.0))
    need = max(100000.0 - vis, 1.0)
    flat30 = 30.0 * lvl3 / need
    m30 = math.log((vis + _proj(lvl3, clean)) / 100000.0)
    m30r = math.log((vis + _proj(lvl3, slope_r2)) / 100000.0)
    m14 = math.log((vis + _proj(lvl3, clean, grow=10)) / 100000.0)
    m21 = math.log((vis + _proj(lvl3, clean, grow=20)) / 100000.0)
    dn = _dneed(lvl3, clean, need)
    dn_r = _dneed(lvl3, slope_r, need)
    sreq = _slope_req(lvl3, need)
    sreq_m = clean - sreq
    sreq_mr = slope_r - sreq
    nzvals = [x for x in d if x > 0]
    first_lvl = nzvals[0] if nzvals else 0.0
    first_r = math.log((lvl3 + 1.0) / (first_lvl + 1.0)) if nzvals else 0.0
    if nzvals:
        muv = sum(nzvals) / len(nzvals)
        cv = math.sqrt(sum((x - muv) ** 2 for x in nzvals) / len(nzvals)) / muv if muv > 0 else 0.0
    else:
        cv = 0.0
    launch = 1.0 if age < 14 else 0.0
    age1 = 1.0 if age <= 1 else 0.0
    age2 = 1.0 if age <= 2 else 0.0
    age5 = 1.0 if age <= 5 else 0.0
    flat = 1.0 if (abs(slope) < 0.03 and nnz >= 8) else 0.0
    grow_r = math.log((lvl3 + 1.0) / (sum(d[:3]) / 3.0 + 1.0)) if n >= 3 else 0.0
    shrink = nnz / (nnz + 4.0) if nnz else 0.0
    r2_adj = r2c * max(0.0, (nnz - 2.0) / nnz) if nnz else 0.0
    clean_s = slope * r2_adj * shrink / (1.0 + max(0.0, mj - 0.9) * 1.5)
    sust = min(slope_e, slope_r) * r2_adj if (len(pts_r) >= 2 and len(pts_e) >= 2) else clean_s
    if nnz >= 3:
        mxp = sum(p[0] for p in pts) / nnz
        sxx = sum((p[0] - mxp) ** 2 for p in pts)
        slope_t = slope / (resid / math.sqrt(sxx)) if (sxx > 0 and resid > 1e-9) else 0.0
        slope_t = max(-8.0, min(8.0, slope_t))
    else:
        slope_t = 0.0
    if nnz >= 2:
        _sl, _ic2, _r2x, _rx = _ols(pts)
        lvl_fit = math.exp(max(-2.0, min(12.0, _ic2 + _sl * (n - 1)))) - 1.0
    else:
        lvl_fit = lvl3
    lvl_use = 0.5 * (lvl3 + lvl_fit)
    m30s = math.log((vis + _proj(lvl3, clean_s)) / 100000.0)
    m30f = math.log((vis + _proj(lvl_use, clean_s)) / 100000.0)
    m30d = math.log((vis + _proj(lvl3, clean_s + drifts)) / 100000.0)
    dn_s = _dneed(lvl3, clean_s, need)
    dn_f = _dneed(lvl_use, clean_s, need)
    dn_h = max(0.0, 30.0 - dn_s) / 10.0
    logfirst = math.log(first_lvl + 2.0)
    first_hi = launch * max(0.0, logfirst - math.log(1200.0))
    launch_m = math.log((vis + _proj(lvl3, clean_s + 0.03 * stay)) / 100000.0) if launch else m30s
    clean_w = slope_w * r2_adj * shrink / (1.0 + max(0.0, mj - 0.9) * 1.5)
    m30w = math.log((vis + _proj(lvl_use, clean_w)) / 100000.0)
    dn_w = _dneed(lvl_use, clean_w, need)
    dn_hw = max(0.0, 30.0 - dn_w) / 10.0
    sreq_mw = clean_w - sreq
    m14s = math.log((vis + _proj(lvl_use, clean_w, grow=12)) / 100000.0)
    slope_l3 = _ols(pts[-3:])[0] if nnz >= 3 else slope
    last_jump = jumps[-1] if jumps else 0.0
    dur = max(6.0, min(30.0, 12.0 + 5.0 * stay))
    dur_m = math.log((vis + _proj(lvl_use, clean_w, grow=int(round(dur)))) / 100000.0)
    spike_r = (max(d[-3:]) / sum(d[-7:])) if n >= 3 and sum(d[-7:]) > 0 else 0.0
    first_share = (first_lvl / vis) if vis > 0 else 0.0
    loglvl = math.log(lvl3 + 2.0)
    f = [
        1.0, math.log(vis + 10.0), loglvl, lvl3 / 1000.0, slope, slope_r, slope_e, accel,
        r2c, resid, mj, upfrac, spike, clean, slope_r2, fav, logfav, sess / 10.0, logsess, stay,
        math.log(age), launch, age2, age5, nnz / 14.0, min(flat30, 3.0), m30, m14, m21, dn / 30.0,
        sreq_m, sreq_mr, first_r, cv, drift, drifts, drift * clean, drift * m30,
        clean * stay, m30 * stay, launch * loglvl, age2 * stay, flat * stay, flat * loglvl,
        0.5, 0.5, 0.5, math.log((max(d) if d else 0.0) + 2.0), last1 / (lvl3 + 1.0), grow_r,
        slope_w, m30r, dn_r / 30.0, vis / 25000.0, math.log(need),
        clean_s, m30s, dn_s / 30.0, dn_h, dn_h * stay, sust, slope_t / 4.0, logfirst, first_hi,
        launch * stay, launch * clean_s, age1 * drift, age1 * loglvl, age1 * stay,
        age2 * loglvl, clean_s - drifts, m30d, math.log(lvl_fit + 2.0), m30f, dn_f / 30.0, r2_adj,
        launch_m, age1, math.log(nnz + 1.0),
        m30w, dn_w / 30.0, sreq_mw, dn_hw, stay * stay / 4.0, logfav * logsess / 4.0, m14s,
        clean_s * stay * stay / 4.0,
        slope_l3, last_jump, dur_m, dn_hw * drift, m30w * drift, sust - drifts,
        dn_hw * (1.0 - launch), launch * dur_m, spike_r, launch * min(slope, 0.0),
        first_share, dn_hw * stay,
    ]
    return f, m30w, dn_w


MU = [0,8.0678,4.7393,0.2973,0.015986,0.015292,0.0055205,0.0097008,0.41832,0.21304,0.6498,0.49014,0.2059,0.0045062,0.0082887,0.052467,-3.0617,1.3899,2.4907,-0.061257,3.5728,0.25634,0.056344,0.14366,0.85226,0.099921,-2.2131,-2.7216,-2.4053,1.8516,-0.15499,-0.1442,0.16253,0.38907,-0.015256,-0.0011265,0.0042281,0.086726,0.0042826,0.22266,1.4338,-0.0030561,-0.029248,1.4569,0.49742,0.49586,0.49683,5.2627,1.0417,1.4755,0.020762,-2.1547,1.7368,0.246,11.447,0.0027634,-2.4074,1.9235,0.017161,-0.0010714,-0.0040985,0.018013,4.5803,0.017272,-0.030639,-0.0010009,-0.00071748,0.10264,-0.0021823,0.28699,0.0038899,-2.3842,4.7258,-2.4026,1.9266,0.30828,-2.4084,0.022366,2.4668,-2.4,1.925,-0.15653,0.015441,0.23557,-1.8462,-2.7138,0.00069716,0.010281,0.028281,-2.7171,0.0033069,0.063434,-0.0029719,0.012301,-0.70159,0.23011,-0.014059,0.094761,-0.0010544]
SD = [1,1.3036,1.51,0.47045,0.10018,0.15101,0.10548,0.14178,0.34494,0.21198,0.83623,0.1759,0.1832,0.080781,0.082966,0.029847,0.56816,0.77481,0.59926,0.96877,1.5817,0.43661,0.23058,0.35074,0.2877,0.1673,1.8027,1.2872,1.5556,0.37571,0.10835,0.17914,0.91059,0.44153,0.20329,0.018509,0.016912,0.57575,0.080471,2.8571,2.5084,0.24714,0.59775,2.063,0.28867,0.28869,0.28926,1.6507,0.42341,2.4219,0.10864,1.8669,0.5253,0.2552,0.071477,0.034707,1.3442,0.25134,0.12582,0.14567,0.046759,1.0598,1.5156,0.11027,0.50569,0.017571,0.026971,0.69656,0.16224,1.2022,0.033517,1.3933,1.4883,1.3421,0.24398,0.2746,1.3616,0.14787,0.51077,1.3451,0.24657,0.079112,0.1165,0.31251,0.3531,1.2213,0.0137,0.29689,0.48813,1.2336,0.031682,0.5563,0.044894,0.10404,1.3389,0.17348,0.04881,0.17932,0.133]
WR = [9.0498,0.060322,0.019487,-0.092704,-0.0039211,-0.017929,0.028335,-0.025499,-0.020204,-0.052026,-0.0091076,0.0086459,0.057872,0.027874,-0.12663,-0.024898,0.023555,0.0019721,0.019472,0.02345,-0.013641,0.0097713,0.040171,0.023653,0.033015,-0.0021164,0.087783,0.071871,0.079383,-0.035154,0.034493,-0.0068211,-0.076241,-0.10743,0.027286,0.027325,0.040065,0.11952,0.048926,-0.002124,-0.034999,0.044761,-0.016369,0.01621,-0.085033,0.034522,0.036999,0.026774,-0.011039,-0.027514,-0.015165,-0.074649,-0.014608,0.011142,-0.014263,0.046798,0.096688,-0.017979,0.027354,-0.028385,-0.014458,0.092552,0.045622,0.001537,0.018408,-0.0097929,0.066467,-0.013488,0.034628,-0.06533,0.033371,0.15187,0.060233,0.13176,-0.0098068,-0.012931,0.13206,0.16842,-0.0023975,0.10339,0.038855,0.015757,0.014513,0.0039196,-0.0031182,0.099429,-0.026541,0.0045476,0.030996,0.29653,-0.014999,-0.1089,-0.026325,-0.024208,-0.052793,0.018937,0.069549,0.002314,0.031297]
WL = [-6.291,0.11536,0.49321,-0.66365,0.14645,-0.085465,0.052271,-0.16722,-0.2024,-0.49099,0.19234,0.063093,-0.41518,-0.071216,-0.24223,-0.37083,0.50431,0.35999,0.21798,0.40363,-0.29611,-0.29162,-0.63789,0.5379,0.14789,-0.62175,0.12084,-0.094082,-0.045357,-0.44226,0.21419,0.089615,-0.074889,-0.76151,0.065592,0.19821,0.15283,0.31124,0.15714,-0.32479,-0.31712,-0.11882,-0.21591,0.45279,-0.31409,0.14375,0.51143,0.030768,-0.092545,0.46972,0.14112,-0.02263,-0.25832,-0.20244,-0.034011,0.19885,0.046995,-0.45432,0.20146,-0.27223,-0.17708,-0.046962,0.50334,-0.68642,0.14406,-0.40866,0.11521,0.87775,0.1672,0.023052,0.096452,-0.20474,0.61352,0.057663,-0.57905,-1.1152,0.10795,-0.0864,0.13155,0.013257,-0.1871,0.41675,0.48206,-0.2911,0.36893,0.029047,-0.12906,-0.41083,0.50031,0.35891,-0.17914,-1.5452,-0.26616,-0.1996,-0.035333,0.14984,-0.42337,-0.28199,0.21669]
WB = [-0.32445,0.55265,0.28259,0.032047,0.019426,-0.042769,-0.13681,0.22619]
SIGG = {0: 0.63553, 1: 0.50306, 2: 0.26996}
LOG100K = math.log(100000.0)
KIND_PARAMS = {"nothing": (-0.2579, 0.05), "quiet": (-0.0902, 0.05), "normal": (0.0008, 0.05), "viral": (0.2906, 0.05)}
PRIORS = {"nothing": 2 / 17, "quiet": 6 / 17, "normal": 3 / 17, "viral": 6 / 17}
RANGES = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
W = [1 / math.log2(i + 1) for i in range(1, 11)]
S = [0.0]
for _i in range(1, 11):
    S.append(S[-1] + 1 / math.log2(_i + 1))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1.0 - p))


def prob_of(f):
    mu_r = 0.0
    zl = 0.0
    for i in range(len(f)):
        x = (f[i] - MU[i]) / SD[i]
        mu_r += WR[i] * x
        zl += WL[i] * x
    if zl > 12:
        zl = 12.0
    elif zl < -12:
        zl = -12.0
    if f[21] > 0.5:
        grp = 0
    elif f[55] > 0.04:
        grp = 1
    else:
        grp = 2
    zr = _logit(_phi((mu_r - LOG100K) / SIGG[grp]))
    g0 = 1.0 if grp == 0 else 0.0
    g1 = 1.0 if grp == 1 else 0.0
    z = WB[0] + WB[1] * zr + WB[2] * zl + WB[3] * zr * zr + WB[4] * zl * zl + WB[5] * zr * zl + WB[6] * g0 + WB[7] * g1
    if z > 15:
        z = 15.0
    elif z < -15:
        z = -15.0
    return 1.0 / (1.0 + math.exp(-z))


def pb_dist(ps, cap=25):
    dist = [1.0] + [0.0] * cap
    for p in ps:
        nd = [0.0] * (cap + 1)
        q = 1.0 - p
        for i in range(cap + 1):
            di = dist[i]
            if di == 0.0:
                continue
            nd[i] += di * q
            nd[i + 1 if i < cap else cap] += di * p
        dist = nd
    return dist


def kind_posterior(drift, ps_sorted):
    post = {}
    for k, (m, s) in KIND_PARAMS.items():
        post[k] = PRIORS[k] * math.exp(-0.5 * ((drift - m) / s) ** 2) / s
    dist = pb_dist(ps_sorted, cap=25)
    likes = {"nothing": dist[0]}
    for kind, (lo, hi) in RANGES.items():
        likes[kind] = sum(dist[t] for t in range(lo, min(hi, 25) + 1))
    tot = 0.0
    for k in post:
        post[k] *= max(likes[k], 1e-9)
        tot += post[k]
    if tot <= 0:
        return {"nothing": 0.0, "quiet": 0.4, "normal": 0.2, "viral": 0.4}
    return {k: v / tot for k, v in post.items()}


def expected_points(ps_sorted, post):
    eps = []
    for k in range(0, 11):
        lst = ps_sorted[:k]
        by_h = {}
        for mask in range(1 << k):
            pr = 1.0
            earned = 0.0
            h = 0
            for i in range(k):
                if mask >> i & 1:
                    pr *= lst[i]
                    earned += W[i]
                    h += 1
                else:
                    pr *= 1.0 - lst[i]
            by_h.setdefault(h, []).append((earned, pr))
        ph = {}
        cum = {}
        for h, v in by_h.items():
            ph[h] = sum(p for _e, p in v)
            v.sort(key=lambda x: -x[0])
            c = []
            ssum = 0.0
            for e, p in v:
                ssum += p
                c.append((e, ssum))
            cum[h] = c

        def p_ge(h, thr):
            c = cum.get(h, [])
            lo, hi = 0, len(c)
            while lo < hi:
                mid = (lo + hi) // 2
                if c[mid][0] >= thr:
                    lo = mid + 1
                else:
                    hi = mid
            return c[lo - 1][1] if lo > 0 else 0.0

        rest = pb_dist(ps_sorted[k:], cap=25)
        ep = post.get("nothing", 0.0) * (5.0 if k == 0 else 0.0)
        for kind, (lo, hi) in RANGES.items():
            q = post.get(kind, 0.0)
            if q <= 0:
                continue
            norm = 0.0
            for h, phv in ph.items():
                for t, pt in enumerate(rest):
                    if lo <= h + t <= hi:
                        norm += phv * pt
            if norm <= 0:
                continue
            passp = 0.0
            for bar in (0.2, 0.4, 0.6):
                pb = 0.0
                for h in ph:
                    for t, pt in enumerate(rest):
                        tot = h + t
                        if tot < lo or tot > hi or pt == 0.0:
                            continue
                        denom = S[max(k, min(tot, 10))]
                        pb += p_ge(h, bar * denom - 1e-12) * pt
                passp += pb / norm
            ep += q * 2.0 * passp
        eps.append(ep)
    best = 0
    for k in range(1, 11):
        if eps[k] > eps[best] + 1e-12:
            best = k
    return best, eps


def rank_snapshot(snap):
    games_raw = snap.get("games") if isinstance(snap, dict) else None
    games = []
    seen = set()
    if isinstance(games_raw, list):
        for gr in games_raw:
            g = clean_game(gr)
            if g is None or g[0] in seen:
                continue
            seen.add(g[0])
            games.append(g)
    drift, drifts, nest = drift_of(games)
    rows = []
    for g in games:
        f, m30w, dn_w = game_feats(g, drift, drifts)
        rows.append([g[0], g[1] < 25000, f, m30w, dn_w, 0.0])
    elig = [r for r in rows if r[1]]
    if not elig:
        return [], {}
    # percentile features among eligible (indices 44,45,46 from m30s=56, clean_s=55, loglvl=2)
    for src, dst in ((56, 44), (55, 45), (2, 46)):
        vals = sorted(r[2][src] for r in elig)
        m = len(vals)
        for r in elig:
            v = r[2][src]
            lo, hi = 0, m
            while lo < hi:
                mid = (lo + hi) // 2
                if vals[mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            r[2][dst] = lo / m if m else 0.5
    if len(games) < 30 or nest < 10:
        cand = [r for r in elig if r[4] <= 32 and r[3] > -0.6]
        cand.sort(key=lambda r: (-r[3], r[0]))
        return [r[0] for r in cand[:10]], {}
    for r in elig:
        r[5] = prob_of(r[2])
    elig.sort(key=lambda r: (-r[5], r[0]))
    ps_sorted = [r[5] for r in elig]
    post = kind_posterior(drift, ps_sorted)
    k, _eps = expected_points(ps_sorted, post)
    return [r[0] for r in elig[:k]], {r[0]: r[5] for r in elig}


def fallback_picks(snap):
    try:
        games_raw = snap.get("games") if isinstance(snap, dict) else None
        games = []
        seen = set()
        if isinstance(games_raw, list):
            for gr in games_raw:
                g = clean_game(gr)
                if g is None or g[0] in seen:
                    continue
                seen.add(g[0])
                games.append(g)
        drift, drifts, _nest = drift_of(games)
        cand = []
        for g in games:
            if g[1] >= 25000:
                continue
            _f, m30w, dn_w = game_feats(g, drift, drifts)
            if dn_w <= 30 and m30w > -0.3:
                cand.append((m30w, g[0]))
        cand.sort(key=lambda x: (-x[0], x[1]))
        return [c[1] for c in cand[:10]]
    except Exception:
        return []


def process_file(inp, outp):
    picks = []
    try:
        with open(inp, "rb") as fh:
            raw = fh.read()
        snap = json.loads(raw.decode("utf-8-sig"))
        try:
            picks, _probs = rank_snapshot(snap)
        except Exception:
            picks = fallback_picks(snap)
    except Exception:
        picks = []
    picks = [p for p in picks if isinstance(p, str)][:10]
    seen = set()
    clean = []
    for p in picks:
        if p not in seen:
            seen.add(p)
            clean.append(p)
    text = json.dumps({"ranked": clean}, separators=(",", ":")) + "\n"
    d = os.path.dirname(outp)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        for name in names:
            process_file(os.path.join("/input", name), os.path.join("/output", name[:-3] + ".out"))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
