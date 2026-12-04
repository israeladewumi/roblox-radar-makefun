"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot from the input directory (default /input, override with
MAKEFUN_INPUT_DIR) and writes a ranked shortlist of at most 10 game ids to
the matching file in the output directory (default /output, override with
MAKEFUN_OUTPUT_DIR).  A game is eligible below 25,000 visits and breaks out
when its visits reach 100,000 within the following 30 days.

Method, fitted on the 12 public practice snapshots:
  * platform drift from established games scales every forecast and
    identifies the kind of week (viral / normal / quiet / nothing broke out);
  * each eligible game gets a mechanistic 30-day projection from a
    spike-robust recent level and a shrunk log-linear growth slope, with
    momentum decaying toward the drift at a rate set by staying power
    (favorites share and session length), under two paths (sustain/stall)
    mixed by a fitted sustain probability;
  * one-day spike traps are projected from their pre-spike base;
  * the projection feeds a regularised logistic model blended with a
    direct feature logistic model, plus a small late-riser floor; games
    with at most five days of history use a dedicated launch submodel
    (level, staying power and drift separate launch growers from faders);
  * list length maximises the exact expected bounty points under the
    fitted probabilities, with an empty-week posterior from the drift.
Standard library only; fully deterministic.
"""

import json
import math
import os
import statistics

# --------------------------------------------------------------------------
# Fitted constants (leave-one-snapshot-out validated on the practice set)
# --------------------------------------------------------------------------
BLEND_MECH = 0.75
# projection: ad, bd, logH0, h1, h2, e0, e1, e2, yw, kex
THETA = (1.0325, 0.0018125, 3.04758872, 0.5825, -0.215625,
         0.0453125, 0.0534375, 0.0290625, 0.58125, 3.875)
ZF = (-3.0749256980956763, 0.5032539492329287)   # log-favorites mean, sd
ZS = (2.459892476786995, 0.6200913324377849)     # log-session mean, sd
# logistic weights on [1, xproj, zfav, zsess, jpen, jpen2, ageh, launch,
# young, drift20, ll3, spen, launchX, youngX, xDrift, fade5, b6s5,
# edrift20, eq7520]
W_MECH = (-1.9996152271453522, 1.2019685795979373, 0.3445753799314863,
          0.2267531460378094, -0.1465063139984455, -0.27054175091960647,
          -0.17712365116169831, -0.04911669301264282,
          -0.00017890968316944955, 0.22502588162801607,
          0.1818670791494519, -0.00859026765918413, 0.07892591616740693,
          -0.09882593620376265, -0.3071603669301159, 0.31503827639096227,
          0.1990185445036773, 0.16273850256103067, 0.2911836751119981)
# sustain-probability weights on [1, s, drift20, nhfrac, bs5, ll3, hi]
Q_SUSTAIN = (1.4625, 1.05, 0.68125, 1.9625, 0.68125, -0.3875, -0.375)
# stall path: excess scale, excess shift, log half-life
SPAR = (0.3875, -0.03375, 2.16675947)
# late-riser floor on [1, drift20, ageh, ll3]
LATE = (-5.25, 0.675, -1.75, 0.48125)
# direct logistic weights on [1, ll3, bs5, b6s5, b3s5, r, zfav, zsess,
# jpen, jpen2, ageh, launch, young, drift20, lb, spen, fade5, ll3xbs,
# launchLl3, youngBs]
W_PURE = (-1.8646163316233821, 1.1489228168117778, 1.6369106609142825,
          0.6307702631644654, 0.26510619210803615, 0.2764605083757456,
          0.4992570677606018, 0.42267395942816494, -0.4787081225842237,
          -0.8047316871730407, -0.4423364607987701, 0.20622921767427316,
          0.3112447781647604, 1.3985474101480135, 0.0191541519787259,
          -0.023115394916754885, 1.0020993364258086,
          0.02272499098241301, -0.18918950207755847,
          0.32920387455364825)
# launch submodel (games with at most 5 days of history) on [1, ll3,
# hi-level hinge, low-level hinge, zfav, zsess, drift20, bs5, b3s5, jpen,
# edrift20, ll3xdrift, stayxdrift]
W_LAUNCH = (-2.2414448470848294, 0.32671628684446763,
            -0.07751004882066996, -0.717277075792606, 0.4399997240653669,
            0.496010035607074, 0.5031810149373763, 0.6025902272019131,
            0.2746102133207848, -0.0005132920834525304,
            0.38690424926524336, -0.6232845217344053,
            0.535234698511798)
LAUNCH_MAX_NH = 5
# week-kind drift (mean, sd) and hidden-set priors
KIND_STATS = {
    "quiet": (-0.008082504927365633, 0.003652047126443509, 6.0 / 17.0),
    "normal": (0.000999234346683632, 0.0035, 3.0 / 17.0),
    "viral": (0.026521082380330244, 0.0035, 6.0 / 17.0),
    "empty": (-0.023163447007112037, 0.0035, 2.0 / 17.0),
}
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [0.0]
for _w in RANK_W:
    IDEAL.append(IDEAL[-1] + _w)
ELIGIBLE_LIMIT = 25000
BREAKOUT_TARGET = 100000


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 40 else 1.0
    ez = math.exp(z) if z > -40 else 0.0
    return ez / (1.0 + ez)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def slope_log(d):
    n = len(d)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = 0.0
    num = 0.0
    for x in range(n):
        den += (x - mx) ** 2
        num += (x - mx) * (ys[x] - my)
    return num / den if den else 0.0


def shrink_sxx(n, c=8.0):
    sxx = n * (n * n - 1) / 12.0
    return sxx / (sxx + c) if sxx > 0 else 0.0


def winsorize(h):
    w = []
    for t, x in enumerate(h):
        if t == 0:
            w.append(x)
        else:
            cap = 3.0 * statistics.median(h[max(0, t - 3):t]) + 30.0
            w.append(min(x, cap))
    return w


def as_float(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def daily_series(game):
    raw = game.get("daily_visits") or []
    if not isinstance(raw, list):
        raw = []
    d = []
    for x in raw:
        v = as_float(x, 0.0)
        d.append(v if v > 0 else 0.0)
    try:
        age = int(game.get("days_since_release") or len(d))
    except (TypeError, ValueError):
        age = len(d)
    if age < 1:
        age = 1
    if len(d) == 14 and age < 14:
        d = d[14 - age:]
    return d, age


def platform_drift(games):
    established = []
    slopes = []
    for g in games:
        if not isinstance(g, dict):
            continue
        raw = g.get("daily_visits") or []
        if len(raw) >= 4:
            d = [max(as_float(x, 0.0), 0.0) for x in raw]
            s = slope_log(d)
            slopes.append(s)
            if as_float(g.get("visits"), 0.0) >= ELIGIBLE_LIMIT:
                established.append(s)
    if len(established) >= 5:
        return statistics.median(established)
    if slopes:
        return statistics.median(slopes)
    return 0.0


def eligible_drift(games, drift):
    slopes = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if as_float(g.get("visits"), 0.0) < ELIGIBLE_LIMIT:
            h, _age = daily_series(g)
            if len(h) >= 5:
                slopes.append(slope_log(winsorize(h)))
    if not slopes:
        return drift, drift
    slopes.sort()
    return slopes[len(slopes) // 2], slopes[min(len(slopes) - 1, int(0.75 * len(slopes)))]


def game_features(game, drift, edrift, eq75):
    h, age = daily_series(game)
    visits = max(as_float(game.get("visits"), 0.0), 0.0)
    fav_n = max(as_float(game.get("favorites"), 0.0), 0.0)
    sess_raw = game.get("avg_session_min", 10.0)
    sess = as_float(sess_raw, 10.0) if sess_raw else 10.0
    nh = len(h)
    need = max(float(BREAKOUT_TARGET) - visits, 1.0)
    need_day = need / 30.0
    w = winsorize(h) if nh else [0.0]
    l3 = mean(w[-3:]) if nh else 0.0
    b = slope_log(w) if nh >= 2 else 0.0
    b6 = slope_log(w[-6:]) if nh >= 3 else b
    b3 = slope_log(w[-3:]) if nh >= 3 else b
    b_s = drift + (b - drift) * shrink_sxx(nh)
    b6_s = drift + (b6 - drift) * shrink_sxx(min(nh, 6))
    b3_s = drift + (b3 - drift) * shrink_sxx(min(nh, 3))
    if nh >= 6:
        r = math.log((mean(w[-3:]) + 1.0) / (mean(w[-6:-3]) + 1.0))
    elif nh >= 2:
        r = b_s * 3.0
    else:
        r = 0.0
    jump = 0.0
    for t in range(1, nh):
        prev = h[max(0, t - 3):t]
        jump = max(jump, math.log((h[t] + 1.0) / (statistics.median(prev) + 1.0)))
    jpen = max(0.0, jump - 1.05)
    total = sum(h)
    spike_share = (max(h) / total) if (nh >= 6 and total > 0) else 0.0
    base_med = statistics.median(w)
    f = {
        "nh": nh, "age": age, "visits": visits, "need": need,
        "l3": l3, "base_med": base_med,
        "ll3": max(-6.0, min(2.0, math.log((l3 + 1.0) / need_day))),
        "lb": max(-6.0, min(2.0, math.log((base_med + 1.0) / need_day))),
        "b_s": b_s, "b6_s": b6_s, "b3_s": b3_s,
        "fade": max(0.0, b_s - b3_s),
        "r": max(-2.0, min(2.0, r)),
        "jpen": jpen, "jpen2": jpen * jpen,
        "spen": max(0.0, spike_share - 0.30),
        "lfav": math.log((fav_n + 15.0) / (visits + 300.0)),
        "lsess": math.log(max(sess, 0.5)),
        "ageh": max(0.0, math.log(age / 55.0)) if age > 55 else 0.0,
        "launch": 1.0 if age <= 2 else 0.0,
        "young": 1.0 if age <= 4 else 0.0,
        "drift": drift, "edrift": edrift, "eq75": eq75,
    }
    return f


def project_x(f, stall=False):
    ad, bd, log_h0, h1, h2, e0, e1, e2, yw, kex = THETA
    zfav = (f["lfav"] - ZF[0]) / ZF[1]
    zsess = (f["lsess"] - ZS[0]) / ZS[1]
    s = 0.5 * (zfav + zsess)
    drift = f["drift"]
    drift_f = ad * drift + bd
    excess_obs = min(max(f["b_s"] - drift, -0.08), 0.32)
    excess_launch = e0 + e1 * s + e2 * drift * 20.0
    if f["nh"] <= 2:
        excess = excess_launch
    elif f["nh"] <= 4:
        excess = (1.0 - yw) * excess_obs + yw * excess_launch
    else:
        excess = excess_obs
    excess = excess * (1.0 + kex * drift)
    l0 = f["l3"] * math.exp(min(max(f["b_s"], -0.10), 0.35))
    spike = f["jpen"] > 0.35
    if spike:
        excess = min(excess, 0.0)
        l0 = f["base_med"] * math.exp(drift_f)
    if stall:
        if not spike:
            excess = excess * SPAR[0] + SPAR[1]
        half_life = math.exp(SPAR[2])
    else:
        half_life = min(max(math.exp(log_h0 + h1 * s + h2 * drift * 20.0), 4.0), 60.0)
    proj = 0.0
    for t in range(1, 31):
        cum = drift_f * t + excess * half_life * (1.0 - math.exp(-t / half_life))
        if cum > 4.6:
            cum = 4.6
        proj += l0 * math.exp(max(-20.0, min(12.0, cum)))
    return math.log(max(proj, 1e-9) / f["need"]), s


def dot(weights, xs):
    total = 0.0
    for w, x in zip(weights, xs):
        total += w * x
    return total


def mech_prob(f, x, zfav, zsess):
    drift20 = f["drift"] * 20.0
    xs = (1.0, x, zfav, zsess, f["jpen"], f["jpen2"], f["ageh"],
          f["launch"], f["young"], drift20, f["ll3"], f["spen"],
          f["launch"] * x, f["young"] * x, x * drift20,
          f["fade"] * 5.0, f["b6_s"] * 5.0,
          f["edrift"] * 20.0, f["eq75"] * 20.0)
    return sigmoid(dot(W_MECH, xs))


def launch_prob(f, zfav, zsess):
    drift20 = f["drift"] * 20.0
    xs = (1.0, f["ll3"], max(0.0, f["ll3"] + 0.5),
          max(0.0, -f["ll3"] - 1.2), zfav, zsess, drift20,
          f["b_s"] * 5.0, f["b3_s"] * 5.0, f["jpen"],
          f["edrift"] * 20.0, f["ll3"] * drift20,
          (zfav + zsess) * f["drift"] * 10.0)
    return sigmoid(dot(W_LAUNCH, xs))


def breakout_prob(f):
    zfav = (f["lfav"] - ZF[0]) / ZF[1]
    zsess = (f["lsess"] - ZS[0]) / ZS[1]
    if f["nh"] <= LAUNCH_MAX_NH:
        return launch_prob(f, zfav, zsess)
    x_a, s = project_x(f, stall=False)
    x_b, _s = project_x(f, stall=True)
    p_a = mech_prob(f, x_a, zfav, zsess)
    p_b = mech_prob(f, x_b, zfav, zsess)
    drift20 = f["drift"] * 20.0
    z_sustain = (1.0, s, drift20, min(f["nh"], 14) / 14.0,
                 f["b_s"] * 5.0, f["ll3"], max(0.0, f["ll3"] + 0.5))
    pi = sigmoid(dot(Q_SUSTAIN, z_sustain))
    p_mech = pi * p_a + (1.0 - pi) * p_b
    if f["nh"] >= 5:
        p_late = sigmoid(LATE[0] + LATE[1] * drift20
                         + LATE[2] * f["ageh"] + LATE[3] * f["ll3"])
        p_mech = 1.0 - (1.0 - p_mech) * (1.0 - p_late)
    xs_pure = (1.0, f["ll3"], f["b_s"] * 5.0, f["b6_s"] * 5.0,
               f["b3_s"] * 5.0, f["r"], zfav, zsess, f["jpen"],
               f["jpen2"], f["ageh"], f["launch"], f["young"], drift20,
               f["lb"], f["spen"], f["fade"] * 5.0,
               f["ll3"] * f["b_s"] * 5.0, f["launch"] * f["ll3"],
               f["young"] * f["b_s"] * 5.0)
    p_pure = sigmoid(dot(W_PURE, xs_pure))
    return BLEND_MECH * p_mech + (1.0 - BLEND_MECH) * p_pure


def empty_posterior(drift):
    log_posts = {}
    for kind, (mu, sd, prior) in KIND_STATS.items():
        log_posts[kind] = (math.log(prior) - math.log(sd)
                           - 0.5 * ((drift - mu) / sd) ** 2)
    top = max(log_posts.values())
    posts = {k: math.exp(v - top) for k, v in log_posts.items()}
    return posts["empty"] / sum(posts.values())


def choose_length(probs, q_empty):
    # Exact expected bounty points for each list length under independent
    # breakout probabilities: enumerate hit subsets of the top 10 and fold
    # in the tail breakout-count distribution (capped at 10).
    if not probs:
        return 0
    top = probs[:10]
    m = len(top)
    tail_dist = [0.0] * 11
    tail_dist[0] = 1.0
    for p in probs[10:]:
        nxt = [0.0] * 11
        for k in range(11):
            if tail_dist[k] == 0.0:
                continue
            if k < 10:
                nxt[k] += tail_dist[k] * (1.0 - p)
                nxt[k + 1] += tail_dist[k] * p
            else:
                nxt[10] += tail_dist[k]
        tail_dist = nxt
    # subset table: (probability, hits in top, gains per length 1..m)
    subsets = []
    for mask in range(1 << m):
        prob = 1.0
        hits = 0
        gains = [0.0] * (m + 1)
        run = 0.0
        for i in range(m):
            if mask & (1 << i):
                prob *= top[i]
                hits += 1
                run += RANK_W[i]
            else:
                prob *= 1.0 - top[i]
            gains[i + 1] = run
        subsets.append((prob, hits, gains))
    p_none = 1.0
    for p in probs:
        p_none *= 1.0 - p
    p_nz = 1.0 - p_none
    best_len = 0
    best_val = q_empty * 5.0
    if p_nz <= 0:
        return 0
    for length in range(1, m + 1):
        total = 0.0
        for prob, hits, gains in subsets:
            if prob == 0.0:
                continue
            gain = gains[length]
            for k in range(11):
                pk = tail_dist[k]
                if pk == 0.0 or (hits == 0 and k == 0):
                    continue
                tc = hits + k
                if tc > 10:
                    tc = 10
                n = length if length >= tc else tc
                score = gain / IDEAL[n]
                total += prob * pk * 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))
        val = (1.0 - q_empty) * total / p_nz
        if val > best_val + 1e-12:
            best_val = val
            best_len = length
    return best_len


def solve_snapshot(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    edrift, eq75 = eligible_drift(games, drift)
    scored = []
    seen = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if as_float(g.get("visits"), float(ELIGIBLE_LIMIT)) >= ELIGIBLE_LIMIT:
            continue
        f = game_features(g, drift, edrift, eq75)
        scored.append((gid, breakout_prob(f)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    probs = [p for _gid, p in scored]
    length = choose_length(probs, empty_posterior(drift))
    picks = [gid for gid, _p in scored[:length]]
    # final validation: unique, eligible, at most 10
    eligible = {gid for gid, _p in scored}
    out = []
    used = set()
    for gid in picks:
        if gid in eligible and gid not in used and len(out) < 10:
            out.append(gid)
            used.add(gid)
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        picks = []
        try:
            with open(in_path, "rb") as fh:
                snapshot = json.loads(fh.read().decode("utf-8-sig"))
            picks = solve_snapshot(snapshot)
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}, separators=(",", ":")))
            fh.write("\n")


if __name__ == "__main__":
    main()
