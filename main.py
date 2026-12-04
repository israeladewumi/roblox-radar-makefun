"""Undervisited Radar: rank the next Roblox breakout.

For each snapshot in /input/<id>.in, write /output/<id>.out holding
{"ranked": [...]} with up to 10 eligible games (visits < 25000) most
likely to pass 100,000 visits within 30 days.

Approach: 95 hand-built features per game (growth slopes with several
robustness variants, projection margins against the visits still
needed, favourite/session staying-power terms, launch-window terms and
within-snapshot percentiles) feed five probability components — a
regularised logistic model, a ridge forecast of future visits turned
into a probability, two one-feature projection models and a pairwise
ranking model (three pair-sampling seeds averaged). The components are
blended on the logit scale and quadratically calibrated. The final
list length is chosen by expected points: the snapshot's platform
drift gives a posterior over week kinds (nothing / quiet / normal /
viral), and each candidate prefix length is scored by enumerating hit
subsets against the scoring rule.

Standard library only, deterministic, no clocks or randomness.
"""

import json
import math
import os
import sys


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s)
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def ols(xs, ys, ws=None):
    """Least-squares (intercept, slope); degenerate input -> (mean y, 0)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    if ws is None:
        ws = [1.0] * n
    sw = sum(ws)
    if sw <= 0:
        return mean(ys), 0.0
    mx = sum(w * x for w, x in zip(ws, xs)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    if sxx <= 0:
        return my, 0.0
    sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
    b = sxy / sxx
    return my - b * mx, b


def slope_of(pts, ws=None):
    if len(pts) < 2:
        return 0.0
    return ols([p[0] for p in pts], [p[1] for p in pts], ws)[1]


def project(r, half_life, lvl):
    """30-day visit total if daily log-growth r decays with the given half-life."""
    dec = 0.5 ** (1.0 / half_life)
    cum = 0.0
    d = 1.0
    total = 0.0
    for _ in range(30):
        cum += r * d
        total += lvl * math.exp(cum)
        d *= dec
    return total


def required_slope(level_recent, need_sum):
    """Constant daily log-growth whose 30-day total exactly meets need_sum."""
    if level_recent <= 0:
        return 0.6

    def total(r):
        if abs(r) < 1e-12:
            return 30.0 * level_recent
        return level_recent * math.exp(r) * (math.exp(30.0 * r) - 1.0) / (math.exp(r) - 1.0)

    lo, hi = -0.2, 0.6
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if total(mid) < need_sum:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def quad_fit(nz):
    """Fit log-visits = a + b*u + c*u^2 with u = (t - 6.5) / 6.5. None if < 3 points."""
    if len(nz) < 3:
        return None
    s = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for t, v in nz:
        u = (t - 6.5) / 6.5
        y = math.log(v)
        row = [1.0, u, u * u]
        for i in range(3):
            rhs[i] += row[i] * y
            for j in range(3):
                s[i][j] += row[i] * row[j]
    a = [s[i][:] + [rhs[i]] for i in range(3)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        for r in range(3):
            if r != c:
                f = a[r][c] / a[c][c]
                for k in range(c, 4):
                    a[r][k] -= f * a[c][k]
    return a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]


def primitives(g):
    """Per-game raw quantities the features are built from."""
    dv = []
    raw = g.get('daily_visits')
    if isinstance(raw, list):
        for v in raw:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                dv.append(float(v))
            else:
                dv.append(0.0)
    n = len(dv)
    visits = float(g['visits'])
    favs = float(g['favorites'])
    sess = float(g['avg_session_min'])
    age = float(g['days_since_release'])
    favp = favs / max(1.0, visits)
    nz = [(t, v) for t, v in enumerate(dv) if v > 0]
    ndays = len(nz)
    vals = [v for _, v in nz]
    active_days = (n - nz[0][0]) if nz else 0
    if ndays:
        level_recent = mean(vals[-3:])
        level_early = mean(vals[:3])
        level_all = mean(vals)
        med = median(vals)
        mx = max(vals)
    else:
        level_recent = level_early = level_all = med = mx = 0.0
    need_sum = max(100000.0 - visits, 1.0)
    need_day = need_sum / 30.0
    logpts = [(t, math.log(v)) for t, v in nz]
    if ndays >= 2:
        a_all, slope_all = ols([p[0] for p in logpts], [p[1] for p in logpts])
        resid_sd = math.sqrt(mean([(y - (a_all + slope_all * x)) ** 2 for x, y in logpts]))
    else:
        slope_all = 0.0
        resid_sd = 0.5
    slope_pois = slope_of(logpts, [v for _, v in nz]) if ndays >= 2 else 0.0
    slope_recent = slope_of(logpts[-min(7, ndays):]) if ndays >= 2 else 0.0
    slope_recent5 = slope_of(logpts[-min(5, ndays):]) if ndays >= 2 else 0.0
    slope_early = slope_of(logpts[:max(2, ndays // 2)]) if ndays >= 2 else 0.0
    keep = [(t, math.log(v)) for t, v in nz if v <= 3.0 * max(med, 1.0)]
    slope_rob = slope_of(keep) if len(keep) >= 2 else slope_all
    if ndays >= 2:
        xs = [p[0] for p in logpts]
        ys = [p[1] for p in logpts]
        mx_ = mean(xs)
        my_ = mean(ys)
        sxx = sum((x - mx_) ** 2 for x in xs)
        syy = sum((y - my_) ** 2 for y in ys)
        corr = (sum((x - mx_) * (y - my_) for x, y in logpts) / math.sqrt(sxx * syy)) if sxx > 0 and syy > 0 else 0.0
    else:
        corr = 0.0
    consistency = 1.0 / (1.0 + resid_sd)
    spike_ratio = mx / max(med, 1.0)
    spike_share = mx / sum(vals) if vals else 0.0
    clean_slope = slope_rob * consistency * (1.0 - spike_share)
    if ndays:
        peak_t = nz[0][0]
        peak_v = nz[0][1]
        for t, v in nz:
            if v > peak_v:
                peak_t, peak_v = t, v
        before = [v for t, v in nz if t < peak_t]
        after = [v for t, v in nz if t > peak_t]
        post_spike = (mean(after) / mean(before)) if before and after else 1.0
        slope_after_peak = slope_of([(t, math.log(v)) for t, v in nz if t >= peak_t])
    else:
        post_spike = 1.0
        slope_after_peak = 0.0
    decline_from_peak = level_recent / max(mx, 1.0)
    last_ratio = (vals[-1] / level_recent) if ndays and level_recent > 0 else 1.0
    run_up = (level_recent / level_early) if ndays and level_early > 0 else 1.0
    r_shrunk = slope_rob * (ndays / (ndays + 3.0)) * consistency
    margin5 = math.log((project(r_shrunk, 5.0, level_recent) + 1.0) / need_sum)
    margin10 = math.log((project(r_shrunk, 10.0, level_recent) + 1.0) / need_sum)
    margin20 = math.log((project(r_shrunk, 20.0, level_recent) + 1.0) / need_sum)
    req = required_slope(level_recent, need_sum)
    slope_margin = slope_rob - req
    half_life = 5.0 + 40.0 * favp
    margin_h = math.log((project(r_shrunk, half_life, level_recent) + 1.0) / need_sum)
    log_level = math.log(level_recent + 1.0)
    qf = quad_fit(nz)
    if qf is not None:
        qa, qb, qc = qf
        u_end = ((n - 1) - 6.5) / 6.5
        slope_end = (qb + 2.0 * qc * u_end) / 6.5
        log_level_quad = qa + qb * u_end + qc * u_end * u_end
        quad = qc if ndays >= 4 else 0.0
    else:
        quad = 0.0
        slope_end = slope_rob
        log_level_quad = log_level
    if len(keep) >= 3:
        ka, kb = ols([p[0] for p in keep], [p[1] for p in keep])
        log_level_fit = ka + kb * (n - 1)
        slope_fit = kb
    else:
        log_level_fit = log_level
        slope_fit = slope_rob
    lvl_fit = math.exp(min(log_level_fit, 12.0))
    r_end = slope_end * (ndays / (ndays + 3.0)) * consistency
    margin_fit = math.log((project(r_end, half_life, lvl_fit) + 1.0) / need_sum)
    margin_fit20 = math.log((project(r_end, 20.0, lvl_fit) + 1.0) / need_sum)
    slope_w = slope_of(logpts, [math.exp((t - (n - 1)) / 5.0) for t, _ in nz]) if ndays >= 2 else 0.0
    stay = favp * 10.0 + math.log(sess + 0.5)
    favp_shrunk = (favs + 2.0) / (visits + 40.0)
    stay_shrunk = favp_shrunk * 10.0 + math.log(sess + 0.5)
    flatness = math.exp(-abs(slope_rob) / 0.03)
    launch = 1.0 if active_days <= 7 else 0.0
    if ndays < 2:
        slope_launch_adj = 0.0
    elif active_days > 7:
        slope_launch_adj = slope_rob
    else:
        slope_launch_adj = slope_rob * ndays / (ndays + 5.0)
    return {
        'id': g['id'], 'dv': dv, 'visits': visits, 'favs': favs, 'sess': sess,
        'age': age, 'favp': favp, 'ndays': ndays, 'vals': vals,
        'active_days': active_days, 'level_recent': level_recent,
        'level_all': level_all, 'mx': mx, 'need_sum': need_sum,
        'need_day': need_day, 'slope_all': slope_all, 'slope_pois': slope_pois,
        'resid_sd': resid_sd, 'slope_recent': slope_recent,
        'slope_recent5': slope_recent5, 'slope_early': slope_early,
        'slope_rob': slope_rob, 'corr': corr, 'consistency': consistency,
        'spike_ratio': spike_ratio, 'spike_share': spike_share,
        'clean_slope': clean_slope, 'decline_from_peak': decline_from_peak,
        'post_spike': post_spike, 'slope_after_peak': slope_after_peak,
        'last_ratio': last_ratio, 'run_up': run_up, 'margin5': margin5,
        'margin10': margin10, 'margin20': margin20, 'req_slope': req,
        'slope_margin': slope_margin, 'margin_h': margin_h,
        'log_level': log_level, 'quad': quad, 'slope_end': slope_end,
        'log_level_quad': log_level_quad, 'log_level_fit': log_level_fit,
        'slope_fit': slope_fit, 'margin_fit': margin_fit,
        'margin_fit20': margin_fit20, 'slope_w': slope_w, 'stay': stay,
        'favp_shrunk': favp_shrunk, 'stay_shrunk': stay_shrunk,
        'flatness': flatness, 'launch': launch,
        'slope_launch_adj': slope_launch_adj,
    }


def snapshot_drift(prims):
    """Median second-half vs first-half log change among established games."""
    pool = [p for p in prims if p['visits'] >= 25000]
    if len(pool) < 5:
        pool = [p for p in prims if sum(p['dv'][:len(p['dv']) // 2]) > 50]
    vals = []
    for p in pool:
        dv = p['dv']
        h = len(dv) // 2
        if h == 0:
            continue
        vals.append(math.log((mean(dv[h:]) + 0.5) / (mean(dv[:h]) + 0.5)))
    return median(vals) if vals else 0.0


def feature_dict(p, drift, pct):
    """The 95 model features for one game (alphabetical order is input order)."""
    visits, sess, age = p['visits'], p['sess'], p['age']
    favp = p['favp']
    favp_shrunk = p['favp_shrunk']
    log_level = p['log_level']
    slope_rob = p['slope_rob']
    clean_slope = p['clean_slope']
    stay = p['stay']
    stay_shrunk = p['stay_shrunk']
    launch = p['launch']
    ndays = p['ndays']
    vals = p['vals']
    level_recent = p['level_recent']
    log_sess = math.log(sess + 0.5)
    launch_level_raw = mean(vals[:3]) if vals else 0.0
    young45 = 1.0 if age <= 45 else 0.0
    single_day = 1.0 if ndays == 1 else 0.0
    f = {}
    f['abs_drift'] = abs(drift)
    f['accel'] = p['slope_recent'] - p['slope_early']
    f['active_days'] = float(p['active_days'])
    f['clean_slope'] = clean_slope
    f['clean_x_favp'] = clean_slope * favp * 10.0
    f['consistency'] = p['consistency']
    f['corr'] = p['corr']
    f['decline_from_peak'] = p['decline_from_peak']
    f['drift'] = drift
    f['drift2'] = drift * drift * 10.0
    f['favp'] = favp
    f['favp_shrunk'] = favp_shrunk
    f['favp_shrunk_sqrt'] = math.sqrt(favp_shrunk)
    f['favp_sqrt'] = math.sqrt(favp)
    f['favp_x_level'] = favp * 10.0 * log_level
    f['favp_x_sess'] = favp * log_sess * 5.0
    f['flat_stay'] = p['flatness'] * favp * 10.0 * log_level
    f['flat_stay2'] = p['flatness'] * stay
    f['launch'] = launch
    f['launch_decline'] = math.log((vals[-1] / vals[0] if ndays >= 2 else 1.0) + 0.1)
    f['launch_flat_margin'] = launch * math.log((30.0 * level_recent + 1.0) / p['need_sum'])
    f['launch_level'] = math.log(launch_level_raw + 1.0)
    f['launch_level_x_stay'] = launch * math.log(level_recent + 1.0) * stay
    f['launch_max_level'] = launch * math.log(p['mx'] + 1.0)
    f['launch_mean_x_favp'] = launch * math.log(p['level_all'] + 1.0) * favp * 10.0
    f['launch_slope_x_level'] = launch * p['slope_launch_adj'] * math.log(level_recent + 1.0)
    f['launch_x_favp'] = launch * math.log(launch_level_raw + 1.0) * favp * 5.0
    f['last_ratio'] = math.log(p['last_ratio'] + 0.1)
    f['level_x_drift'] = log_level * drift
    f['level_x_slope'] = log_level * slope_rob
    f['log_age'] = math.log(age + 1.0)
    f['log_level'] = log_level
    f['log_level_all'] = math.log(p['level_all'] + 1.0)
    f['log_level_fit'] = p['log_level_fit']
    f['log_level_quad'] = p['log_level_quad']
    f['log_need_ratio'] = math.log((level_recent + 1.0) / p['need_day'])
    f['log_sess'] = log_sess
    f['log_visits'] = math.log(visits + 1.0)
    f['margin10'] = p['margin10']
    f['margin20'] = p['margin20']
    f['margin5'] = p['margin5']
    f['marginH'] = p['margin_h']
    f['marginH_x_stay'] = p['margin_h'] * stay
    f['marginH_x_stayshrunk'] = p['margin_h'] * stay_shrunk
    f['margin_fit'] = p['margin_fit']
    f['margin_fit20'] = p['margin_fit20']
    f['margin_x_drift'] = p['margin10'] * drift * 3.0
    f['margin_x_favp'] = p['margin10'] * favp * 5.0
    f['ndays'] = float(ndays)
    for k, v in pct.items():
        f[k] = v
    f['post_spike'] = math.log(p['post_spike'] + 0.1)
    f['quad'] = p['quad']
    f['quad_x_level'] = p['quad'] * log_level
    f['req_slope'] = p['req_slope']
    f['resid_sd'] = p['resid_sd']
    f['run_up'] = math.log(p['run_up'] + 0.1)
    f['sess'] = sess
    f['single_day'] = single_day
    f['single_day_level'] = single_day * math.log(level_recent + 1.0)
    f['single_day_stay'] = single_day * stay
    f['slope_after_peak'] = p['slope_after_peak']
    f['slope_all'] = p['slope_all']
    f['slope_early'] = p['slope_early']
    f['slope_end'] = p['slope_end']
    f['slope_end_x_favp'] = p['slope_end'] * favp_shrunk * 10.0
    f['slope_fit'] = p['slope_fit']
    f['slope_launch_adj'] = p['slope_launch_adj']
    f['slope_margin'] = p['slope_margin']
    f['slope_pois'] = p['slope_pois']
    f['slope_recent'] = p['slope_recent']
    f['slope_recent5'] = p['slope_recent5']
    f['slope_rob'] = slope_rob
    f['slope_w'] = p['slope_w']
    f['slope_w_x_favp'] = p['slope_w'] * favp * 10.0
    f['slope_x_age'] = slope_rob * math.log(age + 1.0)
    f['slope_x_drift'] = slope_rob * drift * 5.0
    f['slope_x_favp'] = slope_rob * favp * 10.0
    f['slope_x_stayshrunk'] = slope_rob * stay_shrunk
    f['slope_x_young'] = slope_rob * young45
    f['spike_ratio'] = math.log(p['spike_ratio'] + 1.0)
    f['spike_share'] = p['spike_share']
    f['stay'] = stay
    f['stay_shrunk'] = stay_shrunk
    f['stay_x_level'] = stay * log_level
    f['stay_x_slope'] = stay * slope_rob
    f['young14'] = 1.0 if age <= 14 else 0.0
    f['young30'] = 1.0 if age <= 30 else 0.0
    f['young45'] = young45
    f['zero_frac_active'] = (p['active_days'] - ndays) / max(p['active_days'], 1)
    return f


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def breakout_probability(row, p):
    """Blend the five components on the logit scale, then calibrate."""
    x = [(row[j] - FEAT_MEAN[j]) / FEAT_SD[j] for j in range(len(row))]
    d = len(x)
    p_log = sigmoid(LOG_B + sum(LOG_W[j] * x[j] for j in range(d)))
    mu = RIDGE_B + sum(RIDGE_W[j] * x[j] for j in range(d))
    gap = mu - math.log(p['need_sum'])
    if gap < GAP_T1:
        sigma = SIGMAS[0]
    elif gap < GAP_T2:
        sigma = SIGMAS[1]
    else:
        sigma = SIGMAS[2]
    p_ridge = norm_cdf(gap / sigma)
    p_proj_h = sigmoid(PROJ_H[0] * p['margin_h'] + PROJ_H[1])
    p_proj_10 = sigmoid(PROJ_10[0] * p['margin10'] + PROJ_10[1])
    p_pair = sum(sigmoid(sum(w[j] * x[j] for j in range(d))) for w in PAIR_WS) / len(PAIR_WS)
    z = (0.4 * logit(p_log) + 0.35 * logit(p_ridge) + 0.15 * logit(p_proj_h)
         + 0.0 * logit(p_proj_10) + 0.1 * logit(p_pair))
    return sigmoid(-0.2 + 1.1 * z + 0.05 * z * z)


# Week kinds: (prior, drift mean, drift sd, breakout-count range or None).
WEEK_KINDS = [
    (2.0 / 17.0, -0.156, 0.030, None),
    (6.0 / 17.0, -0.061, 0.040, (2, 4)),
    (3.0 / 17.0, 0.009, 0.030, (4, 8)),
    (6.0 / 17.0, 0.197, 0.030, (11, 18)),
]


def discount_sum(k):
    return sum(1.0 / math.log2(i + 1) for i in range(1, k + 1))


def poisson_pmf(mu, o):
    if mu <= 0:
        return 1.0 if o == 0 else 0.0
    return math.exp(-mu + o * math.log(mu) - math.lgamma(o + 1))


def choose_list(scored, drift):
    """Pick the prefix length maximising expected points under the drift posterior."""
    if len(scored) <= 2:
        if not scored:
            return []
        best_p = max(p for _, p in scored)
        if best_p < 0.5:
            return []
        return [sorted(i for i, p in scored if p == best_p)[0]]
    order = sorted(scored, key=lambda t: (-t[1], t[0]))
    posts = [prior * math.exp(-0.5 * ((drift - mu) / sd) ** 2) / sd
             for prior, mu, sd, _ in WEEK_KINDS]
    tot = sum(posts)
    posts = [p / tot for p in posts]
    sum_p = sum(p for _, p in scored)
    best_len = 0
    best_val = None
    for length in range(min(10, len(order)) + 1):
        picks = order[:length]
        val = 0.0
        for k, (_, _, _, trange) in enumerate(WEEK_KINDS):
            post = posts[k]
            if post <= 0:
                continue
            if trange is None:
                val += post * (5.0 if length == 0 else 0.0)
                continue
            lo, hi = trange
            scale = (0.5 * (lo + hi)) / max(sum_p, 1e-12)
            pp = [min(p * scale, 0.97) for _, p in picks]
            out_mu = max(sum_p - sum(p for _, p in picks), 0.0) * scale
            expected = 0.0
            for mask in range(1 << length):
                prob = 1.0
                hits = 0
                earned = 0.0
                for i in range(length):
                    if mask & (1 << i):
                        prob *= pp[i]
                        hits += 1
                        earned += 1.0 / math.log2(i + 2)
                    else:
                        prob *= (1.0 - pp[i])
                if prob <= 0:
                    continue
                num = 0.0
                den = 0.0
                for total_true in range(lo, hi + 1):
                    outside = total_true - hits
                    if outside < 0:
                        continue
                    po = poisson_pmf(out_mu, outside)
                    denom = discount_sum(max(length, min(total_true, 10)))
                    score = earned / denom if denom > 0 else 0.0
                    pts = 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))
                    num += po * pts
                    den += po
                if den > 0:
                    expected += prob * (num / den)
            val += post * expected
        if best_val is None or val > best_val:
            best_val = val
            best_len = length
    return [i for i, _ in order[:best_len]]


def clean_number(value, default):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return default


def clean_games(data):
    """Coerce a parsed snapshot into game dicts the pipeline can trust."""
    if not isinstance(data, dict):
        return []
    raw_games = data.get('games')
    if not isinstance(raw_games, list):
        return []
    games = []
    seen = set()
    for g in raw_games:
        if not isinstance(g, dict):
            continue
        gid = g.get('id')
        if not isinstance(gid, str) or gid in seen:
            continue
        visits = clean_number(g.get('visits'), None)
        if visits is None:
            continue
        seen.add(gid)
        games.append({
            'id': gid,
            'visits': visits,
            'favorites': clean_number(g.get('favorites'), 0.0),
            'avg_session_min': clean_number(g.get('avg_session_min'), 10.0),
            'days_since_release': clean_number(g.get('days_since_release'), 30.0),
            'daily_visits': g.get('daily_visits') if isinstance(g.get('daily_visits'), list) else [],
        })
    return games


def solve_snapshot(data):
    games = clean_games(data)
    if not games:
        return []
    prims = [primitives(g) for g in games]
    drift = snapshot_drift(prims)
    eligible = [p for p in prims if p['visits'] < 25000]
    if not eligible:
        return []
    pct_keys = {
        'pct_log_level': lambda p: p['log_level'],
        'pct_slope_rob': lambda p: p['slope_rob'],
        'pct_clean_slope': lambda p: p['clean_slope'],
        'pct_favp': lambda p: p['favp'],
        'pct_margin10': lambda p: p['margin10'],
        'pct_log_visits': lambda p: math.log(p['visits'] + 1.0),
        'pct_sess': lambda p: p['sess'],
    }
    m = len(eligible)
    pcts = {p['id']: {} for p in eligible}
    for name, fn in pct_keys.items():
        order = sorted(eligible, key=lambda p: (fn(p), p['id']))
        for i, p in enumerate(order):
            pcts[p['id']][name] = (i + 0.5) / m
    scored = []
    for p in eligible:
        fd = feature_dict(p, drift, pcts[p['id']])
        row = [fd[k] for k in sorted(fd)]
        scored.append((p['id'], breakout_probability(row, p)))
    return choose_list(scored, drift)


def process_file(in_path, out_path):
    try:
        with open(in_path, 'rb') as fh:
            text = fh.read().decode('utf-8-sig', errors='replace')
        try:
            data = json.loads(text)
        except Exception:
            data = None
        ranked = solve_snapshot(data) if data is not None else []
    except Exception:
        ranked = []
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps({'ranked': ranked}, separators=(',', ':')) + '\n')


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if name.endswith('.in'):
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, name[:-3] + '.out'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
