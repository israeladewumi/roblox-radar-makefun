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
ranking model. The components are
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
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            return my, 0.0
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        b = sxy / sxx
        return my - b * mx, b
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


def slope_xy(xs, ys, ws=None):
    if len(xs) < 2:
        return 0.0
    return ols(xs, ys, ws)[1]


def project(r, half_life, lvl):
    """30-day visit total if daily log-growth r decays with the given half-life."""
    dec = 0.5 ** (1.0 / half_life)
    cum = 0.0
    d = 1.0
    total = 0.0
    exp = math.exp
    for _ in range(30):
        cum += r * d
        total += lvl * exp(cum)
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
    xs_all = [p[0] for p in logpts]
    ys_all = [p[1] for p in logpts]
    if ndays >= 2:
        a_all, slope_all = ols(xs_all, ys_all)
        # Residual SD with the n-2 denominator of a two-parameter fit; this
        # reading matched the validated reference in leave-one-snapshot-out.
        resid_sd = math.sqrt(
            sum((y - (a_all + slope_all * x)) ** 2 for x, y in logpts) / max(ndays - 2, 1))
    else:
        slope_all = 0.0
        resid_sd = 0.5
    slope_pois = slope_xy(xs_all, ys_all, vals) if ndays >= 2 else 0.0
    slope_recent = slope_xy(xs_all[-min(7, ndays):], ys_all[-min(7, ndays):]) if ndays >= 2 else 0.0
    slope_recent5 = slope_xy(xs_all[-min(5, ndays):], ys_all[-min(5, ndays):]) if ndays >= 2 else 0.0
    slope_early = slope_xy(xs_all[:max(2, ndays // 2)], ys_all[:max(2, ndays // 2)]) if ndays >= 2 else 0.0
    keep = [(t, math.log(v)) for t, v in nz if v <= 3.0 * max(med, 1.0)]
    slope_rob = slope_of(keep) if len(keep) >= 2 else slope_all
    if ndays >= 2:
        mx_ = mean(xs_all)
        my_ = mean(ys_all)
        sxx = sum((x - mx_) ** 2 for x in xs_all)
        syy = sum((y - my_) ** 2 for y in ys_all)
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
    slope_w = slope_xy(xs_all, ys_all, [math.exp((t - (n - 1)) / 5.0) for t, _ in nz]) if ndays >= 2 else 0.0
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


# Fitted parameters, trained on the 12 practice snapshots (eligible games,
# breakout label; ridge target log(future visits + 10)). Feature order is
# alphabetical. The pairwise component ships the single pair-sampling seed
# (12345) that leave-one-snapshot-out preferred over the 3-seed average
# (25/30 bars, mean 0.718, vs 23/30, mean 0.674).
FEAT_MEAN = [0.109765, 0.0109083, 11.9316, 0.00207809, 0.00171215, 0.817843,
             0.0258422, 0.665732, -0.00354094, 0.175896, 0.0524672, 0.0524174,
             0.220596, 0.220088, 2.50128, 0.713518, 0.860322, 1.1312,
             0.0766807, 0.165161, 0.289639, -0.372922, 4.55833, 2.89428,
             0.994419, 0.509348, -0.0030965, 0.254843, -0.0177789, 0.0366443,
             3.65168, 4.75024, 4.72709, 4.57826, 4.70971, -3.29554, 2.51054,
             8.06029, -3.28367, -3.25643, -3.30327, -3.29345, -9.94987,
             -9.94875, -3.34291, -3.20872, 0.0936301, -0.854302, 11.9316,
             0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.251143, 0.00345506,
             0.0971707, 0.157845, 0.252802, 0.294762, 13.8987, 0.0223656,
             0.126578, 0.0677305, -0.112852, 0.0162936, 0.00468589, 0.0251178,
             0.0148136, 0.00567139, 0.00559775, -0.152173, 0.0204094,
             0.0155942, 0.0125192, 0.00567139, 0.0172622, 0.010457, 0.022499,
             0.0182272, 0.00425805, 0.0217714, 0.00461894, 1.14266, 0.205903,
             3.03521, 3.03471, 14.4451, 0.021839, 0.267957, 0.488602, 0.594839, 0]
FEAT_SD = [0.0744398, 0.168566, 4.02776, 0.0537088, 0.0320579, 0.109275,
           0.646263, 0.223249, 0.132579, 0.160818, 0.029847, 0.0289081,
           0.0612776, 0.0634687, 1.70455, 0.501656, 1.07483, 1.03342,
           0.225851, 0.371326, 0.882198, 0.939481, 1.52477, 6.94205,
           2.27489, 1.38046, 0.144525, 0.690058, 0.661521, 0.520914,
           1.48091, 1.56017, 1.51283, 1.52394, 1.60595, 1.59132, 0.58643,
           1.31499, 1.73381, 1.79375, 1.68503, 1.70804, 5.92775, 5.90536,
           1.73856, 1.99677, 1.45809, 0.721284, 4.02776, 0.288671, 0.288671,
           0.288671, 0.288671, 0.288671, 0.288671, 0.288671, 0.540533,
           1.03464, 6.0991, 0.0678941, 0.22921, 0.77794, 7.74814, 0.147869,
           0.852169, 0.466995, 0.176959, 0.101134, 0.140717, 0.209612,
           0.125559, 0.0919851, 0.0662033, 0.117567, 0.113502, 0.152121,
           0.195368, 0.0919851, 0.106919, 0.064059, 0.223304, 0.061282,
           0.0546336, 0.288767, 0.090083, 0.647006, 0.183199, 0.807861,
           0.800021, 6.28328, 0.289013, 0.442895, 0.49987, 0.490923, 1]
LOG_B = -5.95551
LOG_W = [-0.0500327, -0.00850178, 0.0216541, 0.135377, 0.111758, 0.0544365,
         0.0288233, 0.169513, 0.207696, -0.041184, 0.0171118, 0.0181253,
         0.0909087, 0.0912091, 0.0552336, -0.00455372, -0.0349502, 0.100384,
         0.0485374, -0.0101149, 0.0493377, -0.018357, 0.0355962, 0.00518489,
         -0.0180554, 0.00641148, -0.0802647, 0.00544812, 0.250146, 0.144119,
         -0.0319059, 0.0913772, 0.0586723, 0.156439, 0.111386, 0.0893036,
         0.0853219, 0.0697007, 0.1203, 0.129194, 0.110471, 0.117742,
         0.0864558, 0.0870159, 0.146723, 0.132925, -0.106288, 0.0595112,
         0.0216541, -0.0361413, 0.159361, 0.121969, 0.0418549, 0.0428826,
         0.111777, -0.0505753, -0.0478677, -0.0312065, -0.0547724, -0.0801235,
         -0.130376, 0.10056, 0.00343619, 0.0916331, 0.120261, 0.152281,
         0.0636365, -0.02495, -0.012282, -0.0648399, -0.15073, 0.0244172,
         0.177028, 0.0653746, 0.000742604, -0.0207822, -0.0310343, 0.0244172,
         -0.0342195, -0.0891059, 0.158134, 0.15659, -0.0268521, 0.036406,
         0.0433831, -0.107933, -0.0881575, 0.0682576, 0.0690919, 0.121127,
         0.0347609, -0.123983, -0.00448427, 0.0399985, 0]
RIDGE_B = 8.02054
RIDGE_W = [-0.00325486, -0.0386772, 0.0229234, 0.154157, 0.187159, -0.0362082,
           0.04679, 0.0339912, 0.046918, -0.0340284, 0.011556, -0.0246475,
           -0.0147799, 0.0276465, -0.0070222, 0.00609866, 0.0225505, 0.0139931,
           0.0273183, -0.0409124, 0.0465722, -0.0925705, 0.0627985, 0.00361418,
           -0.0908573, 0.0150391, -0.0103505, 0.0105286, 0.0799326, 0.0444094,
           -0.0946354, 0.0939809, 0.0884485, 0.183296, 0.116491, 0.0816578,
           0.0327828, 0.0229831, 0.120793, 0.128514, 0.112321, 0.12109,
           0.0733568, 0.0803214, 0.152258, 0.138192, 0.0194704, -0.00307847,
           0.0229234, -0.0220294, 0.0266079, 0.0459302, -0.0787666, 0.0239507,
           0.0505247, -0.0273107, -0.0810478, -0.00631664, 0.0154889,
           -0.0393417, -0.0870504, 0.0477833, -0.0218485, -0.00843875,
           -0.0110832, 0.12278, 0.0121315, -0.0641508, -0.0108956, -0.0717556,
           -0.0399786, -0.0559362, 0.120639, -0.0210451, 0.000630388,
           -0.0529373, -0.0296022, -0.0559362, -0.0865882, -0.0500875,
           -0.0760247, 0.0944503, -0.0584989, 0.0373599, 0.108524, -0.0879086,
           -0.0530081, 0.0280666, 0.0151242, 0.054425, 0.03836, -0.0565689,
           -0.0518538, 0.0173546, 0]
GAP_T1 = -4.06468
GAP_T2 = -2.67556
SIGMAS = [0.376554, 0.592857, 0.63694]
PROJ_H = [1.15046, -0.997318]
PROJ_10 = [1.14481, -1.07733]
PAIR_WS = [[0, -0.377812, -0.00398447, 0.62666, 0.352982, 0.734242, 0.0792418,
            0.769217, 0, 0, -0.0184301, -0.00776944, 0.159508, 0.151378,
            0.206183, 0.0580944, 0.594316, 1.05188, 0.371818, -0.102187,
            0.0725936, 0.341327, 0.461251, 0.159434, 0.0074244, 0.170692,
            0.254916, 0.164159, 0.194458, 0.880081, -0.402448, 0.487338,
            0.450568, 0.798416, 0.537486, 0.467233, 0.565111, 0.0685394,
            0.630863, 0.679173, 0.579046, 0.599911, 0.375388, 0.374747,
            0.607221, 0.50872, 0.405003, 0.357752, -0.00398447, 0.198516,
            0.282261, 0.624642, -0.0775336, 0.444842, 0.581269, 0.118705,
            -0.572782, -0.106735, -0.226332, -0.425305, -0.825079, 0.0363409,
            0.362946, 0.319844, 0.340337, 0.421072, 0.526643, 0.137114,
            0.435337, -0.299334, -0.690004, 0.442798, 0.626468, 0.592055,
            0.138006, -0.0159547, -0.00853752, 0.442798, 0.0478967, -0.314442,
            0.473503, 1.12318, 0.149866, 0.474196, 0.593078, -0.690729,
            -0.265198, 0.403408, 0.411429, 0.640242, 0.469516, -0.0897473,
            -0.205055, 0.233844, 0]]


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


# Precomputed scoring tables (identical values to computing them inline):
# DISCOUNT[k] = sum_{i=1..k} 1/log2(i+1); HIT_W[i] = 1/log2(i+2) for rank i+1;
# LOG_FACT[o] = log(o!) for the Poisson outside-breakout term.
DISCOUNT = [sum(1.0 / math.log2(i + 1) for i in range(1, k + 1)) for k in range(11)]
HIT_W = [1.0 / math.log2(i + 2) for i in range(10)]
LOG_FACT = [math.lgamma(o + 1) for o in range(19)]


def poisson_pmf(mu, o):
    if mu <= 0:
        return 1.0 if o == 0 else 0.0
    return math.exp(-mu + o * math.log(mu) - LOG_FACT[o])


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
    # Hit-subset statistics per prefix length, shared across week kinds:
    # for each mask, its hit count and discounted earned score.
    mask_stats = {}
    for length in range(min(10, len(order)) + 1):
        stats = []
        for mask in range(1 << length):
            hits = 0
            earned = 0.0
            for i in range(length):
                if mask & (1 << i):
                    hits += 1
                    earned += HIT_W[i]
            stats.append((hits, earned))
        mask_stats[length] = stats
    best_len = 0
    best_val = None
    for length in range(min(10, len(order)) + 1):
        picks = order[:length]
        picks_p = sum(p for _, p in picks)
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
            out_mu = max(sum_p - picks_p, 0.0) * scale
            expected = 0.0
            for mask, (hits, earned) in enumerate(mask_stats[length]):
                prob = 1.0
                for i in range(length):
                    prob *= pp[i] if mask & (1 << i) else (1.0 - pp[i])
                if prob <= 0:
                    continue
                num = 0.0
                den = 0.0
                for total_true in range(lo, hi + 1):
                    outside = total_true - hits
                    if outside < 0:
                        continue
                    po = poisson_pmf(out_mu, outside)
                    denom = DISCOUNT[max(length, min(total_true, 10))]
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
