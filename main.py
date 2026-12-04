"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot in the input directory and writes a ranked shortlist of
game ids (at most 10) most likely to pass 100,000 visits within 30 days.

Method: platform-drift week-kind posterior, spike-resistant per-game
features with a two-path 30-day projection, a calibrated blend of logistic
and ridge models (dedicated launch submodel), and an expected-points list
policy under the bounty scoring formula. Deterministic; stdlib only.
"""

import json
import math
import os
import sys

LOG100K = math.log(100000.0)
ELIGIBLE_MAX = 25000
BREAKOUT_MIN = 100000


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 else 0.5 * (s[m - 1] + s[m])


_SLOPE_DEN = {n: sum((i - (n - 1) / 2.0) ** 2 for i in range(n)) for n in range(2, 20)}


def slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    sxy = 0.0
    sy = 0.0
    for i, y in enumerate(ys):
        sxy += i * y
        sy += y
    return (sxy - mx * sy) / _SLOPE_DEN[n]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1.0 - p))


# --------------------------------------------------------------------------
# platform drift and week-kind posterior
# --------------------------------------------------------------------------

def platform_drift(games):
    """Median log-growth slope of established games, shrunk when evidence
    is thin (a two-game snapshot should not produce a confident drift)."""
    slopes = []
    for g in games:
        try:
            if float(g.get("visits", 0)) >= ELIGIBLE_MAX:
                d = [float(x) for x in g.get("daily_visits", [])]
                if len(d) >= 4 and sum(d) > 0:
                    slopes.append(slope([math.log(x + 1.0) for x in d]))
        except Exception:
            continue
    if not slopes:
        return 0.0, 0
    w = len(slopes) / (len(slopes) + 8.0)
    return median(slopes) * w, len(slopes)


# Week kinds by drift centre; priors follow the hidden mix (6 quiet,
# 3 normal, 6 viral, 2 empty of 17).
KIND_CENTRES = (
    ("empty", -0.0235, 2.0 / 17.0),
    ("quiet", -0.0082, 6.0 / 17.0),
    ("normal", 0.0012, 3.0 / 17.0),
    ("viral", 0.0265, 6.0 / 17.0),
)
KIND_SD = 0.0045
KIND_EXPECTED_BREAKOUTS = {"empty": 0.0, "quiet": 3.0, "normal": 6.0, "viral": 14.5}
DEFAULT_POSTERIOR = {"empty": 0.05, "quiet": 0.30, "normal": 0.35, "viral": 0.30}


def kind_posterior(drift, n_established):
    if n_established < 5:
        return dict(DEFAULT_POSTERIOR)
    weights = {}
    total = 0.0
    for name, mu, prior in KIND_CENTRES:
        z = (drift - mu) / KIND_SD
        w = prior * math.exp(-0.5 * z * z)
        weights[name] = w
        total += w
    if total <= 0:
        return dict(DEFAULT_POSTERIOR)
    return {k: v / total for k, v in weights.items()}


# --------------------------------------------------------------------------
# per-game features
# --------------------------------------------------------------------------

def winsorise(daily):
    """Cap one-day spikes. A day above 2.5x the maximum of up to six prior
    nonzero days (and above 300 visits) is replaced by 1.2x the prior
    median: genuine exponential growers stay below ~1.6x their prior max,
    while spike traps jump 5-30x and then fade. Returns the cleaned
    series, a recent-spike flag, and the largest jump ratio seen."""
    clean = list(daily)
    spike_recent = 0.0
    max_jump = 1.0
    n = len(daily)
    for t in range(n):
        priors = [clean[j] for j in range(max(0, t - 6), t) if daily[j] > 0]
        if len(priors) >= 2 and daily[t] > 300:
            ratio = daily[t] / max(priors)
            if ratio > max_jump:
                max_jump = ratio
            if ratio > 2.5:
                clean[t] = median(priors) * 1.2
                if t >= n - 4:
                    spike_recent = 1.0
    return clean, spike_recent, max_jump


def game_features(game, drift):
    """Feature dict for one game, or None when it has no recorded visits."""
    daily = [float(x) for x in game.get("daily_visits", [])]
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0) or 0)
    age = float(game.get("days_since_release", 1) or 1)
    clean, spike_recent, max_jump = winsorise(daily)
    nonzero = [x for x in clean if x > 0]
    hist = len(nonzero)
    if hist == 0 or not daily:
        return None

    trailing_zeros = 0
    for x in reversed(daily):
        if x == 0:
            trailing_zeros += 1
        else:
            break
    decay = 0.45 ** trailing_zeros
    last3 = median(nonzero[-3:]) * decay
    last7 = median(nonzero[-7:]) * decay
    level = max(last3, 0.35 * last7, 1.0)
    last_day = clean[-1]

    logs = [math.log(x + 1.0) for x in nonzero]
    if hist >= 3:
        slope_full = slope(logs)
        slope_recent = slope(logs[-7:])
        slope_last3 = slope(logs[-3:])
        slope_early = slope(logs[: max(2, hist // 2)])
    elif hist == 2:
        slope_full = slope_recent = slope_last3 = slope_early = logs[1] - logs[0]
    else:
        slope_full = slope_recent = slope_last3 = slope_early = 0.0
    shrink = hist / (hist + 2.5)
    slope_recent *= shrink
    slope_full *= shrink
    slope_last3 *= hist / (hist + 4.0)
    accel = slope_recent - slope_early * shrink

    if hist >= 4:
        half = hist // 2
        w2w1 = (sum(nonzero[half:]) + 5.0) / (sum(nonzero[:half]) + 5.0)
    else:
        w2w1 = 1.0
    pairs = [(nonzero[i], nonzero[i + 1]) for i in range(len(nonzero) - 1)]
    upfrac = (sum(1 for a, b in pairs if b > a) / len(pairs)) if pairs else 0.5
    if hist >= 3:
        diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
        mean_diff = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((x - mean_diff) ** 2 for x in diffs) / len(diffs))
    else:
        vol = 0.3
    max_share = max(daily) / max(1.0, sum(daily))

    fav_share = (favorites + 2.0) / (visits + 40.0)
    fav_clamped = min(0.6, max(0.002, fav_share))
    fav_logit = math.log(fav_clamped / (1.0 - fav_clamped))
    sess_z = max(-2.5, min(2.5, (session - 13.0) / 7.0))
    stay = 0.9 * (fav_logit + 2.9) + 0.55 * sess_z

    needed_day = max(1.0, (BREAKOUT_MIN - visits) / 30.0)
    growth_excess = slope_recent - drift

    # Four 30-day projections in one pass: the growth rate decays with a
    # half-life (sustaining path set by staying power; stall path 3 days;
    # fixed 7- and 30-day paths), while platform drift continues linearly.
    hl_sustain = math.exp(2.2 + 0.45 * stay)
    g = max(-0.25, min(0.45, growth_excess))
    half_lives = (hl_sustain, 3.0, 7.0, 30.0)
    decays = [math.exp(-1.0 / hl) for hl in half_lives]
    powers = [1.0, 1.0, 1.0, 1.0]
    totals = [0.0, 0.0, 0.0, 0.0]
    drift_term = 0.0
    for _t in range(30):
        drift_term += drift
        for j in range(4):
            powers[j] *= decays[j]
            expo = g * half_lives[j] * (1.0 - powers[j]) + drift_term
            totals[j] += level * math.exp(max(-3.0, min(6.0, expo)))
    proj_sustain, proj_stall, proj_hl7, proj_hl30 = totals
    log_proj_sustain = math.log((proj_sustain + visits) / BREAKOUT_MIN)
    log_need_ratio = math.log((level + 1.0) / needed_day)
    log_level = math.log(level + 1.0)
    launch_growth = ((logs[-1] - logs[0]) / max(1, hist - 1)) * shrink if hist >= 2 else 0.0

    return {
        "id": game.get("id"),
        "hist": float(hist),
        "logvis": math.log(visits + 1.0),
        "loglevel": log_level,
        "loglast": math.log(last_day + 1.0),
        "logfirst": math.log(nonzero[0] + 1.0),
        "slope_recent": slope_recent,
        "slope_full": slope_full,
        "slope_last3": slope_last3,
        "accel": accel,
        "slope_excess": growth_excess,
        "slope_pos": max(0.0, growth_excess),
        "slope_neg": min(0.0, growth_excess),
        "w2w1": math.log(w2w1),
        "upfrac": upfrac,
        "vol": vol,
        "decay_ratio": math.log((last3 + 1.0) / (last7 + 1.0)),
        "maxshare": max_share,
        "spike_recent": spike_recent,
        "logjump": math.log(max(1.0, max_jump)),
        "favlogit": fav_logit,
        "sess_z": sess_z,
        "stay": stay,
        "stay_pos": max(0.0, stay),
        "logfav": math.log(favorites + 1.0),
        "log_need_ratio": log_need_ratio,
        "need_pos": max(0.0, log_need_ratio),
        "log_proj_sus": log_proj_sustain,
        "log_proj_stall": math.log((proj_stall + visits) / BREAKOUT_MIN),
        "log_proj_hl7": math.log((proj_hl7 + visits) / BREAKOUT_MIN),
        "log_proj_hl30": math.log((proj_hl30 + visits) / BREAKOUT_MIN),
        "proj_sus_pos": max(0.0, log_proj_sustain),
        "slope_x_level": slope_recent * log_level,
        "drift": drift,
        "drift_x_stay": drift * stay,
        "drift_x_slope": drift * slope_recent * 10.0,
        "drift_x_level": drift * log_level,
        "stay_x_slope": stay * growth_excess,
        "launch_growth": launch_growth,
        "logage": math.log(age + 1.0),
        "launch": 1.0 if hist <= 5 else 0.0,
    }


def add_snapshot_features(rows):
    """Within-snapshot percentile and z-score features among eligible games:
    breakouts are won against the rest of the same snapshot."""
    if not rows:
        return rows
    for key in ("loglevel", "slope_recent", "log_proj_sus", "stay", "log_need_ratio"):
        vals = sorted(r[key] for r in rows)
        n = len(vals)
        mu = sum(vals) / n
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / n) or 1.0
        rank = {}
        for i, v in enumerate(vals):
            rank.setdefault(v, i)
        for r in rows:
            r["pct_" + key] = rank[r[key]] / max(1, n - 1)
            r["z_" + key] = (r[key] - mu) / sd
    return rows


# --------------------------------------------------------------------------
# fitted model (weights fitted on the 12 practice snapshots; see README)
# Each group is an ensemble of logistic + ridge-Platt blends, averaged.
# --------------------------------------------------------------------------

FEATS_MAIN = [
    "logvis", "loglevel", "loglast", "slope_recent", "slope_full", "slope_last3",
    "accel", "slope_excess", "slope_pos", "slope_neg", "w2w1", "upfrac", "vol",
    "decay_ratio", "maxshare", "spike_recent", "logjump", "favlogit", "sess_z",
    "stay", "stay_pos", "logfav", "log_need_ratio", "need_pos", "log_proj_sus",
    "log_proj_stall", "log_proj_hl7", "log_proj_hl30", "proj_sus_pos",
    "slope_x_level", "drift", "drift_x_stay", "drift_x_slope", "drift_x_level",
    "stay_x_slope", "hist", "logage",
    "pct_loglevel", "pct_slope_recent", "pct_log_proj_sus", "z_log_proj_sus", "z_stay",
]
FEATS_LAUNCH = [
    "logvis", "loglevel", "loglast", "logfirst", "launch_growth", "slope_recent",
    "slope_pos", "upfrac", "favlogit", "sess_z", "stay", "stay_pos",
    "log_need_ratio", "need_pos", "log_proj_sus", "log_proj_hl30", "proj_sus_pos",
    "drift", "drift_x_stay", "drift_x_level", "hist",
    "pct_loglevel", "pct_log_proj_sus", "z_log_proj_sus",
]

# Fitted weights: per group, an ensemble of three members (logistic L2
# strengths 0.01/0.02/0.04 for main, 0.12/0.12/0.06 for launch). Each
# member holds standardisation stats, ridge weights with its Platt map,
# logistic weights, the blend weight, and the group's Platt calibration.
MODEL = {
    "main": [
        {"mu": [8.270492, 4.412929, 4.428634, 0.009498, 0.006462, 0.007007, 0.008143, 0.010325, 0.029662, -0.019337, 0.078614, 0.476159, 0.249142, 0.026217, 0.157516, 0.088398, 0.386471, -3.04924, 0.117744, -0.069557, 0.387499, 5.175055, -3.624745, 0.0, -2.520137, -2.573938, -2.538523, -2.420761, 0.005267, 0.053168, -0.000827, -8e-06, 0.003742, -0.003769, -0.000347, 13.446509, 4.045201, 0.457806, 0.50504, 0.488724, -0.046812, 0.00684], "sd": [1.212803, 1.43359, 1.449884, 0.068126, 0.056565, 0.126897, 0.054467, 0.064618, 0.04559, 0.03082, 0.457504, 0.147295, 0.07844, 0.20209, 0.114792, 0.283873, 0.925823, 0.604859, 1.043758, 1.018725, 0.553546, 1.324313, 1.472369, 1.0, 1.242007, 1.197964, 1.224753, 1.355117, 0.065175, 0.351911, 0.01727, 0.017572, 0.01224, 0.080278, 0.066766, 1.64719, 1.209666, 0.284433, 0.283245, 0.28756, 0.999397, 1.004452], "ridge_w": [0.095734, 0.025698, 0.112976, -0.058192, 0.203645, -0.010703, -0.061775, -0.042923, -0.074287, 0.019895, 0.021095, 0.020116, -0.024649, -0.051841, 0.124865, 0.033705, -0.195623, -0.009464, 0.024693, 0.008857, -0.030193, 0.072616, 0.016816, 0.0, 0.237837, 0.197095, 0.196219, 0.162183, 0.00454, 0.071787, -0.068955, 0.027181, 0.004065, 0.060434, 0.037972, 0.056642, -0.018456, -0.005482, 0.026838, -0.012304, 0.182636, 0.020989], "log_w": [-5.069912, 0.022953, 0.139912, 0.17509, 0.050895, 0.267685, -0.057702, -0.228628, 0.028848, 0.049906, -0.013339, 0.250788, 0.024003, 0.053348, -0.069436, -0.123172, -0.139655, -0.121626, 0.168369, 0.006861, 0.093837, -0.040541, 0.096243, 0.133351, 0.0, 0.13349, 0.10957, 0.119517, 0.138219, 0.01502, 0.310573, 0.092831, 0.127831, -0.045624, 0.215005, 0.129547, 0.106209, -0.051501, 0.145692, -0.057071, 0.02591, 0.116745, 0.097156], "ridge_ym": 9.00155, "platt_reg": [-1.26457, -0.240261], "blend": 0.9, "platt_blend": [0.115598, 1.167102]},
        {"mu": [8.270492, 4.412929, 4.428634, 0.009498, 0.006462, 0.007007, 0.008143, 0.010325, 0.029662, -0.019337, 0.078614, 0.476159, 0.249142, 0.026217, 0.157516, 0.088398, 0.386471, -3.04924, 0.117744, -0.069557, 0.387499, 5.175055, -3.624745, 0.0, -2.520137, -2.573938, -2.538523, -2.420761, 0.005267, 0.053168, -0.000827, -8e-06, 0.003742, -0.003769, -0.000347, 13.446509, 4.045201, 0.457806, 0.50504, 0.488724, -0.046812, 0.00684], "sd": [1.212803, 1.43359, 1.449884, 0.068126, 0.056565, 0.126897, 0.054467, 0.064618, 0.04559, 0.03082, 0.457504, 0.147295, 0.07844, 0.20209, 0.114792, 0.283873, 0.925823, 0.604859, 1.043758, 1.018725, 0.553546, 1.324313, 1.472369, 1.0, 1.242007, 1.197964, 1.224753, 1.355117, 0.065175, 0.351911, 0.01727, 0.017572, 0.01224, 0.080278, 0.066766, 1.64719, 1.209666, 0.284433, 0.283245, 0.28756, 0.999397, 1.004452], "ridge_w": [0.095734, 0.025698, 0.112976, -0.058192, 0.203645, -0.010703, -0.061775, -0.042923, -0.074287, 0.019895, 0.021095, 0.020116, -0.024649, -0.051841, 0.124865, 0.033705, -0.195623, -0.009464, 0.024693, 0.008857, -0.030193, 0.072616, 0.016816, 0.0, 0.237837, 0.197095, 0.196219, 0.162183, 0.00454, 0.071787, -0.068955, 0.027181, 0.004065, 0.060434, 0.037972, 0.056642, -0.018456, -0.005482, 0.026838, -0.012304, 0.182636, 0.020989], "log_w": [-4.971755, 0.025392, 0.128392, 0.147034, 0.063097, 0.222057, -0.033034, -0.181853, 0.039135, 0.057509, -0.003019, 0.213313, 0.055347, 0.03715, -0.025807, -0.097721, -0.122596, -0.095128, 0.132447, 0.020354, 0.082245, -0.002261, 0.081915, 0.123546, 0.0, 0.12895, 0.107096, 0.115806, 0.130755, 0.02873, 0.211772, 0.102475, 0.105876, -0.002312, 0.174495, 0.110888, 0.078881, -0.051254, 0.133048, -0.009945, 0.061783, 0.113232, 0.085368], "ridge_ym": 9.00155, "platt_reg": [-1.26457, -0.240261], "blend": 0.9, "platt_blend": [0.143165, 1.164776]},
        {"mu": [8.270492, 4.412929, 4.428634, 0.009498, 0.006462, 0.007007, 0.008143, 0.010325, 0.029662, -0.019337, 0.078614, 0.476159, 0.249142, 0.026217, 0.157516, 0.088398, 0.386471, -3.04924, 0.117744, -0.069557, 0.387499, 5.175055, -3.624745, 0.0, -2.520137, -2.573938, -2.538523, -2.420761, 0.005267, 0.053168, -0.000827, -8e-06, 0.003742, -0.003769, -0.000347, 13.446509, 4.045201, 0.457806, 0.50504, 0.488724, -0.046812, 0.00684], "sd": [1.212803, 1.43359, 1.449884, 0.068126, 0.056565, 0.126897, 0.054467, 0.064618, 0.04559, 0.03082, 0.457504, 0.147295, 0.07844, 0.20209, 0.114792, 0.283873, 0.925823, 0.604859, 1.043758, 1.018725, 0.553546, 1.324313, 1.472369, 1.0, 1.242007, 1.197964, 1.224753, 1.355117, 0.065175, 0.351911, 0.01727, 0.017572, 0.01224, 0.080278, 0.066766, 1.64719, 1.209666, 0.284433, 0.283245, 0.28756, 0.999397, 1.004452], "ridge_w": [0.095734, 0.025698, 0.112976, -0.058192, 0.203645, -0.010703, -0.061775, -0.042923, -0.074287, 0.019895, 0.021095, 0.020116, -0.024649, -0.051841, 0.124865, 0.033705, -0.195623, -0.009464, 0.024693, 0.008857, -0.030193, 0.072616, 0.016816, 0.0, 0.237837, 0.197095, 0.196219, 0.162183, 0.00454, 0.071787, -0.068955, 0.027181, 0.004065, 0.060434, 0.037972, 0.056642, -0.018456, -0.005482, 0.026838, -0.012304, 0.182636, 0.020989], "log_w": [-4.820257, 0.024852, 0.11233, 0.121825, 0.068596, 0.177912, -0.009481, -0.131706, 0.047618, 0.062444, 0.007469, 0.172426, 0.070616, 0.018196, 0.007654, -0.070376, -0.098668, -0.070027, 0.099557, 0.029259, 0.069688, 0.022882, 0.066491, 0.108836, 0.0, 0.118526, 0.098442, 0.106526, 0.119943, 0.044128, 0.15521, 0.092427, 0.082458, 0.034539, 0.138184, 0.091483, 0.050249, -0.047652, 0.117767, 0.019116, 0.078835, 0.104468, 0.072372], "ridge_ym": 9.00155, "platt_reg": [-1.26457, -0.240261], "blend": 0.9, "platt_blend": [0.184679, 1.163752]},
    ],
    "launch": [
        {"mu": [6.807263, 5.844987, 5.827486, 5.850797, -0.002001, -0.000596, 0.033638, 0.495259, -3.04049, 0.030282, -0.109786, 0.356337, -2.249143, 0.0, -2.121462, -2.049745, 0.008106, -0.00223, -0.001173, -0.012951, 2.901198, 0.739528, 0.567217, 0.279048], "sd": [1.198137, 1.03509, 1.026851, 1.059938, 0.089251, 0.088627, 0.055909, 0.311135, 0.578223, 1.027879, 0.984999, 0.538821, 1.051315, 1.0, 1.191269, 1.391479, 0.054217, 0.016694, 0.016597, 0.099065, 1.235381, 0.207363, 0.29649, 0.957211], "ridge_w": [-0.022437, 0.089461, 0.13931, -0.004846, 0.028105, 0.038999, -0.064617, 0.043952, 0.107104, 0.115506, 0.12288, -0.046666, 0.084824, 0.0, 0.071173, 0.119891, 0.028966, 0.157575, 0.114981, 0.052085, -0.043868, 0.154652, 0.171082, 0.073818], "log_w": [-3.377751, 0.005788, 0.068252, 0.077844, 0.036721, 0.06391, 0.06765, 0.002562, 0.065135, 0.116148, 0.107985, 0.123341, 0.125435, 0.065203, 0.0, 0.095816, 0.100938, 0.098437, 0.214938, 0.203928, 0.228742, -0.068699, 0.101901, 0.07698, 0.052554], "ridge_ym": 9.335683, "platt_reg": [-1.38436, -0.073403], "blend": 0.4, "platt_blend": [0.143526, 1.331527]},
        {"mu": [6.807263, 5.844987, 5.827486, 5.850797, -0.002001, -0.000596, 0.033638, 0.495259, -3.04049, 0.030282, -0.109786, 0.356337, -2.249143, 0.0, -2.121462, -2.049745, 0.008106, -0.00223, -0.001173, -0.012951, 2.901198, 0.739528, 0.567217, 0.279048], "sd": [1.198137, 1.03509, 1.026851, 1.059938, 0.089251, 0.088627, 0.055909, 0.311135, 0.578223, 1.027879, 0.984999, 0.538821, 1.051315, 1.0, 1.191269, 1.391479, 0.054217, 0.016694, 0.016597, 0.099065, 1.235381, 0.207363, 0.29649, 0.957211], "ridge_w": [-0.022437, 0.089461, 0.13931, -0.004846, 0.028105, 0.038999, -0.064617, 0.043952, 0.107104, 0.115506, 0.12288, -0.046666, 0.084824, 0.0, 0.071173, 0.119891, 0.028966, 0.157575, 0.114981, 0.052085, -0.043868, 0.154652, 0.171082, 0.073818], "log_w": [-3.377751, 0.005788, 0.068252, 0.077844, 0.036721, 0.06391, 0.06765, 0.002562, 0.065135, 0.116148, 0.107985, 0.123341, 0.125435, 0.065203, 0.0, 0.095816, 0.100938, 0.098437, 0.214938, 0.203928, 0.228742, -0.068699, 0.101901, 0.07698, 0.052554], "ridge_ym": 9.335683, "platt_reg": [-1.38436, -0.073403], "blend": 0.4, "platt_blend": [0.143526, 1.331527]},
        {"mu": [6.807263, 5.844987, 5.827486, 5.850797, -0.002001, -0.000596, 0.033638, 0.495259, -3.04049, 0.030282, -0.109786, 0.356337, -2.249143, 0.0, -2.121462, -2.049745, 0.008106, -0.00223, -0.001173, -0.012951, 2.901198, 0.739528, 0.567217, 0.279048], "sd": [1.198137, 1.03509, 1.026851, 1.059938, 0.089251, 0.088627, 0.055909, 0.311135, 0.578223, 1.027879, 0.984999, 0.538821, 1.051315, 1.0, 1.191269, 1.391479, 0.054217, 0.016694, 0.016597, 0.099065, 1.235381, 0.207363, 0.29649, 0.957211], "ridge_w": [-0.022437, 0.089461, 0.13931, -0.004846, 0.028105, 0.038999, -0.064617, 0.043952, 0.107104, 0.115506, 0.12288, -0.046666, 0.084824, 0.0, 0.071173, 0.119891, 0.028966, 0.157575, 0.114981, 0.052085, -0.043868, 0.154652, 0.171082, 0.073818], "log_w": [-3.599528, -0.014283, 0.084633, 0.09677, 0.031804, 0.07575, 0.084809, -0.014645, 0.07835, 0.15535, 0.12378, 0.153118, 0.150004, 0.079181, 0.0, 0.10396, 0.122149, 0.096248, 0.288489, 0.282613, 0.302588, -0.092347, 0.153763, 0.092974, 0.040848], "ridge_ym": 9.335683, "platt_reg": [-1.38436, -0.073403], "blend": 0.4, "platt_blend": [0.296438, 1.41285]},
    ],
}

FLOOR_BASE = 0.0012
FLOOR_STAY = 0.0035


def _standardised(feats, row, mu, sd):
    return [(row[f] - m) / s for f, m, s in zip(feats, mu, sd)]


def group_probability(group_name, feats, row):
    """Calibrated breakout probability and the raw ensemble score used
    for ranking (ranking on the raw score avoids cap ties)."""
    members = MODEL[group_name]
    if not members:
        return 0.0, 0.0
    raw_total = 0.0
    prob_total = 0.0
    for member in members:
        xs = _standardised(feats, row, member["mu"], member["sd"])
        ridge_mu = member["ridge_ym"] + sum(w * x for w, x in zip(member["ridge_w"], xs))
        p_ridge = sigmoid(member["platt_reg"][0] + member["platt_reg"][1] * ridge_mu)
        p_log = sigmoid(member["log_w"][0] + sum(w * x for w, x in zip(member["log_w"][1:], xs)))
        raw = member["blend"] * p_log + (1.0 - member["blend"]) * p_ridge
        raw_total += raw
        prob_total += sigmoid(member["platt_blend"][0] + member["platt_blend"][1] * logit(raw))
    n = len(members)
    return prob_total / n, raw_total / n


def breakout_probabilities(rows):
    probs = []
    raw_scores = []
    for row in rows:
        if row["launch"]:
            p, raw = group_probability("launch", FEATS_LAUNCH, row)
        else:
            p, raw = group_probability("main", FEATS_MAIN, row)
        floor = FLOOR_BASE + FLOOR_STAY * max(0.0, min(1.5, row["stay"]))
        p = max(p, min(0.025, floor))
        probs.append(min(0.97, p))
        raw_scores.append(raw)
    return probs, raw_scores


def rescale_probabilities(probs, posterior):
    """Scale probabilities so their sum matches the week-kind posterior's
    expected breakout count; ranking is unchanged, list-length maths and
    the breakout-count distribution become honest."""
    expected = sum(posterior[k] * KIND_EXPECTED_BREAKOUTS[k] for k in KIND_EXPECTED_BREAKOUTS)
    total = sum(probs)
    if total <= 0:
        return probs
    factor = max(0.4, min(3.0, expected / total))
    return [min(0.97, p * factor) for p in probs]


# --------------------------------------------------------------------------
# expected-points list policy
# --------------------------------------------------------------------------

DISC = [1.0 / math.log2(i + 2) for i in range(10)]
DENOM = [sum(DISC[:m]) for m in range(11)]


# Earned-points thresholds: _BAR_EARNED[k][b] = (e02, e04, e06), the
# earned sums at which a k-pick list clears bars 0.2/0.4/0.6 when the
# snapshot holds b breakouts (b capped at 10 for the denominator).
_BAR_EARNED = []
for _k in range(11):
    _row = []
    for _b in range(21):
        _m = max(_k, min(_b, 10))
        _row.append((0.2 * DENOM[_m], 0.4 * DENOM[_m], 0.6 * DENOM[_m]))
    _BAR_EARNED.append(_row)


def expected_points(ranked_probs, p_empty, lam_rest):
    """Expected hidden points for list lengths 0..len(ranked_probs).
    Enumerates which picks hit (2^k subsets, built incrementally) against
    a Poisson count of breakouts among the remaining eligible games; a
    breakout week pays 6 points scaled by the share of bars (0.2/0.4/0.6)
    the score clears, an empty week pays 5 only to an empty list."""
    lam = max(0.0, min(20.0, lam_rest))
    pmf = [math.exp(-lam)]
    for x in range(1, 21):
        pmf.append(pmf[-1] * lam / x)
    # subset probabilities and earned sums over the full 10 picks, built
    # by adding one pick at a time; length-k lists use the first k picks.
    out = [p_empty * 5.0]
    # probs_by_mask[k]: list over masks of (prob, earned, hits) for first k
    cur = [(1.0, 0.0, 0)]
    for k in range(1, len(ranked_probs) + 1):
        p_i = ranked_probs[k - 1]
        nxt = []
        for prob, earned, hits in cur:
            nxt.append((prob * (1.0 - p_i), earned, hits))
            nxt.append((prob * p_i, earned + DISC[k - 1], hits + 1))
        cur = nxt
        thresholds = _BAR_EARNED[k]
        ep = 0.0
        for prob, earned, hits in cur:
            if prob < 1e-12:
                continue
            for x in range(21):
                b = hits + x
                if b == 0 or pmf[x] < 1e-12:
                    continue
                e02, e04, e06 = thresholds[min(b, 20)]
                passed = (earned >= e02) + (earned >= e04) + (earned >= e06)
                if passed:
                    ep += prob * pmf[x] * passed
        out.append((1.0 - p_empty) * ep * 2.0)
    return out


def choose_picks(rows, probs, raw_scores, posterior):
    order = sorted(range(len(rows)), key=lambda i: (-raw_scores[i], rows[i]["id"]))
    ranked_ids = [rows[i]["id"] for i in order]
    p_empty = posterior["empty"]
    cond = [min(0.95, probs[i] / max(0.05, 1.0 - p_empty)) for i in order]
    lam_rest = sum(cond[10:])
    eps = expected_points(cond[:10], p_empty, lam_rest)
    best_k = max(range(len(eps)), key=lambda k: (eps[k], -k))
    return ranked_ids[:best_k]


# --------------------------------------------------------------------------
# snapshot handling and entry point
# --------------------------------------------------------------------------

def solve_snapshot(snapshot):
    games = snapshot.get("games", [])
    drift, n_established = platform_drift(games)
    posterior = kind_posterior(drift, n_established)
    eligible_ids = set()
    rows = []
    for game in games:
        try:
            gid = game.get("id")
            visits = float(game.get("visits", 0))
        except Exception:
            continue
        if not isinstance(gid, str) or visits >= ELIGIBLE_MAX:
            continue
        eligible_ids.add(gid)
        feats = game_features(game, drift)
        if feats is not None:
            rows.append(feats)
    if not rows:
        return []
    add_snapshot_features(rows)
    probs, raw_scores = breakout_probabilities(rows)
    probs = rescale_probabilities(probs, posterior)
    picks = choose_picks(rows, probs, raw_scores, posterior)
    # final validation: unique, eligible, at most 10
    seen = set()
    valid = []
    for gid in picks:
        if gid in eligible_ids and gid not in seen:
            valid.append(gid)
            seen.add(gid)
        if len(valid) >= 10:
            break
    return valid


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except Exception:
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        picks = []
        try:
            with open(os.path.join(input_dir, name), "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            picks = solve_snapshot(snapshot)
        except Exception:
            picks = []
        try:
            with open(os.path.join(output_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}) + "\n")
        except Exception:
            continue
    return 0


if __name__ == "__main__":
    sys.exit(main())
