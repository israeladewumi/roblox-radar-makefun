"""Shared feature extraction for the Undervisited Radar entry.

Pure stdlib. Used by dev/fit.py for training and copied into main.py for the
submitted entry, so train and serve features cannot drift apart.
"""
import math


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _ols_slope(pts):
    """Slope of y on x for [(x, y), ...]; None if degenerate."""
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
    d = [float(v) for v in g.get("daily_visits") or []]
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
    # robust level: blend of recent nonzero mean and median (spike-resistant)
    level = 0.5 * last3nz + 0.5 * med5nz
    peak_age = float((n - 1) - max(range(n), key=lambda i: d[i])) if n else 0.0
    post_peak_ratio = (last3nz / mx) if mx > 0 else 0.0
    # slopes on log1p scale over nonzero days
    pts = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0]
    slope = _ols_slope(pts)
    half = max(3, n // 2)
    pts_recent = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0 and i >= n - half]
    slope_recent = _ols_slope(pts_recent)
    pts_early = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0 and i < half]
    slope_early = _ols_slope(pts_early)
    # endpoint of exponential fit (level implied by trend at last day)
    fit_level = None
    if slope is not None and len(pts) >= 3:
        mx_ = sum(p[0] for p in pts) / len(pts)
        my_ = sum(p[1] for p in pts) / len(pts)
        fit_level = math.expm1(my_ + slope * (n - 1 - mx_))
    need = max((100000.0 - visits) / 30.0, 1.0)
    favr = fav / visits if visits > 0 else 0.0
    spike_share = mx / sum14 if sum14 > 0 else 0.0
    # consistency: share of last 7 days at >= half the recent level
    cons = (sum(1 for v in last5 if v >= 0.5 * max(last3, 1.0)) / len(last5)) if last5 else 0.0
    # recent-vs-baseline: last3 vs mean of days before last3 (nonzero only)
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
    slopes = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) >= 14 and float(g.get("visits") or 0) >= 25000:
            f7 = sum(d[:7]) / 7.0
            if f7 > 0:
                ratios.append((sum(d[-7:]) / 7.0) / f7)
    if not ratios:  # fallback: any game with a real first week
        for g in games:
            d = g.get("daily_visits") or []
            if len(d) >= 14:
                f7 = sum(d[:7]) / 7.0
                if f7 >= 50:
                    ratios.append((sum(d[-7:]) / 7.0) / f7)
    drift = _median(ratios) if ratios else 1.0
    return {"drift": drift, "log_drift": math.log(max(drift, 0.05))}
