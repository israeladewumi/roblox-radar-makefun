"""Synthetic snapshot generator mimicking the described simulation, used to
stress-test the practice-trained model against generator shift."""
import math, random


def gen_week(rng, kind):
    drift_growth = {"viral": 1.6, "normal": 1.0, "quiet": 0.6, "nothing": 0.12}[kind]
    drift_level = {"viral": 1.22, "normal": 1.0, "quiet": 0.93, "nothing": 0.85}[kind]
    n = rng.randint(240, 340)
    games = []
    for i in range(n):
        q = rng.betavariate(2.0, 3.0)  # staying power 0..1
        favr = min(0.3, max(0.002, 0.02 + 0.12 * q + rng.gauss(0, 0.015)))
        sess = max(1.0, 4 + 26 * q + rng.gauss(0, 3.5))
        arch = rng.random()
        age = int(math.exp(rng.uniform(math.log(1), math.log(400))))
        level0 = math.exp(rng.uniform(math.log(3), math.log(3000)))
        if arch < 0.12:  # new launch
            age = rng.randint(1, 6)
            level0 = math.exp(rng.uniform(math.log(30), math.log(2500)))
            g = rng.uniform(0.0, 0.35) * drift_growth
            persist = 6 + 30 * q
        elif arch < 0.34:  # steady grower
            g = rng.uniform(0.02, 0.22) * drift_growth
            persist = 8 + 40 * q
        elif arch < 0.46:  # spike
            g = rng.uniform(-0.02, 0.02)
            persist = 10
        elif arch < 0.56:  # fading
            g = rng.uniform(-0.18, -0.03)
            persist = 10
        elif arch < 0.62:  # late riser (unpredictable)
            g = rng.uniform(-0.01, 0.01)
            persist = 10
        else:  # flat
            g = rng.uniform(-0.015, 0.015) * drift_growth
            persist = 10
        spike_day = rng.randint(3, 13) if 0.34 <= arch < 0.46 else -1
        spike_mult = rng.uniform(4, 15)
        # history: 14 days; level evolves with growth, damped after persist days
        hist = []
        lvl = level0
        # run-in: evolve level for up to 60 days before window for older games
        pre = min(age, 60)
        for t in range(pre):
            damp = math.exp(-t / persist) if g > 0 else 1.0
            lvl *= math.exp(g * damp)
            lvl = max(lvl, 0.5)
        visits_pre = 0.0
        if age > 14:
            visits_pre = lvl * rng.uniform(8, 90)  # crude older history
        for t in range(14):
            day_age = age - 14 + t  # age of game on this day (approx)
            if day_age < 0:
                hist.append(0)
                continue
            damp = math.exp(-max(day_age, 0) / persist) if g > 0 else 1.0
            lvl *= math.exp(g * damp) * (drift_level ** (2 / 14))
            v = lvl * math.exp(rng.gauss(0, 0.25))
            if t == spike_day:
                v *= spike_mult
            hist.append(max(0, int(round(v))))
        visits = int(visits_pre + sum(hist)) if age > 14 else int(sum(hist))
        if age <= 14:
            visits = int(sum(hist))
        # future 30 days
        fut = 0.0
        fl = lvl
        late = 0.56 <= arch < 0.62
        for t in range(30):
            gt = g
            if late and t >= rng.randint(3, 12):
                gt = rng.uniform(0.08, 0.25) * drift_growth
            damp = math.exp(-(age + t) / persist) if gt > 0 else 1.0
            fl *= math.exp(gt * damp) * (drift_level ** (2 / 14))
            v = fl * math.exp(rng.gauss(0, 0.3))
            if spike_day >= 0 and t < 4:
                v *= 1 + (spike_mult - 1) * math.exp(-(14 - spike_day + t) / 2.5)
            fut += max(0.0, v)
        final = visits + int(fut)
        games.append({
            "id": f"g{1000 + i}", "name": f"Game {i}", "creator": "synth",
            "visits": visits, "favorites": int(visits * favr),
            "avg_session_min": round(sess, 1), "days_since_release": age,
            "daily_visits": hist, "_final": final,
        })
    T = {g["id"] for g in games if g["visits"] < 25000 and g["_final"] >= 100000}
    return games, T


RANGES = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18), "nothing": (0, 0)}


def gen_snapshot(rng, kind):
    for _ in range(200):
        games, T = gen_week(rng, kind)
        lo, hi = RANGES[kind]
        if lo <= len(T) <= hi:
            return games, T
    return games, T


if __name__ == "__main__":
    rng = random.Random(42)
    for kind in ("quiet", "normal", "viral", "nothing"):
        games, T = gen_snapshot(rng, kind)
        elig = sum(1 for g in games if g["visits"] < 25000)
        print(kind, "games", len(games), "eligible", elig, "breakouts", len(T))
