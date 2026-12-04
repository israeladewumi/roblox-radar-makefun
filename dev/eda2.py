"""Growth dynamics: how does realized 30-day growth relate to snapshot features?
Uses outcomes (final visits) for ALL games, eligible or not."""
import json, math, os, statistics as st

KIT = os.path.expanduser(
    "~/workspace/makefun/kit-radar-roblox/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
IN = os.path.join(KIT, "examples/input")
REF = os.path.join(KIT, "examples/reference")


def slope_log(d):
    pts = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 3:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else None


def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0


allrows = []
for i in range(1, 13):
    cid = f"p{i:02d}"
    snap = json.load(open(os.path.join(IN, cid + ".in")))
    ref = json.load(open(os.path.join(REF, cid + ".out")))
    outcomes = ref["outcomes"]
    T = set(ref["breakouts"])
    for g in snap["games"]:
        d = g["daily_visits"]
        final = outcomes.get(g["id"])
        if final is None:
            continue
        last3 = sum(d[-3:]) / 3
        last7 = sum(d[-7:]) / 7
        # realized avg daily over next 30
        fut_daily = (final - g["visits"]) / 30.0
        allrows.append(dict(
            cid=cid, id=g["id"], visits=g["visits"], final=final,
            fut_daily=fut_daily, last3=last3, last7=last7,
            slope=slope_log(d), favr=g["favorites"] / g["visits"] if g["visits"] else 0,
            sess=g["avg_session_min"], age=g["days_since_release"],
            elig=g["visits"] < 25000, y=1 if g["id"] in T else 0,
            nonzero=sum(1 for v in d if v > 0), sum14=sum(d), d=d,
        ))

print(f"games with outcomes: {len(allrows)}")

# For games with last3 >= 50 (meaningful level), growth factor = fut_daily/last3
sub = [r for r in allrows if r["last3"] >= 50 and r["slope"] is not None]
print(f"\nsubset last3>=50 & slope defined: {len(sub)}")
for name, key in [("slope", "slope"), ("favr", "favr"), ("sess", "sess"),
                  ("log age", None), ("log last3", None)]:
    if key:
        xs = [r[key] for r in sub]
    elif name == "log age":
        xs = [math.log(r["age"]) for r in sub]
    else:
        xs = [math.log(r["last3"]) for r in sub]
    ys = [math.log(max(r["fut_daily"], 0.01) / r["last3"]) for r in sub]
    print(f"corr(log growth, {name}) = {corr(xs, ys):.3f}")

# growth factor by slope bucket
print("\nslope bucket -> median growth factor (fut_daily/last3), n")
buckets = [(-9, -0.05), (-0.05, 0), (0, 0.03), (0.03, 0.07), (0.07, 0.12), (0.12, 0.2), (0.2, 9)]
for lo, hi in buckets:
    b = [r["fut_daily"] / r["last3"] for r in sub if lo <= r["slope"] < hi]
    if b:
        print(f"  [{lo},{hi}): med={st.median(b):.2f} p25={sorted(b)[len(b)//4]:.2f} p75={sorted(b)[3*len(b)//4]:.2f} n={len(b)}")

# staying power: within slope>0.07, split by favr and sess
print("\nwithin slope>0.07 growers: growth by favr tercile / sess tercile")
grow = [r for r in sub if r["slope"] > 0.07]
for key in ("favr", "sess"):
    vals = sorted(r[key] for r in grow)
    t1, t2 = vals[len(vals) // 3], vals[2 * len(vals) // 3]
    for lab, sel in [("low", lambda r: r[key] <= t1), ("mid", lambda r: t1 < r[key] <= t2), ("high", lambda r: r[key] > t2)]:
        b = [r["fut_daily"] / r["last3"] for r in grow if sel(r)]
        print(f"  {key} {lab}: med growth={st.median(b):.2f} n={len(b)}")

# week effect: median growth of growers per snapshot
print("\nper-snapshot median growth (slope>0.05, last3>=50) and drift proxies")
for i in range(1, 13):
    cid = f"p{i:02d}"
    b = [r["fut_daily"] / r["last3"] for r in sub if r["cid"] == cid and r["slope"] > 0.05]
    allg = [r for r in allrows if r["cid"] == cid]
    est = [r for r in allg if not r["elig"]]
    # established drift: median last7/first7 among ineligible
    ratios = []
    for r in est:
        f7 = sum(r["d"][:7]) / 7
        if f7 > 0:
            ratios.append((sum(r["d"][-7:]) / 7) / f7)
    # fraction of eligible with slope>0.1
    elig_slopes = [r["slope"] for r in allg if r["elig"] and r["slope"] is not None]
    frac = sum(1 for s in elig_slopes if s > 0.1) / max(1, len(elig_slopes))
    print(f"  {cid}: grower med growth={st.median(b) if b else float('nan'):.2f} (n={len(b)}) "
          f"est_drift_med={st.median(ratios) if ratios else float('nan'):.3f} frac_slope>0.1={frac:.3f} breakouts={sum(r['y'] for r in allg)}")

# New games (age<=3): what predicts breakout?
print("\nyoung games (age<=3, eligible): breakout rate by last-day level")
young = [r for r in allrows if r["elig"] and r["age"] <= 3]
print(f"  n={len(young)} breakouts={sum(r['y'] for r in young)}")
for lo, hi in [(0, 50), (50, 150), (150, 300), (300, 600), (600, 1e9)]:
    b = [r for r in young if lo <= r["d"][-1] < hi]
    if b:
        print(f"  last_day [{lo},{hi}): n={len(b)} breakout_rate={sum(r['y'] for r in b)/len(b):.3f} med_favr={st.median([r['favr'] for r in b]):.3f} med_sess={st.median([r['sess'] for r in b]):.1f}")

# Spike games: max day share of sum14 high, slope low -> breakout rate?
print("\nspike check (eligible, sum14>=500): breakout rate by max-day share")
sp = [r for r in allrows if r["elig"] and r["sum14"] >= 500]
for lo, hi in [(0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1.01)]:
    b = [r for r in sp if lo <= max(r["d"]) / r["sum14"] < hi]
    if b:
        print(f"  share [{lo},{hi}): n={len(b)} breakout_rate={sum(r['y'] for r in b)/len(b):.3f}")

# Fading games: slope < -0.05
fad = [r for r in allrows if r["elig"] and r["slope"] is not None and r["slope"] < -0.05]
print(f"\nfading (slope<-0.05): n={len(fad)} breakouts={sum(r['y'] for r in fad)}")
# Flat games with high level: last3>=800 slope in [-0.02,0.02]
flat = [r for r in allrows if r["elig"] and r["last3"] >= 800 and r["slope"] is not None and abs(r["slope"]) < 0.02]
print(f"flat high-level (last3>=800, |slope|<0.02): n={len(flat)} breakouts={sum(r['y'] for r in flat)}")
for r in flat:
    if r["y"]:
        print(f"   breakout: {r['cid']} visits={r['visits']} last3={r['last3']:.0f} favr={r['favr']:.3f} sess={r['sess']} age={r['age']} final={r['final']}")
