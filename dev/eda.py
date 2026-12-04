"""EDA on the 12 practice snapshots: what separates breakouts from the rest?"""
import json, math, os, statistics as st

KIT = os.path.expanduser(
    "~/workspace/makefun/kit-radar-roblox/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
IN = os.path.join(KIT, "examples/input")
REF = os.path.join(KIT, "examples/reference")


def load(cid):
    snap = json.load(open(os.path.join(IN, cid + ".in")))
    ref = json.load(open(os.path.join(REF, cid + ".out")))
    return snap, ref


def feats(g):
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    fav = g["favorites"]
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    first7 = sum(d[:7]) / 7 if n >= 7 else (sum(d) / n if n else 0)
    med = st.median(d)
    mx = max(d) if d else 0
    # log-linear slope over positive days
    pts = [(i, math.log1p(v)) for i, v in enumerate(d) if v > 0]
    slope = 0.0
    if len(pts) >= 3:
        mx_ = sum(p[0] for p in pts) / len(pts)
        my_ = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx_) ** 2 for p in pts)
        slope = sum((p[0] - mx_) * (p[1] - my_) for p in pts) / den if den else 0.0
    need = (100000 - visits) / 30.0  # avg daily needed over next 30d
    return dict(
        visits=visits, fav_ratio=fav / visits if visits else 0, sess=sess, age=age,
        last3=last3, last7=last7, first7=first7, med=med, mx=mx, slope=slope,
        spike_ratio=(mx / med if med > 0 else (999 if mx > 0 else 0)),
        recent_ratio=(last3 / first7 if first7 > 0 else 0),
        need=need, last3_vs_need=(last3 / need if need > 0 else 0),
        sum14=sum(d), nonzero=sum(1 for v in d if v > 0),
    )


rows = []
for i in range(1, 13):
    cid = f"p{i:02d}"
    snap, ref = load(cid)
    T = set(ref["breakouts"])
    outcomes = ref["outcomes"]
    # platform drift: established games (>=25k) median daily trend
    est = [g for g in snap["games"] if g["visits"] >= 25000]
    drift = None
    if est:
        f7 = st.median([sum(g["daily_visits"][:7]) / 7 for g in est])
        l7 = st.median([sum(g["daily_visits"][-7:]) / 7 for g in est])
        drift = l7 / f7 if f7 > 0 else None
    print(f"{cid}: games={len(snap['games'])} breakouts={len(T)} drift={drift:.3f}" if drift else f"{cid}: games={len(snap['games'])} breakouts={len(T)}")
    for g in snap["games"]:
        if g["visits"] >= 25000:
            continue
        f = feats(g)
        f["y"] = 1 if g["id"] in T else 0
        f["cid"] = cid
        f["final"] = outcomes.get(g["id"])
        rows.append(f)

pos = [r for r in rows if r["y"]]
neg = [r for r in rows if not r["y"]]
print(f"\neligible games: {len(rows)}  breakouts: {len(pos)}  base rate {len(pos)/len(rows):.3f}")
keys = ["visits", "fav_ratio", "sess", "age", "last3", "last7", "med", "slope",
        "spike_ratio", "recent_ratio", "last3_vs_need", "sum14", "nonzero"]
print(f"{'feature':<16}{'pos_med':>12}{'neg_med':>12}{'pos_p25':>12}{'neg_p75':>12}")
for k in keys:
    pv = sorted(r[k] for r in pos)
    nv = sorted(r[k] for r in neg)
    def q(v, p):
        return v[min(len(v) - 1, int(p * len(v)))]
    print(f"{k:<16}{st.median(pv):>12.4g}{st.median(nv):>12.4g}{q(pv,0.25):>12.4g}{q(nv,0.75):>12.4g}")

# How well does simple last3_vs_need rank? AUC-ish: fraction of pos above neg median etc.
# Check: distribution of last3 for breakouts — do they already exceed need?
print("\nbreakouts with last3 >= need:", sum(1 for r in pos if r["last3"] >= r["need"]), "/", len(pos))
print("breakouts with slope > 0.05:", sum(1 for r in pos if r["slope"] > 0.05), "/", len(pos))
print("breakouts with slope <= 0:", sum(1 for r in pos if r["slope"] <= 0), "/", len(pos))
print("non-breakouts with last3 >= need:", sum(1 for r in neg if r["last3"] >= r["need"]), "/", len(neg))

# Growth needed: for breakouts, implied growth factor from last3 to required avg
print("\n--- per-breakout detail (sorted by last3_vs_need) ---")
for r in sorted(pos, key=lambda r: r["last3_vs_need"]):
    print(f"{r['cid']} visits={r['visits']:>6} last3={r['last3']:>8.1f} need={r['need']:>7.1f} "
          f"ratio={r['last3_vs_need']:.2f} slope={r['slope']:.3f} favr={r['fav_ratio']:.3f} "
          f"sess={r['sess']} age={r['age']} spike={r['spike_ratio']:.1f} final={r['final']}")
