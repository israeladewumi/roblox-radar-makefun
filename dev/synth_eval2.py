"""Stress test: final entry (main.rank_snapshot) on synthetic weeks with
practice-like week signatures (drift applied to observed series)."""
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as entry
from synth import gen_snapshot
from fit import score_of


def bar_passes(sc, T):
    return sum(1 for bar in (0.2, 0.4, 0.6) if sc >= bar) if T else (1 if sc == 1 else 0)


if __name__ == "__main__":
    rng = random.Random(20261204)
    tot_pts, tot_max = 0, 0
    for kind in ("quiet", "normal", "viral", "nothing"):
        pts_k, sc_k = 0, []
        for _ in range(10):
            raw, T = gen_snapshot(rng, kind)
            picks = entry.rank_snapshot({"games": raw})
            sc = score_of(picks, T)
            pts_k += bar_passes(sc, T)
            sc_k.append(round(sc, 2))
        mx = 30 if kind != "nothing" else 10
        tot_pts += pts_k
        tot_max += mx
        print(f"{kind}: bar-passes {pts_k}/{mx} scores={sc_k}", flush=True)
    print(f"TOTAL {tot_pts}/{tot_max}")
