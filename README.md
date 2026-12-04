# Undervisited Radar — Roblox breakout ranking

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Task

Each test is one snapshot of 240–340 games (visits, favorites, average
session length, days since release, last 14 days of daily visits). The
program writes a ranked list of at most 10 game ids with visits < 25,000:
the games likeliest to pass 100,000 visits within 30 days. Scoring is
discounted precision against the true breakout set (rank i earns
1/log2(i+1)), normalised by the best achievable list of the same length;
hidden tests pass at score bars 0.2 / 0.4 / 0.6, and two "nothing weeks"
pass only with an empty list.

## Model

A blend of three fitted views of the same 14-day history (`main.py`, pure
standard library, weights embedded):

1. **Logistic breakout model** — regularised logistic regression on trend
   (OLS slope of log daily visits, recent slope, acceleration), level
   (nonzero-based recent level so pre-release zeros don't dilute launches),
   staying power (favorites share, session length), spike and consistency
   statistics, a "clean slope" (slope × consistency × (1 − spike share))
   that separates smooth exponential growth from one-day spikes, age and
   velocity terms, within-snapshot percentiles, and snapshot-level platform
   drift measured from established games (the week-kind signal).
2. **Growth-projection model** — ridge regression of realised 30-day
   growth (trained on every game with a known outcome), projected from the
   trend endpoint for rising games, converted to a breakout probability
   from the margin over 100,000 visits and the slope-bucket residual
   spread.
3. **Exponential projection** — a damped exponential continuation of the
   fitted trend, as a probability with a wide spread.

The three probabilities combine geometrically (0.3 / 0.6 / 0.1) and are
logit-calibrated. The list length maximises expected test points under the
scoring rule, computed exactly: subset enumeration over the top-10
candidates combined with the Poisson-binomial hit-count distribution of
the rest, under a drift-based nothing-week prior (breakout weeks
conditioned on at least one success, matching the 15-of-17 structure).

## Validation

Fitted on the kit's 12 practice snapshots (2,325 eligible games, 68
breakouts). Leave-one-snapshot-out cross-validation, scored exactly as the
hidden tests (bar-passes at 0.2/0.4/0.6 plus correct nothing weeks,
max 30): **27/30 bar-passes, mean score 0.72**, all three nothing weeks
correctly empty. On the kit's dev checker the final entry scores 1.00 on
the sponsor example and passes all 12 practice snapshots (0.47–1.00).
A synthetic generator with planted archetypes (launches, steady growers,
spikes, faders, late risers) stress-tests robustness to generator shift
(`dev/synth_eval2.py`).

Runtime ≈ 0.3 s for a 340-game snapshot including interpreter start
(limit 2 s); output is deterministic (exact computation, byte-identical
reruns).

## Layout

- `main.py` — the entry (reads `/input/<id>.in`, writes `/output/<id>.out`)
- `dev/` — analysis, model fitting, cross-validation and the synthetic
  stress test used to build the entry
