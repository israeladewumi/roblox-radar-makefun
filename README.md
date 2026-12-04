# Undervisited Radar — Roblox Breakout Ranker

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## What it does

`main.py` reads one snapshot of Roblox game records from `/input/<id>.in` and
writes a ranked shortlist of at most 10 game ids to `/output/<id>.out`: the
games under 25,000 visits most likely to pass 100,000 visits within the next
30 days, likeliest first.

## How it works

- **Features** per eligible game: log-trend slopes (all-days, nonzero-days,
  recent, Poisson-weighted), acceleration, launch level and fade, spike share
  and post-peak decay, consistency of the rise, a "clean slope" that discounts
  one-day spikes, staying power from favorites share and session length,
  age/velocity against the visits still needed, within-snapshot percentiles,
  platform drift measured from established games, and damped exponential
  projections of the next 30 days.
- **Models**: a four-way geometric blend in logit space — logistic regression,
  a growth-projection ridge (predicts log 30-day growth, converted to a
  breakout probability through residual spread), a damped-exponential
  projection model, and a small gradient-boosted ensemble. Weights were fitted
  on the twelve public practice snapshots and validated leave-one-snapshot-out;
  probabilities are calibrated on out-of-fold predictions.
- **List length**: chosen to maximise expected test points exactly — subset
  enumeration over the top 10 picks combined with a Poisson-binomial count of
  breakouts among the rest, under a week-kind posterior (quiet / normal /
  viral / nothing) inferred from platform drift. On a likely-nothing week the
  empty list wins.

Pure Python standard library, deterministic, well under the 2-second cap.
