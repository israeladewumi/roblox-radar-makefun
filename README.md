# Undervisited Radar — rank the next Roblox breakout

[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads a snapshot of game records and writes a ranked
shortlist (at most 10 ids) of the games under 25,000 visits most likely to
pass 100,000 visits within the next 30 days.

## How it works

- **Platform drift.** The median log-growth slope of established games
  (25,000+ visits) estimates which kind of week the snapshot is — viral,
  normal, quiet, or empty — since the whole platform drifts together. A
  Gaussian posterior over week kinds also drives the empty-list decision.
- **Per-game features.** Spike-resistant recent level (one-day spikes above
  2.5x the prior maximum are capped, since spike-driven games essentially
  never break out), shrinkage log-linear slopes over recent and full
  windows, week-over-week ratio, up-day consistency, volatility, max-day
  share, shrunk favorites share and session length (the noisy staying-power
  signals), history length, and within-snapshot percentiles.
- **Two-path projection.** Each game's next 30 days are projected under a
  sustaining path (growth decays with a half-life set by staying power) and
  a stalling path; the log ratio of projected final visits to the 100,000
  bar feeds the model.
- **Probability model.** A regularised logistic regression on breakout
  outcomes is blended with a ridge regression on log final visits
  (Platt-calibrated), with a dedicated submodel for launches with at most
  five days of history. Weights were fitted on the 12 public practice
  snapshots and validated leave-one-snapshot-out; a small staying-power
  floor covers unpredictable late risers. Probabilities are rescaled so
  their sum matches the week-kind posterior's expected breakout count.
- **List policy.** Games are ranked by breakout probability; the list
  length (0–10) maximises exact expected bounty points under the scoring
  formula, enumerating hit subsets against a Poisson breakout-count
  distribution and the empty-week posterior. No randomness: output is
  byte-identical across runs.

## Running

`main.py` (Python 3.13, standard library only) reads each `/input/<id>.in`
and writes `/output/<id>.out`; `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
override the directories. Invalid or unparseable cases fall back to an
empty list rather than crashing.
