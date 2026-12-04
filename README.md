# Undervisited Radar — rank the next Roblox breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads a snapshot of game records and ranks the games
under 25,000 visits most likely to pass 100,000 visits within 30 days.

## Approach

- Platform drift is estimated from established games (25,000+ visits); it
  separates viral, normal, quiet and nothing-broke-out weeks and scales
  every game's forecast.
- Each eligible game gets a mechanistic 30-day projection: a spike-robust
  recent level, a shrunk log-linear growth slope, and momentum that decays
  toward the platform drift with a half-life set by staying power
  (favorites share and average session length).
- One-day spike traps are detected by the largest single-day jump against
  the preceding median; spiked games are projected from their pre-spike
  base with no momentum.
- The projection is combined with staying-power, spike, age and launch
  features in a regularised logistic model fitted on the 12 public
  practice snapshots (leave-one-snapshot-out validated).
- List length is chosen per snapshot by simulating breakout sets from the
  fitted probabilities and keeping the length with the highest expected
  bounty points, which also decides when to answer with an empty list.

## Run

`main.py` (Python 3.13, standard library only) reads each
`/input/<id>.in` snapshot and writes `/output/<id>.out`. The directories
can be overridden with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`.

## Licence

MIT — see `LICENSE`.
