# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A compact, standard-library-only Python entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
For each snapshot it reads `/input/<id>.in` and writes `/output/<id>.out`
with `{"ranked": [...]}` — up to 10 eligible games (under 25,000 visits)
most likely to pass 100,000 visits within 30 days, or an empty list when
the week looks like one where nothing breaks out.

## Approach

**Features (95 per game).** Growth is summarised by several log-linear
slopes over the nonzero days — all-days, Poisson-weighted, recent 7/5,
early, recency-weighted, a spike-robust slope (days above 3× the median
excluded), post-peak slope and a quadratic-fit end slope — plus residual
SD (n−2 denominator), correlation, spike share/ratio and a
consistency-discounted "clean slope". Each slope is turned into a
*projection margin*: the log ratio between a 30-day projection whose
growth decays with a half-life (5/10/20 days, and a favourite-share-driven
half-life) and the visits still needed to reach 100,000, alongside the
constant growth rate that would exactly meet the need. Staying power
comes from favourite share (raw, shrunk, square-rooted) and session
length, interacted with level and slope. Launch-window terms cover games
with a week or less of history, and seven within-snapshot percentiles
rank each game against the other eligible games. A snapshot-level drift
statistic (median second-half vs first-half log change among established
games) is shared by all games in the snapshot.

**Probability blend.** Five components are trained on the 12 public
practice snapshots and blended on the logit scale
(0.40 logistic / 0.35 ridge / 0.15 projection-H / 0.10 pairwise), then
quadratically calibrated:

- L2-regularised logistic regression (Nesterov gradient descent);
- ridge regression on log future visits, converted to a breakout
  probability with a normal CDF whose σ is bucketed by predicted gap;
- two one-feature logistic models on projection margins;
- a pairwise ranking model (60 sampled negatives per positive).

Leave-one-snapshot-out comparison preferred the single pair-sampling
seed (12345) over a 3-seed average, so the single-seed coefficients ship.

**List choice.** Ranking alone does not decide how many games to name.
The snapshot drift gives a posterior over week kinds (nothing / quiet /
normal / viral). For each candidate prefix length 0–10 the program
enumerates hit subsets of the picks, rescales pick probabilities to the
kind's expected breakout count, and computes expected points under the
bounty's bar scoring (0.2/0.4/0.6), with outside breakouts modelled as
Poisson. The length with the highest expected points wins; degenerate
snapshots with at most two eligible games pick the top game only when
its probability is at least 0.5.

## Validation

- **Leave-one-snapshot-out** over the 12 practice snapshots:
  **25/30 bars, mean score 0.718** (seed-averaged pairwise variant:
  23/30, mean 0.674). All three nothing-broke-out weeks correctly
  returned empty lists out of sample.
- **Public dev scorer:** **92/100, 12 of 13 cases** — the brief's example
  returns exactly `["g114"]`; the only miss is p02 at 0.296 against its
  0.4 bar, a near-boundary ordering swap between two similar growers.
- Deterministic (byte-identical reruns), standard library only, worst
  public case ≈ 1.0 s on a throttled shared VM against the 2 s cap.
- Input handling tolerates BOMs, malformed JSON, duplicate ids, NaN
  literals, missing fields and short (7-day) series, always writing
  valid JSON.

## Layout

- `main.py` — the whole entry (features, fitted coefficients as literals,
  blend, list choice, file IO; also accepts an `argv` input/output pair
  and `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` overrides for testing).
- `LICENSE` — MIT.
