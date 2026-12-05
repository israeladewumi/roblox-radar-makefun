# Undervisited Radar: Rank the Next Roblox Breakout

![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/israeladewumi/roblox-radar-makefun/reward.svg)

Offline Python program (`main.py`, standard library only) that reads one
snapshot JSON from `/input/<id>.in` (or argv paths) and writes a ranked list
of at most 10 eligible game ids (visits < 25,000) to `/output/<id>.out`.

## Approach

- Per-game features (99): nonzero log-trend slopes (full window, recent,
  early, weighted, last-3), fit quality (R², residuals, max single-day jump,
  spike share), shrinkage-adjusted "clean slopes" and a sustained
  min(early, recent) slope, mechanistic 30-day growth projections
  (closed-form, including duration-limited and drift-adjusted variants) and
  the number of days of continued growth needed to reach 100k visits,
  staying-power signals (favorites share, session length, and their
  interactions with growth duration), launch-age features (first-day level,
  launch fades, age-1/age-2 interactions), within-snapshot percentiles, and
  platform drift measured from established games.
- Two fitted models are blended in logit space with a quadratic calibration
  fitted on inner out-of-fold predictions, with separate residual scales and
  intercepts for launch, clean-grower, and other games: a ridge regression
  on log final visits (converted to a breakout probability through its
  out-of-fold residual scale) and a ridge logistic regression on the
  breakout label with the positive class upweighted. All weights are typed
  literals in `main.py`; training was done offline on the 12 public
  practice snapshots.
- List choice maximises expected hidden points exactly: for each candidate
  list length (a prefix of the probability ranking) it enumerates hit
  patterns over the list, convolves them with a Poisson-binomial distribution
  for breakouts outside the list, conditions on the week-kind breakout range
  (quiet 2–4, normal 4–8, viral 11–18) under a drift-based week-kind
  posterior updated by the predicted breakout count, and averages pass
  probabilities over the 0.2 / 0.4 / 0.6 bars. Nothing weeks return an
  empty list. Degenerate snapshots (very few games) fall back to a
  mechanistic projection rule.

## Validation (leave-one-snapshot-out on the 12 practice snapshots)

Every fold refits features → models → calibration → list choice.

- Per-case LOSO scores: p01 0.613, p02 0.469, p03 0.765, p04 0.553,
  p05 0.624, p06 0.637, p07 0.798, p08 0.936, p09 0.851, p10–p12 1.000
- Bars: 28/30; mean score 0.771; estimated hidden points ≈ 94/100
- Second CV (stratified 3-fold snapshot splits, 3 seeds): bars 27/30,
  25/30, 26/30; estimated hidden points 92, 86, 90. A leave-one-kind-out
  stress test (train on 3 week kinds, test on the held-out kind) gives
  21/30 bars and ≈70 estimated points.
- Dev set (13 public examples): 100/100
