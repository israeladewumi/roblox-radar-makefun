"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot from the input directory (default /input, override with
MAKEFUN_INPUT_DIR) and writes a ranked shortlist of at most 10 game ids to
the matching file in the output directory (default /output, override with
MAKEFUN_OUTPUT_DIR).  A game is eligible below 25,000 visits and breaks out
when its visits reach 100,000 within the following 30 days.

Method, fitted on the 12 public practice snapshots:
  * platform drift from established games scales every forecast and
    identifies the kind of week (viral / normal / quiet / nothing broke out);
  * each eligible game gets a mechanistic 30-day projection from a
    spike-robust recent level and a shrunk log-linear growth slope, with
    momentum decaying toward the drift at a rate set by staying power
    (favorites share and session length), under two paths (sustain/stall)
    mixed by a fitted sustain probability;
  * one-day spike traps are projected from their pre-spike base;
  * the projection feeds a regularised logistic model blended with a
    direct feature logistic model, plus a small late-riser floor;
  * list length maximises expected bounty points under simulated breakout
    sets, with an empty-week posterior from the drift.
Standard library only; deterministic (fixed simulation seed).
"""

import json
import math
import os
import random
import statistics

# --------------------------------------------------------------------------
# Fitted constants (leave-one-snapshot-out validated on the practice set)
# --------------------------------------------------------------------------
BLEND_MECH = 0.6
# projection: ad, bd, logH0, h1, h2, e0, e1, e2, yw, kex
THETA = (1.0325, 0.0018125, 3.04758872, 0.5825, -0.215625,
         0.0453125, 0.0534375, 0.0290625, 0.58125, 3.875)
ZF = (-3.0749256980956763, 0.5032539492329287)   # log-favorites mean, sd
ZS = (2.459892476786995, 0.6200913324377849)     # log-session mean, sd
# logistic weights on [1, xproj, zfav, zsess, jpen, jpen2, ageh, launch,
# young, drift20, ll3, spen, launchX, youngX, xDrift, fade5, b6s5,
# edrift20, eq7520]
W_MECH = (-1.9996, 1.202, 0.3446, 0.2268, -0.1465, -0.2705, -0.1771,
          -0.0491, -0.0002, 0.225, 0.1819, -0.0086, 0.0789, -0.0988,
          -0.3072, 0.315, 0.199, 0.1627, 0.2912)
# sustain-probability weights on [1, s, drift20, nhfrac, bs5, ll3, hi]
Q_SUSTAIN = (1.4625, 1.05, 0.68125, 1.9625, 0.68125, -0.3875, -0.375)
# stall path: excess scale, excess shift, log half-life
SPAR = (0.3875, -0.03375, 2.16675947)
# late-riser floor on [1, drift20, ageh, ll3]
LATE = (-5.25, 0.675, -1.75, 0.48125)
# direct logistic weights on [1, ll3, bs5, b6s5, b3s5, r, zfav, zsess,
# jpen, jpen2, ageh, launch, young, drift20, lb, spen, fade5, ll3xbs,
# launchLl3, youngBs]
W_PURE = (-1.8646, 1.1489, 1.6369, 0.6308, 0.2651, 0.2765, 0.4993,
          0.4227, -0.4787, -0.8047, -0.4423, 0.2062, 0.3112, 1.3985,
          0.0192, -0.0231, 1.0021, 0.0227, -0.1892, 0.3292)
# week-kind drift (mean, sd) and hidden-set priors
KIND_STATS = {
    "quiet": (-0.008082504927365633, 0.003652047126443509, 6.0 / 17.0),
    "normal": (0.000999234346683632, 0.0035, 3.0 / 17.0),
    "viral": (0.026521082380330244, 0.0035, 6.0 / 17.0),
    "empty": (-0.023163447007112037, 0.0035, 2.0 / 17.0),
}
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [0.0]
for _w in RANK_W:
    IDEAL.append(IDEAL[-1] + _w)
SIM_DRAWS = 3000
SIM_SEED = 20261204


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 40 else 1.0
    ez = math.exp(z) if z > -40 else 0.0
    return ez / (1.0 + ez)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def slope_log(d):
    n = len(d)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = 0.0
    num = 0.0
    for x in range(n):
        den += (x - mx) ** 2
        num += (x - mx) * (ys[x] - my)
    return num / den if den else 0.0


def shrink_sxx(n, c=8.0):
    sxx = n * (n * n - 1) / 12.0
    return sxx / (sxx + c) if sxx > 0 else 0.0


def winsorize(h):
    w = []
    for t, x in enumerate(h):
        if t == 0:
            w.append(x)
        else:
            cap = 3.0 * statistics.median(h[max(0, t - 3):t]) + 30.0
            w.append(min(x, cap))
    return w
