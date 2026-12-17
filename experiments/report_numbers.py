"""Numbers quoted in the report that run_all.py and make_figures.py do not print.

  1  CCE gap of uniform play: random games of E1, combination lock of E5, and fully random against ring
     rewards for m = 2..5 (the six games per point of E4).
  2  One run with the theoretical bonus constant (first game of E1): size of the first bonus and share of
     (episode, player, step, state) at which the estimate V sits at its cap H + 1 - h.
  3  The theoretical constant uses Corollary 19 (xi = 10 sqrt(H B log(B/delta) / t)). For every simulated
     setting, the six terms of Theorem 20 divided by xi, at the failure level delta / (m H S A K) of Lemma 12.

Usage: python experiments/report_numbers.py   -> results/report_numbers.txt (a few seconds).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlearning.train import random_game, ring_game, lock_game, train      # noqa: E402
from vlearning.evaluate import uniform_gap                                # noqa: E402
from run_all import C_THEORY, S, H, A, OUT                                # noqa: E402

DELTA = 0.1                                                               # default of train()
lines = []


def mean_gap(games):
    return np.mean([uniform_gap(g) for g in games])


# ------------------------------------------------------------------ 1  uniform play
lines.append(f"uniform play, random games of E1 (m=2, 10 games): gap = {mean_gap(random_game(2, A, S, H, s) for s in range(10)):.3f}")
lines.append(f"uniform play, combination lock of E5 (4 games): gap = {mean_gap(lock_game(m=2, A=3, H=4, d=0.1, seed=s) for s in range(4)):.3f}")
for m in (2, 3, 4, 5):
    full = mean_gap(random_game(m, 2, S, H, s) for s in range(6))
    ring = mean_gap(ring_game(m, 2, S, H, s) for s in range(6))
    lines.append(f"uniform play, m={m}, A=2 (6 games): gap = {full:.3f} with fully random rewards, {ring:.3f} with ring rewards")

# ------------------------------------------------------------------ 2  theoretical constant, one run
K = 1_000_000
run = train(random_game(2, A, S, H, 0), K, c=C_THEORY, seed=1000, snap=True)
cap = (H - np.arange(H))[None, None, :, None]                             # H + 1 - h for h = 1..H
lines.append(f"c={C_THEORY:.2f}, K=1e6, first game of E1: iota = {run.iota:.2f}, first bonus = "
             f"{C_THEORY * np.sqrt(H ** 3 * A * run.iota):.0f}, V at its cap in "
             f"{100 * np.mean(run.Vsnap >= cap - 1e-12):.1f}% of all (episode, player, step, state)")


# ------------------------------------------------------------------ 3  Corollary 19 at the simulated settings
def weights(H, t):                                                        # alpha_t^i, i = 1..t (as in cor19_check.ipynb)
    alpha = (H + 1) / (H + np.arange(1, t + 1))
    tail = np.cumprod((1 - alpha)[::-1])[::-1]
    return alpha * np.append(tail[1:], 1.0)


def thm20_terms(H, B, t, delta):                                          # six terms, tuning of Corollary 19
    i = np.arange(1, t + 1)
    a, a_t = weights(H, t), (H + 1) / (H + t)
    L = np.log(B / delta)
    eta = gamma = np.sqrt(H * np.log(B) / (B * i))
    return np.array([a_t * np.log(B) / eta[-1], B / 2 * np.sum(eta * a), a_t * L / 2,
                     B * np.sum(gamma * a), np.sqrt(2 * L * np.sum(a ** 2)), a_t * L / gamma[-1]])


def xi_claimed(H, B, t, delta):
    return 10 * np.sqrt(H * B * np.log(B / delta) / t)


SETTINGS = [("E1", 2, H, S, A, 10 ** 6), ("E2", 2, H, S, A, 10 ** 5)]     # (experiment, m, H, S, A, K), as in run_all.py
SETTINGS += [(f"E3 H={h}", 2, h, S, A, 10 ** 5) for h in (2, 3, 4, 5)]
SETTINGS += [(f"E4 m={m}", m, H, S, 2, 3 * 10 ** 5) for m in (2, 3, 4, 5)]
SETTINGS += [(f"E4 A={a}", 2, H, S, a, 3 * 10 ** 5) for a in (3, 4)]
SETTINGS += [("E5", 2, 4, 2, 3, 10 ** 6)]
T_GRID = np.unique(np.round(np.logspace(0, 6, 31)).astype(int))           # t = 1, ..., 1e6 (largest K)
worst = 0.0
for name, m_, h_, s_, a_, k_ in SETTINGS:
    delta = DELTA / (m_ * h_ * s_ * a_ * k_)
    ratio = max(thm20_terms(h_, a_, t, delta).sum() / xi_claimed(h_, a_, t, delta) for t in T_GRID)
    worst = max(worst, ratio)
    lines.append(f"Corollary 19, {name:7s} (H={h_}, B={a_}, delta'={delta:.1e}): six terms of Theorem 20 / xi <= "
                 f"{ratio:.3f} (31 values of t from 1 to 1e6)")
lines.append(f"Corollary 19, all simulated settings: six terms of Theorem 20 / xi <= {worst:.3f}")

open(os.path.join(OUT, "report_numbers.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
