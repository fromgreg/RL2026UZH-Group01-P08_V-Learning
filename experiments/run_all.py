"""All experiments of the report. Results go to results/<name>.npy; figures are made by make_figures.py.

  E1  convergence: CCE gap of the output policy vs K (up to 1e6), m = 2, with the theoretical bonus constant
      and a small one; upper bound (cheating deviator) and lower bound (best Markov deviation found).
  E2  bonus constant c: gap, the proof's certificate D_1/K, and how often the optimism (Lemma 13) and
      pessimism (Lemma 14) events fail.
  E3  learning rate alpha_t = (lam+1)/(lam+t) for lam in {0 (=1/t), 1, H, 4H}, horizons H = 2..5.
  E4  number of players m = 2..5 (ring game, so joint actions grow as 2^m) and number of actions A = 2..4.
  E5  hard exploration (combination-lock game, m = 2, A = 3, H = 4): gap vs K for several bonus constants.

Usage: python experiments/run_all.py [E1 E2 E3 E4 E5]   (default: all). Uses 2 processes.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlearning.train import random_game, ring_game, lock_game, train                              # noqa: E402
from vlearning.evaluate import (evaluate, gap_curves, uniform_gap, event_violations,   # noqa: E402
                                markov_lower_bound)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
C_THEORY = 10 * np.sqrt(2) + 1          # smallest c for which the analysis goes through with Cor. 19 (R8)
S, H, A = 3, 3, 2


def checkpoints(K, per_decade=5):
    n = int(round(np.log10(K) * per_decade))
    return np.unique(np.round(np.logspace(1, np.log10(K), n - per_decade + 1)).astype(int))


# ---------------------------------------------------------------------------------------------- E1
def e1_job(args):
    c, seed, K = args
    g = random_game(2, A, S, H, seed)
    run = train(g, K, c=c, seed=1000 + seed)
    U, W = evaluate(run)
    cps = checkpoints(K)
    out = gap_curves(run, U, W, cps)
    lo_cps = cps[cps >= 100]
    lo = markov_lower_bound(run, U, lo_cps, sweeps=2)
    return dict(c=c, seed=seed, K=cps, gap_up=out["gap_up"], cert=out["cert"], lo_K=lo_cps, gap_lo=lo,
                uniform=uniform_gap(g))


def E1(pool):
    K = 1_000_000
    jobs = [(c, s, K) for c in (C_THEORY, 0.3) for s in range(10)]
    return pool.map(e1_job, jobs)


# ---------------------------------------------------------------------------------------------- E2
C_GRID = (C_THEORY, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.0)


def e2_job(args):
    c, seed, K = args
    g = random_game(2, A, S, H, seed)
    run = train(g, K, c=c, seed=2000 + seed, snap=True)
    U, W = evaluate(run)
    cps = checkpoints(K)
    out = gap_curves(run, U, W, cps)
    opt, pes = event_violations(run, U, W)
    return dict(c=c, seed=seed, K=cps, gap_up=out["gap_up"], cert=out["cert"], opt_viol=opt, pes_viol=pes,
                uniform=uniform_gap(g))


def E2(pool):
    return pool.map(e2_job, [(c, s, 100_000) for c in C_GRID for s in range(8)])


# ---------------------------------------------------------------------------------------------- E3
def e3_job(args):
    lam_mult, Hh, seed, K, c = args
    g = random_game(2, A, S, Hh, seed)
    lam = lam_mult * Hh if lam_mult >= 0 else 1.0        # -1 encodes lam = 1
    run = train(g, K, c=c, lam=lam, seed=3000 + seed, snap=True)
    U, W = evaluate(run)
    cps = checkpoints(K)
    out = gap_curves(run, U, W, cps)
    opt, pes = event_violations(run, U, W)
    return dict(lam_mult=lam_mult, lam=lam, H=Hh, seed=seed, c=c, K=cps, gap_up=out["gap_up"],
                cert=out["cert"], opt_viol=opt, pes_viol=pes, uniform=uniform_gap(g))


def E3(pool):
    jobs = [(lm, Hh, s, 100_000, 0.3) for lm in (0, -1, 1, 4) for Hh in (2, 3, 4, 5) for s in range(6)]
    return pool.map(e3_job, jobs)


# ---------------------------------------------------------------------------------------------- E4
def e4_job(args):
    m, Aa, seed, K, c = args
    g = ring_game(m, Aa, S, H, seed)
    run = train(g, K, c=c, seed=4000 + seed)
    U, W = evaluate(run)
    cps = checkpoints(K)
    out = gap_curves(run, U, W, cps)
    return dict(m=m, A=Aa, seed=seed, c=c, K=cps, gap_up=out["gap_up"], cert=out["cert"], uniform=uniform_gap(g))


def E4(pool):
    jobs = [(m, 2, s, 300_000, 0.3) for m in (2, 3, 4, 5) for s in range(6)]
    jobs += [(2, Aa, s, 300_000, 0.3) for Aa in (3, 4) for s in range(6)]
    return pool.map(e4_job, jobs)


# ---------------------------------------------------------------------------------------------- E5
def e5_job(args):
    c, seed, K = args
    g = lock_game(m=2, A=3, H=4, d=0.1, seed=seed)
    run = train(g, K, c=c, seed=5000 + seed)
    U, W = evaluate(run)
    cps = checkpoints(K)
    out = gap_curves(run, U, W, cps)
    on_track = (run.states[-10000:, -1] == 0).mean()
    return dict(c=c, seed=seed, K=cps, gap_up=out["gap_up"], cert=out["cert"], on_track=on_track,
                uniform=uniform_gap(g))


def E5(pool):
    return pool.map(e5_job, [(c, s, 1_000_000) for c in (0.0, 0.3, 1.0, 3.0, C_THEORY) for s in range(4)])


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"{name}.npy"), np.array(rows, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    names = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5"]
    with Pool(2) as pool:
        for name in names:
            t = time.time()
            rows = globals()[name](pool)
            save(name, rows)
            print(f"{name}: {len(rows)} runs in {time.time() - t:.0f}s", flush=True)
