"""Checks the vectorised evaluator against two independent implementations on tiny games:
  1. a plain recursive implementation of the definitions (loops, explicit weights alpha_t^i),
  2. Monte Carlo simulation of Algorithm 3 (the output policy, with players sharing the index draws).
Run:  python -m tests.test_evaluate"""
import itertools
import sys
from functools import lru_cache

import numpy as np

sys.path.insert(0, ".")
from vlearning.train import random_game, train          # noqa: E402
from vlearning.evaluate import evaluate                  # noqa: E402


def explicit_weights(t, lam):
    a = [(lam + 1) / (lam + i) for i in range(1, t + 1)]
    w = []
    for i in range(1, t + 1):
        x = a[i - 1]
        for l in range(i + 1, t + 1):
            x *= 1 - a[l - 1]
        w.append(x)
    return np.array(w)


def naive(run):
    g = run.game
    m, A, S, H, K = g.m, g.A, g.S, g.H, run.K
    acts = list(itertools.product(range(A), repeat=m))     # tuple (a_0, ..., a_{m-1})
    jidx = [sum(a[j] * A ** j for j in range(m)) for a in acts]
    visits = {(h, s): [k for k in range(K) if run.states[k, h] == s] for h in range(H) for s in range(S)}

    def count(h, s, k):
        return sum(1 for kk in visits[(h, s)] if kk < k)

    @lru_cache(maxsize=None)
    def U(h, s, k):           # vector over players
        if h == H:
            return np.zeros(m)
        t = count(h, s, k)
        if t == 0:
            pol, conts = [np.full((m, A), 1 / A)], [k]
            wts = [1.0]
        else:
            vs = visits[(h, s)][:t]
            pol = [run.theta[kk, h] for kk in vs]
            conts = vs
            wts = explicit_weights(t, run.lam)
        tot = np.zeros(m)
        for w, th, kc in zip(wts, pol, conts):
            for a, ja in zip(acts, jidx):
                p = np.prod([th[j, a[j]] for j in range(m)])
                cont = sum(g.P[h, s, ja, s2] * U(h + 1, s2, kc) for s2 in range(S))
                tot += w * p * (g.R[h, s, ja] + cont)
        return tot

    @lru_cache(maxsize=None)
    def Wf(j, h, s, k):
        if h == H:
            return 0.0
        t = count(h, s, k)
        if t == 0:
            pol, conts, wts = [np.full((m, A), 1 / A)], [k], [1.0]
        else:
            vs = visits[(h, s)][:t]
            pol, conts, wts = [run.theta[kk, h] for kk in vs], vs, explicit_weights(t, run.lam)
        best = -np.inf
        for b in range(A):
            tot = 0.0
            for w, th, kc in zip(wts, pol, conts):
                for a, ja in zip(acts, jidx):
                    if a[j] != b:
                        continue
                    p = np.prod([th[l, a[l]] for l in range(m) if l != j])
                    cont = sum(g.P[h, s, ja, s2] * Wf(j, h + 1, s2, kc) for s2 in range(S))
                    tot += w * p * (g.R[h, s, ja, j] + cont)
            best = max(best, tot)
        return best

    U1 = np.array([U(0, 0, k) for k in range(K)]).T
    W1 = np.array([[Wf(j, 0, 0, k) for k in range(K)] for j in range(m)])
    Uall = {(h, s, k): U(h, s, k) for h in range(H) for s in range(S) for k in range(K)}
    return U1, W1, Uall


def monte_carlo(run, n, rng):
    """Algorithm 3: k ~ U[K]; at step h, t = N^k_h(s); draw i w.p. alpha_t^i, k <- k^i, play pi^{k}_h."""
    g = run.game
    m, A, S, H, K = g.m, g.A, g.S, g.H, run.K
    visits = {(h, s): [k for k in range(K) if run.states[k, h] == s] for h in range(H) for s in range(S)}
    ret = np.zeros(m)
    for _ in range(n):
        k, s = rng.integers(K), 0
        for h in range(H):
            t = sum(1 for kk in visits[(h, s)] if kk < k)
            if t == 0:
                th = np.full((m, A), 1 / A)
            else:
                i = rng.choice(t, p=explicit_weights(t, run.lam))
                k = visits[(h, s)][i]
                th = run.theta[k, h]
            a = [rng.choice(A, p=th[j]) for j in range(m)]
            ja = sum(a[j] * A ** j for j in range(m))
            ret += g.R[h, s, ja]
            s = rng.choice(S, p=g.P[h, s, ja])
    return ret / n


def main():
    rng = np.random.default_rng(0)
    for (m, A, S, H, K, lam, c) in [(2, 2, 2, 3, 40, 3, 0.1), (3, 2, 3, 2, 30, 2, 0.05), (2, 3, 2, 3, 30, 0, 0.1)]:
        g = random_game(m, A, S, H, seed=K + m)
        run = train(g, K, c=c, lam=lam, seed=7)
        U, W = evaluate(run)
        U1n, W1n, Uall = naive(run)
        err_u = np.abs(U[0][:, 0, :] - U1n).max()
        err_w = np.abs(W[0][:, 0, :] - W1n).max()
        err_all = max(np.abs(U[h][:, s, k] - Uall[(h, s, k)]).max()
                      for h in range(H) for s in range(S) for k in range(K))
        mc = monte_carlo(run, 40000, rng)
        exact = U[0][:, 0, :].mean(axis=1)
        print(f"m={m} A={A} S={S} H={H} K={K} lam={lam}: |U-naive|={err_u:.1e} (all h,s,k {err_all:.1e}) "
              f"|W-naive|={err_w:.1e}  value exact={np.round(exact, 4)} MC={np.round(mc, 4)}")
        assert err_u < 1e-10 and err_w < 1e-10 and err_all < 1e-10
        assert np.all(np.abs(mc - exact) < 4 * H / np.sqrt(40000))
        assert np.all(W[0][:, 0, :] >= U[0][:, 0, :] - 1e-12)
    print("all evaluator checks passed")


def test_lower_bound():
    """The lower bound (best Markov deviation found) never exceeds the upper bound (cheating deviator)."""
    from vlearning.evaluate import markov_lower_bound, gap_curves
    for seed in range(3):
        g = random_game(2, 2, 3, 3, seed)
        run = train(g, 3000, c=0.1, seed=seed)
        U, W = evaluate(run)
        cps = [100, 1000, 3000]
        lo = markov_lower_bound(run, U, cps)
        up = gap_curves(run, U, W, cps)["gap_up"]
        print("lower", np.round(lo, 4), "upper", np.round(up, 4))
        assert np.all(lo <= up + 1e-12)
    print("sandwich holds")


def test_deviation_value():
    """deviation_value (vectorised) against a plain recursion for a fixed Markov deviation."""
    from vlearning.evaluate import deviation_value
    g = random_game(2, 2, 2, 3, 5)
    run = train(g, 40, c=0.1, lam=3, seed=3)
    m, A, S, H, K = 2, 2, 2, 3, 40
    vis = {(h, s): [k for k in range(K) if run.states[k, h] == s] for h in range(H) for s in range(S)}
    mu, j = np.array([[1, 0], [0, 1], [1, 1]]), 1

    @lru_cache(maxsize=None)
    def X(h, s, k):
        if h == H:
            return 0.0
        t = sum(1 for kk in vis[(h, s)] if kk < k)
        if t == 0:
            pol, conts, w = [np.full((m, A), 1 / A)], [k], [1.0]
        else:
            v = vis[(h, s)][:t]
            pol, conts, w = [run.theta[kk, h] for kk in v], v, explicit_weights(t, run.lam)
        tot = 0.0
        for ww, th, kc in zip(w, pol, conts):
            for a in itertools.product(range(A), repeat=m):
                if a[j] != mu[h, s]:
                    continue
                ja = sum(a[l] * A ** l for l in range(m))
                p = np.prod([th[l, a[l]] for l in range(m) if l != j])
                tot += ww * p * (g.R[h, s, ja, j] + sum(g.P[h, s, ja, s2] * X(h + 1, s2, kc) for s2 in range(S)))
        return tot

    err = np.abs(np.array([X(0, 0, k) for k in range(K)]) - deviation_value(run, j, mu)).max()
    print(f"deviation value vs plain recursion: {err:.1e}")
    assert err < 1e-10


if __name__ == "__main__":
    main()
    test_deviation_value()
    test_lower_bound()
