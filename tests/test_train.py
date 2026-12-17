"""Checks the C training core against a direct Python transcription of Algorithm 1 + Algorithm 5,
with FTRL in its ORIGINAL form theta_{t+1}(b) ∝ exp(-(eta_t / w_t) sum_i w_i lhat_i(b)), where
w_i = alpha_i / prod_{l=2}^i (1 - alpha_l) (the C code uses the equivalent running average).
The same splitmix64 generator is replayed, so both must produce identical trajectories.
Run:  python -m tests.test_train"""
import sys

import numpy as np

sys.path.insert(0, ".")
from vlearning.train import random_game, train          # noqa: E402

M64 = (1 << 64) - 1


class SplitMix:
    def __init__(self, seed):
        self.s = seed & M64

    def unif(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        z ^= z >> 31
        return (z >> 11) * (1.0 / 9007199254740992.0)

    def sample(self, p):
        u, c = self.unif(), 0.0
        for i in range(len(p) - 1):
            c += p[i]
            if u < c:
                return i
        return len(p) - 1


def reference(g, K, c, lam, iota, seed):
    m, A, S, H = g.m, g.A, g.S, g.H
    rng = SplitMix(seed)
    N = np.zeros((m, H, S), dtype=int)
    Vt = np.array([[[H - h] * S for h in range(H)] for _ in range(m)], dtype=float)
    V = np.zeros((m, H + 1, S)); V[:, :H] = Vt
    hist = {}                                   # (j,h,s) -> list of lhat vectors
    theta = np.full((m, H, S, A), 1.0 / A)
    th_used, V1 = np.zeros((K, H, m, A)), np.zeros((K, m))
    alpha = lambda t: (lam + 1) / (lam + t)
    w = lambda t: alpha(t) / np.prod([1 - alpha(l) for l in range(2, t + 1)]) if t > 1 else alpha(1)
    for k in range(K):
        V1[k] = V[:, 0, 0]
        s = 0
        for h in range(H):
            a = []
            for j in range(m):
                th_used[k, h, j] = theta[j, h, s]
                a.append(rng.sample(theta[j, h, s]))
            ja = sum(a[j] * A ** j for j in range(m))
            s2 = rng.sample(g.P[h, s, ja])
            for j in range(m):
                N[j, h, s] += 1
                t = N[j, h, s]
                r = g.R[h, s, ja, j]
                beta = c * np.sqrt(H ** 3 * A * iota / t)
                Vt[j, h, s] = (1 - alpha(t)) * Vt[j, h, s] + alpha(t) * (r + V[j, h + 1, s2] + beta)
                V[j, h, s] = min(H - h, Vt[j, h, s])
                loss = (H - r - V[j, h + 1, s2]) / H
                eta = np.sqrt(H * np.log(A) / (A * t))
                lh = np.zeros(A)
                lh[a[j]] = loss / (theta[j, h, s, a[j]] + eta)
                hist.setdefault((j, h, s), []).append(lh)
                tot = sum(w(i + 1) * x for i, x in enumerate(hist[(j, h, s)]))
                z = -(eta / w(t)) * tot
                z = np.exp(z - z.max())
                theta[j, h, s] = z / z.sum()
            s = s2
    return th_used, V1


def main():
    for (m, A, S, H, K, lam, c) in [(2, 2, 3, 3, 60, 3, 0.2), (3, 3, 2, 2, 50, 0, 0.05), (2, 2, 2, 4, 40, 8, 1.0)]:
        g = random_game(m, A, S, H, seed=11)
        run = train(g, K, c=c, lam=lam, seed=12345)
        th, V1 = reference(g, K, c, lam, run.iota, 12345)
        e1, e2 = np.abs(th - run.theta).max(), np.abs(V1 - run.V1).max()
        print(f"m={m} A={A} S={S} H={H} K={K} lam={lam} c={c}: max|theta diff|={e1:.1e}  max|V1 diff|={e2:.1e}")
        assert e1 < 1e-9 and e2 < 1e-9
    print("training core matches the reference implementation")


if __name__ == "__main__":
    main()
