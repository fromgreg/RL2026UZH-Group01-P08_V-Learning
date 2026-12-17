"""Numerical sanity check of Lemmas 10 and 11 of Jin et al. (2021), V-learning.

Checks, for alpha_t = (H+1)/(H+t):
  - normalization  sum_{i=0}^t alpha_t^i = 1  and  alpha_t^0 = 0 for t >= 1
  - Property 1     t^-p <= sum_i alpha_t^i / i^p <= 2 t^-p   for p in {1/2, 1}
  - Property 2     max_i alpha_t^i <= 2H/t  and  sum_i (alpha_t^i)^2 <= 2H/t
  - Property 3     sum_{t=i}^T alpha_t^i <= 1 + 1/H, and -> 1 + 1/H
  - the closed form / telescoping identity  alpha_t^i = (1+1/H)(b_t - b_{t+1})
  - Lemma 11       iterating the update == the unrolled weighted sum
"""
import numpy as np
from math import isclose


def weight_matrix(alpha, T):
    """W[t, i] = alpha_t^i for 0 <= i <= t <= T, via alpha_t^i = (1 - alpha_t) alpha_{t-1}^i."""
    W = np.zeros((T + 1, T + 1))
    W[0, 0] = 1.0
    for t in range(1, T + 1):
        W[t, :t] = (1 - alpha[t]) * W[t - 1, :t]
        W[t, t] = alpha[t]
    return W


def main():
    T, eps, ok = 4000, 1e-12, True
    for H in [1, 2, 3, 5, 10, 20]:
        alpha = np.r_[0.0, (H + 1) / (H + np.arange(1, T + 1))]
        W = weight_matrix(alpha, T)
        for t in range(1, T + 1):
            a, i = W[t, 1:t + 1], np.arange(1, t + 1)
            checks = [isclose(W[t, 0] + a.sum(), 1.0), W[t, 0] == 0.0]
            for p in (0.5, 1.0):
                s = (a / i**p).sum()
                checks.append(t**-p - eps <= s <= 2 * t**-p + eps)
            checks += [a.max() <= 2 * H / t + eps, (a**2).sum() <= 2 * H / t + eps]
            checks.append(all(W[t:, i0].sum() <= 1 + 1 / H + eps for i0 in (1, t)) if t in (1, 10, 100) else True)
            if not all(checks):
                ok = False
                print(f"FAIL  H={H} t={t} {checks}")
                break
        sums = ", ".join(f"{W[i0:, i0].sum():.4f}" for i0 in (1, 5, 50))
        print(f"H={H:2d}: sum_(t=i..{T}) alpha_t^i for i=1,5,50 = {sums}   (1+1/H = {1 + 1/H:.4f})")
    print("Normalization and Properties 1-2 hold for all t <=", T, ":", ok)

    H, i0, n = 4, 3, 80
    alpha = np.r_[0.0, (H + 1) / (H + np.arange(1, n + 1))]
    W = weight_matrix(alpha, n)
    b = lambda t: np.prod([j / (j + H) for j in range(i0, t)])
    err = max(abs(W[t, i0] - (1 + 1 / H) * (b(t) - b(t + 1))) for t in range(i0, n))
    print(f"Telescoping identity, max abs error: {err:.1e}")

    rng = np.random.default_rng(0)
    H, h, n = 5, 2, 30
    alpha = np.r_[0.0, (H + 1) / (H + np.arange(1, n + 1))]
    W = weight_matrix(alpha, n)
    targets = rng.uniform(0, H, n)
    v = H - h + 1
    for t in range(1, n + 1):
        v = (1 - alpha[t]) * v + alpha[t] * targets[t - 1]
    print(f"Lemma 11, |iterated - unrolled|: {abs(v - (W[n, 0] * (H - h + 1) + W[n, 1:] @ targets)):.1e}")


if __name__ == "__main__":
    main()


def tightness(T=4000, Hs=(1, 2, 3, 5, 10, 20)):
    """Largest observed value (over t <= T) of each Lemma 10 quantity, rescaled by its bound,
    next to its asymptotic limit as t -> infinity (Section 5.3, Table: tightness)."""
    print(" H | sqrt(t)*S_1/2  lim | t*S_1  lim | t*max/H  lim | t*sum sq/H  lim")
    for H in Hs:
        alpha = np.r_[0.0, (H + 1) / (H + np.arange(1, T + 1))]
        W = weight_matrix(alpha, T)
        r = np.zeros(4)
        for t in range(1, T + 1):
            a, i = W[t, 1:t + 1], np.arange(1, t + 1)
            r = np.maximum(r, [np.sqrt(t) * (a / np.sqrt(i)).sum(), t * (a / i).sum(),
                               t * a.max() / H, t * (a ** 2).sum() / H])
        lim = [(2 * H + 2) / (2 * H + 1), (H + 1) / H, (H + 1) / H, (H + 1) ** 2 / (H * (2 * H + 1))]
        print(f"{H:2d} | " + " | ".join(f"{x:.3f} {l:.3f}" for x, l in zip(r, lim)))


if __name__ == "__main__":
    tightness()


def general_lambda(T=4000, lams=(1, 2, 7, 25)):
    """Appendix A.5: for alpha_t = (lam+1)/(lam+t), the proofs of Lemma 10 hold with H replaced by lam:
    sum_i (alpha_t^i)^2 <= 2 lam / t, max_i alpha_t^i <= 2 lam / t, sum_{t>=i} alpha_t^i <= 1 + 1/lam,
    and t^-p <= sum_i alpha_t^i / i^p <= 2 t^-p for p in {1/2, 1}."""
    eps, ok = 1e-12, True
    for lam in lams:
        alpha = np.r_[0.0, (lam + 1) / (lam + np.arange(1, T + 1))]
        W = weight_matrix(alpha, T)
        for t in range(1, T + 1):
            a, i = W[t, 1:t + 1], np.arange(1, t + 1)
            c = [a.max() <= 2 * lam / t + eps, (a ** 2).sum() <= 2 * lam / t + eps]
            c += [t ** -p - eps <= (a / i ** p).sum() <= 2 * t ** -p + eps for p in (0.5, 1.0)]
            if not all(c):
                ok = False
                print(f"FAIL lam={lam} t={t} {c}")
                break
        col = max(W[i0:, i0].sum() for i0 in (1, 5, 50))
        ok &= col <= 1 + 1 / lam + eps
        print(f"lam={lam:2d}: max_i sum_t alpha_t^i = {col:.4f} (1+1/lam = {1 + 1 / lam:.4f})")
    print("General learning rate (lam in", lams, "): all bounds hold:", ok)


if __name__ == "__main__":
    general_lambda()
