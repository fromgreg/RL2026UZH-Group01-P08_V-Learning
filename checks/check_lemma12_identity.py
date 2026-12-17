"""Numerical check of the identity behind Lemma 12 (report, eq. l12-identity):

    H <theta - mu, l>  =  D_{mu x pi_{-j}}[f](s) - D_{theta x pi_{-j}}[f](s),
    with  l(a) = D_{a x pi_{-j}}[(H - f)/H](s),   f(s, a) = r_j(s, a) + sum_s' P(s'|s, a) V(s').

It holds when the joint policy at s is the PRODUCT of player j's strategy theta and the others' policies
(independent draws during training). We also show that it fails for a correlated joint policy with the same
marginals, which is why the report flags independence as an implicit hypothesis.
Run:  python checks/check_lemma12_identity.py"""
import numpy as np

rng = np.random.default_rng(0)


def product(pols, A):
    p = np.ones(1)
    for th in pols:                       # player l is digit l: joint index sum_l a_l A^l
        p = (th[:, None] * p[None, :]).reshape(-1)
    return p


def trial(m, A, H, j):
    J = A ** m
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A
    f = rng.uniform(0, H, size=J)                          # any f with values in [0, H]
    pols = [rng.dirichlet(np.ones(A)) for _ in range(m)]
    theta, mu = pols[j], rng.dirichlet(np.ones(A))
    others = [p if l != j else np.ones(A) for l, p in enumerate(pols)]
    w_others = product(others, A)                          # prod_{l != j} pi_l(a_l), j's digit free
    loss = np.array([(w_others * (H - f) / H)[digit[:, j] == a].sum() for a in range(A)])
    lhs = H * (theta - mu) @ loss
    D = lambda pj: (product([pj if l == j else p for l, p in enumerate(pols)], A) * f).sum()
    rhs = D(mu) - D(theta)
    # correlated joint policy: a fair coin picks one of two product policies, and every player sees it
    # (shared randomness). Player j's marginal is theta_c; the loss j's bandit observes for action a is the
    # conditional mean given a_j = a; the deviation keeps the others' joint law and replaces j by mu.
    pols2 = [rng.dirichlet(np.ones(A)) for _ in range(m)]
    joint_c = 0.5 * product(pols, A) + 0.5 * product(pols2, A)
    theta_c = 0.5 * pols[j] + 0.5 * pols2[j]
    cond = np.array([(joint_c * (H - f) / H)[digit[:, j] == a].sum() / theta_c[a] for a in range(A)])
    oth = lambda ps: product([np.ones(A) if l == j else p for l, p in enumerate(ps)], A)   # others' law
    others_c = 0.5 * oth(pols) + 0.5 * oth(pols2)
    dev_c = sum(mu[a] * (others_c * f)[digit[:, j] == a].sum() for a in range(A))
    gap_corr = abs(H * (theta_c - mu) @ cond - (dev_c - (joint_c * f).sum()))
    return abs(lhs - rhs), gap_corr


worst, corr = 0.0, []
for _ in range(2000):
    m, A, H = rng.integers(2, 5), rng.integers(2, 5), rng.integers(1, 8)
    e, ec = trial(m, A, H, rng.integers(m))
    worst, corr = max(worst, e), corr + [ec]
print(f"product joint policy:    max |LHS - RHS| over 2000 random instances = {worst:.1e}")
print(f"correlated joint policy: median |LHS - RHS| = {np.median(corr):.2e}, max = {np.max(corr):.2e}")
assert worst < 1e-10
