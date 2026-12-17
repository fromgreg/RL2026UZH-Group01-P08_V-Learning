"""Exact evaluation of the output policy pi_hat of V-learning (Algorithm 3).

pi_hat is not Markov: at each step it samples a past visit i with probability alpha_t^i and continues
with the policies of episode k^i. Its value, and the value of a best response to it, depend on this hidden
index. We compute, by backward recursion over (h, s, k):

  U[h][j, s, k]  value for player j of pi_hat^k_h started at state s at step h (eqs. of Lemma 14's last step);
  W[h][j, s, k]  value of a best response of player j that also observes the past draws of the hidden
                 index (the right-hand side of step (v) of Lemma 13). W is an UPPER bound on the true
                 best-response value, so  gap_up = max_j mean_k (W - U)(s1)  upper-bounds the CCE gap.

Both depend on k only through the visit count t = N^k_h(s), and the weights satisfy
alpha_t^i = alpha_i Q_t / Q_i with Q_t = prod_{l=2}^t (1 - alpha_l); this gives all t in one cumulative sum.
At t = 0 (state not visited before, erratum R9) pi_hat plays uniformly and keeps the index k.
"""
import numpy as np


def _weights_cum(n, lam):
    """Return alpha[1..n] and logQ[1..n] for alpha_t = (lam+1)/(lam+t)."""
    t = np.arange(1, n + 1, dtype=np.float64)
    alpha = (lam + 1.0) / (lam + t)
    one_minus = 1.0 - alpha
    one_minus[0] = 1.0                       # Q_1 = 1 (empty product from l = 2)
    logQ = np.cumsum(np.log(np.where(one_minus > 0, one_minus, 1.0)))
    return alpha, logQ


def _weighted_running(alpha, logQ, x):
    """G[t-1] = sum_{i<=t} alpha_t^i x[i-1] for t = 1..n, along axis 0 of x."""
    shape = (-1,) + (1,) * (x.ndim - 1)
    # rescale by the largest exponent to avoid overflow: alpha_i / Q_i * Q_t
    scale = logQ[-1]
    coef = alpha * np.exp(scale - logQ)                     # alpha_i Q_n / Q_i  (<= 1-ish)
    cs = np.cumsum(coef.reshape(shape) * x, axis=0)
    return cs * np.exp(logQ - scale).reshape(shape)


def _joint_probs(theta, m, A):
    """theta [n, m, A] -> joint probabilities [n, J] with joint index sum_j a_j A^j."""
    n = theta.shape[0]
    p = np.ones((n, 1))
    for j in range(m):                       # player j is the j-th "digit": index = sum a_j A^j
        p = (theta[:, j, :][:, :, None] * p[:, None, :]).reshape(n, -1)
    return p


def _others_marginal(theta, j, m, A):
    """Probability of the joint action restricted to players != j, laid out on the full joint index with
    player j's digit free: returns [n, J] array w with w[n, a] = prod_{l != j} theta[n, l, a_l]."""
    th = theta.copy()
    th[:, j, :] = 1.0
    return _joint_probs(th, m, A)


def evaluate(run, cheat=True):
    g = run.game
    m, A, S, H, K, J = g.m, g.A, g.S, g.H, run.K, g.J
    states = run.states
    # N[h, s, k] = number of episodes k' < k with s^{k'}_h = s
    onehot = (states[:, :, None] == np.arange(S)[None, None, :]).astype(np.int64)   # [K, H, S]
    N = np.cumsum(onehot, axis=0) - onehot                                          # [K, H, S]
    alpha_all, logQ_all = _weights_cum(K, run.lam)
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A            # [J, m] own actions

    U_next = np.zeros((m, S, K))
    W_next = np.zeros((m, S, K))
    U_tabs, W_tabs = [None] * H, [None] * H
    for h in range(H - 1, -1, -1):
        U_h = np.zeros((m, S, K))
        W_h = np.zeros((m, S, K))
        R, P = run.game.R[h], run.game.P[h]                 # [S, J, m], [S, J, S]
        for s in range(S):
            visits = np.nonzero(states[:, h] == s)[0]       # episodes visiting s at step h, in order
            n = visits.size
            tk = N[:, h, s]                                 # visit count before each episode
            # ---- t = 0: uniform play, keep index k
            zero = np.nonzero(tk == 0)[0]
            if zero.size:
                cont_U = np.einsum("as,jsk->ajk", P[s], U_next[:, :, zero])        # [J, m, z]
                QU = R[s][:, :, None] + cont_U
                U_h[:, s, zero] = QU.mean(axis=0)
                if cheat:
                    cont_W = np.einsum("as,jsk->ajk", P[s], W_next[:, :, zero])
                    QW = R[s][:, :, None] + cont_W                                  # [J, m, z]
                    for j in range(m):
                        vals = np.stack([QW[digit[:, j] == b, j, :].mean(axis=0) for b in range(A)])
                        W_h[j, s, zero] = vals.max(axis=0)
            if n == 0:
                continue
            # ---- t >= 1: mixture over the first t visits with weights alpha_t^i
            alpha, logQ = alpha_all[:n], logQ_all[:n]
            th = run.theta[visits, h]                        # [n, m, A]
            pj = _joint_probs(th, m, A)                      # [n, J]
            cont_U = np.einsum("as,jsn->naj", P[s], U_next[:, :, visits])          # [n, J, m]
            g_i = np.einsum("na,naj->nj", pj, R[s][None] + cont_U)                 # [n, m]
            G = _weighted_running(alpha, logQ, g_i)                                # [n, m]
            sel = np.nonzero(tk >= 1)[0]
            U_h[:, s, sel] = G[tk[sel] - 1].T
            if cheat:
                cont_W = np.einsum("as,jsn->naj", P[s], W_next[:, :, visits])      # [n, J, m]
                for j in range(m):
                    w_others = _others_marginal(th, j, m, A)                       # [n, J]
                    q = np.stack([(w_others[:, digit[:, j] == b] *
                                   (R[s][digit[:, j] == b, j][None] + cont_W[:, digit[:, j] == b, j])
                                   ).sum(axis=1) for b in range(A)], axis=1)       # [n, A]
                    Qw = _weighted_running(alpha, logQ, q)                         # [n, A]
                    W_h[j, s, sel] = Qw[tk[sel] - 1].max(axis=1)
        U_tabs[h], W_tabs[h] = U_h, W_h
        U_next, W_next = U_h, W_h
    return U_tabs, W_tabs


def gap_curves(run, U, W, checkpoints):
    """CCE-gap upper bound and the proof's certificate D_1/K' for the policy built from the first K'
    episodes, for every K' in checkpoints. Also the value of pi_hat for each player."""
    U1, W1 = U[0][:, 0, :], W[0][:, 0, :]                    # [m, K] at s1
    cw, cu = np.cumsum(W1, axis=1), np.cumsum(U1, axis=1)
    cert = np.cumsum((run.V1 - run.Vl1).max(axis=1))
    out = {"K": np.asarray(checkpoints), "gap_up": [], "value": [], "cert": []}
    for Kp in checkpoints:
        out["gap_up"].append(((cw[:, Kp - 1] - cu[:, Kp - 1]) / Kp).max())
        out["value"].append(cu[:, Kp - 1] / Kp)
        out["cert"].append(cert[Kp - 1] / Kp)
    for key in ("gap_up", "cert"):
        out[key] = np.array(out[key])
    out["value"] = np.array(out["value"])
    return out


def event_violations(run, U, W, tol=1e-9):
    """Fraction of (k, j, h, s) where the optimism event V^k >= W (Lemma 13, as its proof establishes it,
    with the best response that sees the index) or the pessimism event Vl^k <= U (Lemma 14) fails.
    Needs a run trained with snap=True. Only pairs (h, s) visited at least once before episode k count."""
    g = run.game
    states = run.states
    onehot = (states[:, :, None] == np.arange(g.S)[None, None, :]).astype(np.int64)
    N = np.cumsum(onehot, axis=0) - onehot                                          # [K, H, S]
    vis = (N >= 1)                                                                 # [K, H, S]
    Wt = np.stack(W, axis=2).transpose(3, 0, 2, 1)                                 # [K, m, H, S]
    Ut = np.stack(U, axis=2).transpose(3, 0, 2, 1)
    opt_fail = (run.Vsnap < Wt - tol) & vis[:, None]
    pes_fail = (run.Vlsnap > Ut + tol) & vis[:, None]
    denom = vis[:, None].repeat(g.m, axis=1).sum()
    return opt_fail.sum() / denom, pes_fail.sum() / denom


def uniform_gap(game):
    """CCE gap of the uniform joint policy (exact: it is Markov, so a best response is computed by DP)."""
    m, A, S, H = game.m, game.A, game.S, game.H
    J = game.J
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A
    Vu = np.zeros((m, S))
    Vb = np.zeros((m, S))
    for h in range(H - 1, -1, -1):
        R, P = game.R[h], game.P[h]
        Qu = R + np.einsum("sat,jt->saj", P, Vu)               # [S, J, m]
        Qb = R + np.einsum("sat,jt->saj", P, Vb)
        Vu_new = Qu.mean(axis=1).T
        Vb_new = np.zeros((m, S))
        for j in range(m):
            Vb_new[j] = np.max(np.stack([Qb[:, digit[:, j] == b, j].mean(axis=1) for b in range(A)]), axis=0)
        Vu, Vb = Vu_new, Vb_new
    return float((Vb[:, 0] - Vu[:, 0]).max())


def deviation_value(run, j, mu):
    """Exact value for player j of the deviation in which j plays the deterministic Markov policy mu[h, s]
    while the other players follow pi_hat (still sharing the index draws). Returns [K] values at s1, one per
    starting index k. Any mu gives a valid LOWER bound on the best-response value."""
    g = run.game
    m, A, S, H, K, J = g.m, g.A, g.S, g.H, run.K, g.J
    states = run.states
    onehot = (states[:, :, None] == np.arange(S)[None, None, :]).astype(np.int64)
    N = np.cumsum(onehot, axis=0) - onehot
    alpha_all, logQ_all = _weights_cum(K, run.lam)
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A
    X_next = np.zeros((S, K))
    for h in range(H - 1, -1, -1):
        X = np.zeros((S, K))
        R, P = g.R[h][:, :, j], g.P[h]
        for s in range(S):
            cols = digit[:, j] == mu[h, s]
            tk = N[:, h, s]
            zero = np.nonzero(tk == 0)[0]
            if zero.size:
                X[s, zero] = (R[s, cols][:, None] + P[s, cols] @ X_next[:, zero]).mean(axis=0)
            visits = np.nonzero(states[:, h] == s)[0]
            n = visits.size
            if n == 0:
                continue
            w_others = _others_marginal(run.theta[visits, h], j, m, A)[:, cols]        # [n, J_j]
            q = (w_others * (R[s, cols][None] + (P[s, cols] @ X_next[:, visits]).T)).sum(axis=1)
            G = _weighted_running(alpha_all[:n], logQ_all[:n], q)
            sel = np.nonzero(tk >= 1)[0]
            X[s, sel] = G[tk[sel] - 1]
        X_next = X
    return X_next[0]


def markov_lower_bound(run, U, checkpoints, sweeps=3):
    """Lower bound on the CCE gap: for each player, coordinate ascent over deterministic Markov deviations
    (start: best response to the visit-averaged policy), keeping the best value at every checkpoint among
    all deviations evaluated. Returns gap_lo for each checkpoint (max over players)."""
    g = run.game
    m, A, S, H = g.m, g.A, g.S, g.H
    cps = np.asarray(checkpoints)
    U1 = U[0][:, 0, :]
    best = np.full((m, len(cps)), -np.inf)
    for j in range(m):
        cu = np.cumsum(U1[j])[cps - 1] / cps

        def score(mu):
            x = np.cumsum(deviation_value(run, j, mu))[cps - 1] / cps - cu
            best[j] = np.maximum(best[j], x)
            return x[-1]

        # start: deterministic best response to the visit-averaged product policy (Markov DP)
        avg = np.zeros((H, S, m, A))
        for h in range(H):
            for s in range(S):
                v = run.states[:, h] == s
                avg[h, s] = run.theta[v, h].mean(axis=0) if v.any() else 1.0 / A
        digit = (np.arange(g.J)[:, None] // (A ** np.arange(m))[None, :]) % A
        mu = np.zeros((H, S), dtype=int)
        Vn = np.zeros(S)
        for h in range(H - 1, -1, -1):
            Vh = np.zeros(S)
            for s in range(S):
                w = _others_marginal(avg[h, s][None], j, m, A)[0]
                qb = [(w[digit[:, j] == b] * (g.R[h][s, digit[:, j] == b, j] + g.P[h][s, digit[:, j] == b] @ Vn)).sum()
                      for b in range(A)]
                mu[h, s] = int(np.argmax(qb)); Vh[s] = max(qb)
            Vn = Vh
        cur = score(mu)
        for _ in range(sweeps):
            improved = False
            for h in range(H):
                for s in range(S):
                    for b in range(A):
                        if b == mu[h, s]:
                            continue
                        cand = mu.copy(); cand[h, s] = b
                        v = score(cand)
                        if v > cur + 1e-12:
                            mu, cur, improved = cand, v, True
            if not improved:
                break
    return best.max(axis=0)
