"""Random Markov games and decentralized V-learning training (C core, see _core.c)."""
import ctypes
import os
import subprocess
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC, _LIB = os.path.join(_HERE, "_core.c"), os.path.join(_HERE, "_core.so")


def _load():
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _LIB, _SRC, "-lm"],
                       check=True)
    lib = ctypes.CDLL(_LIB)
    D, I = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
    lib.train.argtypes = [ctypes.c_int] * 5 + [D, D, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                               ctypes.c_uint64, ctypes.c_int, I, D, D, D, D, D]
    lib.train.restype = None
    return lib


_lib = None


@dataclass
class Game:
    """Tabular episodic general-sum Markov game with m players, A actions each, fixed start state 0.
    P[h, s, joint, s'] transition probabilities, R[h, s, joint, j] rewards in [0, 1].
    The joint action index is sum_j a_j * A**j."""
    m: int
    A: int
    S: int
    H: int
    P: np.ndarray
    R: np.ndarray

    @property
    def J(self):
        return self.A ** self.m


def random_game(m, A, S, H, seed):
    """Rewards i.i.d. uniform on [0, 1] for every player, step, state and joint action;
    transitions i.i.d. Dirichlet(1, ..., 1). The game is general-sum (neither cooperative nor zero-sum)."""
    rng = np.random.default_rng(seed)
    J = A ** m
    P = rng.dirichlet(np.ones(S), size=(H, S, J))
    R = rng.uniform(0.0, 1.0, size=(H, S, J, m))
    return Game(m, A, S, H, np.ascontiguousarray(P), np.ascontiguousarray(R))


@dataclass
class Run:
    game: Game
    K: int
    lam: float
    c: float
    iota: float
    states: np.ndarray       # [K, H]
    theta: np.ndarray        # [K, H, m, A]  strategy used at step h of episode k
    V1: np.ndarray           # [K, m]        V_{j,1}(s1) at the beginning of episode k
    Vl1: np.ndarray          # [K, m]        pessimistic estimate at s1
    Vsnap: np.ndarray = None   # [K, m, H, S] (optional)
    Vlsnap: np.ndarray = None


def train(game, K, c, lam=None, delta=0.1, seed=0, snap=False):
    """Run V-learning with FTRL for K episodes. Bonus beta_t = c sqrt(H^3 A iota / t) with
    iota = log(m H S A K / delta) (Theorem 6); learning rate (lam + 1)/(lam + t), lam = H by default."""
    global _lib
    if _lib is None:
        _lib = _load()
    g = game
    lam = float(g.H if lam is None else lam)
    iota = float(np.log(g.m * g.H * g.S * g.A * K / delta))
    states = np.zeros((K, g.H), dtype=np.int32)
    theta = np.zeros((K, g.H, g.m, g.A))
    V1, Vl1 = np.zeros((K, g.m)), np.zeros((K, g.m))
    if snap:
        Vs, Vls = np.zeros((K, g.m, g.H, g.S)), np.zeros((K, g.m, g.H, g.S))
    else:
        Vs, Vls = np.zeros(1), np.zeros(1)
    _lib.train(g.m, g.A, g.S, g.H, K, g.P, g.R, lam, float(c), iota, np.uint64(seed), int(snap),
               states, theta, Vs, Vls, V1, Vl1)
    return Run(g, K, lam, c, iota, states, theta, V1, Vl1, Vs if snap else None, Vls if snap else None)


def ring_game(m, A, S, H, seed):
    """Like random_game, but player j's reward depends only on its own action and that of player j+1 (mod m):
    r_{j,h}(s, a) = u_{j,h}(s, a_j, a_{j+1}) with u i.i.d. uniform on [0, 1]. Unlike fully random rewards,
    a single player's influence on its own reward does not fade as m grows, so games with different m are
    comparably hard. Transitions are Dirichlet(1) over the full joint action, as in random_game."""
    rng = np.random.default_rng(seed)
    J = A ** m
    P = rng.dirichlet(np.ones(S), size=(H, S, J))
    u = rng.uniform(0.0, 1.0, size=(H, S, m, A, A))
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A          # [J, m]
    R = np.empty((H, S, J, m))
    for j in range(m):
        R[:, :, :, j] = u[:, :, j, digit[:, j], digit[:, (j + 1) % m]]
    return Game(m, A, S, H, np.ascontiguousarray(P), np.ascontiguousarray(R))


def lock_game(m=2, A=4, H=5, d=0.1, seed=0):
    """Hard-exploration game ("combination lock"). State 0 = on track, state 1 = off track (absorbing).
    At each step on track, every player j has a secret code action c_{j,h}; the game stays on track if at least
    one player plays its code, otherwise it falls off track for good. Staying on track until the last step pays
    1 to every player at that step; every step off track pays a small distractor reward d to every player.
    Under uniform play the chance to stay on track for H steps is (1 - (1-1/A)^m)^(H-1)."""
    rng = np.random.default_rng(seed)
    S, J = 2, A ** m
    code = rng.integers(A, size=(H, m))
    digit = (np.arange(J)[:, None] // (A ** np.arange(m))[None, :]) % A
    P = np.zeros((H, S, J, S))
    R = np.zeros((H, S, J, m))
    for h in range(H):
        hit = (digit == code[h][None, :]).any(axis=1)
        P[h, 0, hit, 0] = 1.0
        P[h, 0, ~hit, 1] = 1.0
        P[h, 1, :, 1] = 1.0
        R[h, 1] = d
        if h == H - 1:
            R[h, 0, hit] = 1.0
    return Game(m, A, S, H, np.ascontiguousarray(P), np.ascontiguousarray(R))
