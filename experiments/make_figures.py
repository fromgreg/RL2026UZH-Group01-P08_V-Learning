"""Figures and summary numbers from results/*.npy (written by run_all.py).
Usage: python experiments/make_figures.py  -> figures/sim_main.pdf, figures/sim_learning_rate.pdf, results/summary.txt"""
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
C_THEORY = 10 * np.sqrt(2) + 1

# same colours as the report's learning-rate figure
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "lines.linewidth": 1.5})


def load(name):
    p = os.path.join(RES, f"{name}.npy")
    return list(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def band(ax, rows, key, color, label, ls="-"):
    K = rows[0]["K"]
    Y = np.array([r[key] for r in rows])
    ax.fill_between(K, Y.min(0), Y.max(0), color=color, alpha=0.14, lw=0)
    ax.plot(K, Y.mean(0), color=color, ls=ls, label=label)
    return K, Y


def slope(K, y, lo=1e4, hi=None):
    sel = (K >= lo) & (K <= (hi or K.max()))
    return np.polyfit(np.log(K[sel]), np.log(y[sel]), 1)[0]


lines = []
E1, E2, E3, E4, E5 = (load(n) for n in ("E1", "E2", "E3", "E4", "E5"))

fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.9))
# ------------------------------------------------------------------ (a) convergence
ax = axes[0, 0]
if E1:
    groups = defaultdict(list)
    for r in E1:
        groups[r["c"]].append(r)
    for (c, col, lab) in ((C_THEORY, ORANGE, rf"$c={C_THEORY:.1f}$ (theory)"), (0.3, BLUE, r"$c=0.3$")):
        rows = groups[c]
        K, Y = band(ax, rows, "gap_up", col, lab)
        sl = [slope(K, y) for y in Y]
        lo_up = [np.max(1 - r["gap_lo"] / r["gap_up"][np.searchsorted(r["K"], r["lo_K"])]) for r in rows]
        lines.append(f"E1 c={c:.2f}: gap at K=1e4,1e5,1e6 = "
                     + ", ".join(f"{Y.mean(0)[np.searchsorted(K, k)]:.3f}" for k in (1e4, 1e5, 1e6))
                     + f"; slope on [1e4,1e6] = {np.mean(sl):.2f} +- {np.std(sl):.2f} (10 games)"
                     + f"; max relative gap between upper and lower bound = {max(lo_up):.3f}")
        slope_late = [slope(K, y, lo=1e5) for y in Y]
        lines.append(f"    slope on [1e5,1e6] = {np.mean(slope_late):.2f} +- {np.std(slope_late):.2f}")
    uni = np.mean([r["uniform"] for r in E1])
    ax.axhline(uni, color=INK2, lw=0.8, ls=":")
    ax.text(12, uni * 1.12, "uniform random policy", color=INK2, fontsize=7)
    y_end = np.mean([r["gap_up"][-1] for r in groups[0.3]])
    Kr = np.array([3e4, 1e6])
    ax.plot(Kr, 0.75 * y_end * np.sqrt(1e6 / Kr), color=INK2, lw=0.8, ls="--")
    ax.text(2.5e4, 0.75 * y_end * 1.05, r"$\propto K^{-1/2}$", color=INK2, fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("episodes $K$"); ax.set_ylabel("CCE gap of $\\hat\\pi$")
    ax.set_title("(a) Random games ($m=2$): gap vs. episodes", loc="left")
    ax.legend(frameon=False, loc="lower left")

# ------------------------------------------------------------------ (b) bonus constant
ax = axes[0, 1]
if E2:
    groups = defaultdict(list)
    for r in E2:
        groups[r["c"]].append(r)
    cs = sorted(groups)
    xpos = {c: (c if c > 0 else 0.003) for c in cs}
    gap = [np.mean([r["gap_up"][-1] for r in groups[c]]) for c in cs]
    cert = [np.mean([r["cert"][-1] for r in groups[c]]) for c in cs]
    opt = [np.mean([r["opt_viol"] for r in groups[c]]) for c in cs]
    pes = [np.mean([r["pes_viol"] for r in groups[c]]) for c in cs]
    x = [xpos[c] for c in cs]
    ax.plot(x, gap, "o-", color=BLUE, ms=3.5, label="CCE gap")
    ax.plot(x, cert, "s-", color=ORANGE, ms=3.5, label=r"certificate $D_1/K$ (proof)")
    first_opt_ok = min(c for c, o in zip(cs, opt) if o == 0)
    ax.axvspan(0.002, np.sqrt(first_opt_ok * max(c for c, o in zip(cs, opt) if o > 0)), color=GRID, alpha=0.6, lw=0)
    ax.text(0.0042, 2e-3, "optimism\n(Lemma 13)\nfails", fontsize=6.5, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([xpos[c] for c in cs])
    ax.set_xticklabels(["0" if c == 0 else (f"{c:.1f}" if c > 10 else f"{c:g}") for c in cs], fontsize=6.5)
    ax.set_xlim(0.002, 25)
    ax.set_xlabel("bonus constant $c$"); ax.set_ylabel(r"value at $K=10^5$")
    ax.set_title("(b) Bonus size: performance vs. proof", loc="left")
    ax.legend(frameon=False, loc="lower right")
    for c, g_, ce, o, p in zip(cs, gap, cert, opt, pes):
        lines.append(f"E2 c={c:.3g}: gap={g_:.3f} cert={ce:.4f} optimism violated={100 * o:.1f}% "
                     f"pessimism violated={100 * p:.1f}% gap<=cert in "
                     f"{np.mean([r['gap_up'][-1] <= r['cert'][-1] for r in groups[c]]) * 100:.0f}% of games")

# ------------------------------------------------------------------ (c) hard exploration
ax = axes[1, 0]
if E5:
    groups = defaultdict(list)
    for r in E5:
        groups[r["c"]].append(r)
    for (c, col) in ((0.0, GREEN), (0.3, BLUE), (3.0, PURPLE), (C_THEORY, ORANGE)):
        if c in groups:
            lab = rf"$c={c:.1f}$ (theory)" if c == C_THEORY else rf"$c={c:g}$"
            band(ax, groups[c], "gap_up", col, lab)
    for c in sorted(groups):
        Y = np.array([r["gap_up"] for r in groups[c]])
        lines.append(f"E5 c={c:.3g}: gap at K=1e4,1e5,1e6 = "
                     + ", ".join(f"{Y.mean(0)[np.searchsorted(groups[c][0]['K'], k)]:.3f}" for k in (1e4, 1e5, 1e6))
                     + f"; on track at the end (last 1e4 episodes) = "
                     + f"{np.mean([r['on_track'] for r in groups[c]]):.2f}")
    uni = np.mean([r["uniform"] for r in E5])
    ax.axhline(uni, color=INK2, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("episodes $K$"); ax.set_ylabel("CCE gap of $\\hat\\pi$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0.1, 0.2, 0.3, 0.5, 0.7])
    ax.set_title("(c) Combination lock ($m=2$, $A=3$, $H=4$)", loc="left")
    ax.legend(frameon=False, loc="lower left", ncol=2)

# ------------------------------------------------------------------ (d) players vs actions
ax = axes[1, 1]
if E4:
    groups = defaultdict(list)
    for r in E4:
        groups[(r["m"], r["A"])].append(r)
    def at(rows, k):
        return np.array([r["gap_up"][np.searchsorted(r["K"], k)] for r in rows])
    for (keyset, col, lab, mk) in (([(m, 2) for m in (2, 3, 4, 5)], BLUE, "more players ($A=2$, $m=2$–$5$)", "o"),
                                   ([(2, a) for a in (2, 3, 4)], ORANGE, "more actions ($m=2$, $A=2$–$4$)", "s")):
        J = [a ** m for (m, a) in keyset]
        y = [at(groups[k], 300_000) for k in keyset]
        ax.errorbar(J, [v.mean() for v in y], yerr=[v.std() for v in y], color=col, marker=mk, ms=3.5,
                    capsize=2, label=lab)
        for k, v in zip(keyset, y):
            lines.append(f"E4 m={k[0]} A={k[1]} (joint actions {k[1] ** k[0]}): gap at K=3e5 = {v.mean():.3f} "
                         f"+- {v.std():.3f}; uniform-policy gap = {np.mean([r['uniform'] for r in groups[k]]):.3f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 9, 16, 32]); ax.set_xticklabels(["4", "8", "9", "16", "32"])
    ax.set_ylim(0, 0.22)
    ax.set_xlabel("number of joint actions $A^m$"); ax.set_ylabel(r"CCE gap at $K=3\cdot10^5$")
    ax.set_title("(d) Ring games: players vs. actions", loc="left")
    ax.legend(frameon=False, loc="upper left")

for ax in axes.flat:
    style(ax)
fig.tight_layout(h_pad=1.2, w_pad=1.0)
fig.savefig(os.path.join(FIG, "sim_main.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "sim_main.png"), dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ learning rate (appendix)
if E3:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    groups = defaultdict(list)
    for r in E3:
        groups[(r["lam_mult"], r["H"])].append(r)
    Hs = sorted({r["H"] for r in E3})
    spec = ((0, ORANGE, r"$1/t$ ($\lambda=0$)", "--"), (-1, GREEN, r"$\lambda=1$", ":"),
            (1, BLUE, r"$\lambda=H$ (paper)", "-"), (4, PURPLE, r"$\lambda=4H$ (optimism fails)", "-."))
    for (lm, col, lab, ls) in spec:
        g_ = [np.mean([r["gap_up"][-1] / r["uniform"] for r in groups[(lm, H)]]) for H in Hs]
        ce = [np.mean([r["cert"][-1] for r in groups[(lm, H)]]) for H in Hs]
        ov = [np.mean([r["opt_viol"] for r in groups[(lm, H)]]) for H in Hs]
        axes[0].plot(Hs, g_, color=col, ls=ls, marker="o", ms=3, label=lab)
        axes[1].plot(Hs, np.array(ce) / np.array(Hs), color=col, ls=ls, marker="o", ms=3, label=lab)
        for H, a, b, o in zip(Hs, g_, ce, ov):
            lines.append(f"E3 lambda={lab} H={H}: gap/uniform={a:.3f} cert={b:.3f} (cert/H={b / H:.3f}) "
                         f"optimism violated={100 * o:.1f}%")
    axes[0].set_ylabel("CCE gap / gap of uniform policy"); axes[0].set_title(r"(a) Gap at $K=10^5$", loc="left")
    axes[1].set_ylabel(r"certificate $D_1/(KH)$"); axes[1].set_title(r"(b) Proof's certificate at $K=10^5$", loc="left")
    for ax in axes:
        ax.set_xlabel("horizon $H$"); ax.set_xticks(Hs); style(ax)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(FIG, "sim_learning_rate.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "sim_learning_rate.png"), dpi=200, bbox_inches="tight")

open(os.path.join(RES, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
