"""Figure: why the learning rate alpha_t = (H+1)/(H+t)? (two properties, three learning rates)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H, T, I0 = 5, 10_000, 10
t = np.arange(1, T + 1)
rates = [
    (r"$\alpha_t=\frac{H+1}{H+t}$  (V-learning)", (H + 1) / (H + t), "#2a78d6", "-"),
    (r"$\alpha_t=1/t$  (plain average)", 1 / t, "#eb6834", "--"),
    (r"$\alpha_t=0.1$ for $t\geq2$  (constant)", np.r_[1.0, np.full(T - 1, 0.1)], "#1baf7a", ":"),
]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG)

for name, a, col, ls in rates:
    S, s = np.empty(T), 0.0                      # S[t-1] = sum_i (alpha_t^i)^2
    for k in range(T):
        s = (1 - a[k]) ** 2 * s + a[k] ** 2
        S[k] = s
    w = a[I0 - 1] * np.r_[1.0, np.cumprod(1 - a[I0:])]   # alpha_t^{I0}, t = I0..T
    axes[0].plot(t, 1 / S, color=col, ls=ls, lw=2, label=name)
    axes[1].plot(t[I0 - 1:], np.cumsum(w), color=col, ls=ls, lw=2, label=name)

ax = axes[0]
ax.set_xscale("log"); ax.set_yscale("log")
ax.plot(t, t / (2 * H), color=INK2, lw=1, ls=(0, (1, 2)))
ax.text(1.5e3, 1.5e3 / (2 * H) * 0.45, r"guaranteed $\geq t/2H$ (Property 2)", color=INK2, fontsize=9.5)
ax.set_title("(a) Effective number of samples averaged\n"
             r"$1/\sum_i (\alpha_t^i)^2$ — must grow with $t$ (concentration)", loc="left", fontsize=11.5)
ax.set_xlabel("number of visits $t$")

ax = axes[1]
ax.set_xscale("log")
ax.axhline(1 + 1 / H, color=INK2, lw=1, ls=(0, (1, 2)))
ax.text(12, 1 + 1 / H + 0.25, r"$1+1/H$ (Property 3)", color=INK2, fontsize=9.5)
ax.set_title("(b) Total weight one sample receives over the run\n"
             rf"$\sum_{{t={I0}}}^{{T}}\alpha_t^{{{I0}}}$ ({I0}th sample) — must stay bounded (error propagation)",
             loc="left", fontsize=11.5)
ax.set_xlabel("number of visits $T$")

for ax in axes:
    ax.set_facecolor(BG); ax.grid(True, color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].legend(frameon=False, loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "figures/learning_rate_figure.png", dpi=220,
            bbox_inches="tight", facecolor=BG)
