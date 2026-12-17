"""Figures for the README (static PNG). Colours: blue = grouped CV on the main session,
orange = photos from other setups; a single-hue blue ramp for confusion matrices."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def cv_vs_other(rows, out):
    """rows: list of (label, cv_mean, cv_std, other_acc). Bars: accuracy in grouped CV vs on other setups."""
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    b1 = ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, yerr=[r[2] for r in rows], color=BLUE,
                error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3}, label="Grouped CV, main session (mean ± std)")
    b2 = ax.bar(x + w / 2 + 0.01, [r[3] for r in rows], w, color=ORANGE, label="Other setups (test only)")
    for bars, vals in ((b1, [r[1] for r in rows]), (b2, [r[3] for r in rows])):
        for b, v in zip(bars, vals):
            inside = v >= 0.10  # short bars get their label above the bar, in text ink
            ax.text(b.get_x() + b.get_width() / 2, 0.015 if inside else max(v, 1 / 13) + 0.012, f"{v:.0%}", ha="center",
                    va="bottom", color="#ffffff" if inside else INK, fontsize=9, fontweight="bold")
    ax.set_xticks(x, labels, color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Accuracy", color=INK2)
    ax.axhline(1 / 13, color=INK2, linewidth=1, linestyle=(0, (3, 3)), label="Chance (1 in 13)")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK2, ncols=3, bbox_to_anchor=(0, 1.12))
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def confusion(cm, classes, out, title):
    """Row-normalised confusion matrix (each row = one true variety, sums to 100%)."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=150)
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=50, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(classes)), classes, fontsize=8, color=INK)
    ax.set_xlabel("Predicted variety", color=INK2)
    ax.set_ylabel("True variety", color=INK2)
    ax.set_title(title, color=INK, fontsize=10, loc="left", wrap=True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
