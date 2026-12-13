"""Графики для отчёта. Все величины вычисляются в experiments.py и spline.py."""

from matplotlib.figure import Figure
import numpy as np

from data import GRID, LAM, DELTA, sample, truth
from spline import fit


OLS, HUBER, BAD, INK = "#B75025", "#006B74", "#A32355", "#242C38"


def figure(rows=1, cols=1, height=2.9):
    fig = Figure(figsize=(7.1, height), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#ABB7C1")
        ax.tick_params(length=0, pad=5, labelsize=10, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(color="#DFE5E8", lw=.65)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda v, pos: f"{v:g}".replace(".", ",").replace("-", "−"))
    return fig, axes


def xaxis(ax):
    ax.set_xlim(-.055, 2 * np.pi + .055)
    ax.set_xticks(np.arange(9) * np.pi / 4,
                  ["0", "π/4", "π/2", "3π/4", "π", "5π/4", "3π/2", "7π/4", "2π"])
    ax.set_xlabel("x", labelpad=2, fontstyle="italic")


def legend(ax, ncols=3):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=ncols,
              columnspacing=1.5, borderaxespad=.12, handlelength=2.7)


def lines(ax, grid, ordinary, robust):
    ax.plot(grid, ordinary, "--", lw=1.9, color=OLS, label="МНК")
    ax.plot(grid, robust, lw=2.2, color=HUBER, label="Хьюбер")


def plot_results(out, a, b, influence):
    x, y, shifts = sample()
    f = truth(GRID)
    marked = shifts != 0

    fig, (left, right) = figure(cols=2, height=2.65)
    t = np.linspace(-3, 3, 301)
    lines(left, t, t**2 / 2, np.where(abs(t) <= 1, t**2 / 2, abs(t) - .5))
    lines(right, t, t, np.clip(t, -1, 1))
    for ax, name in [(left, "Потери ρ(r)"), (right, "Производная ψ(r)")]:
        ax.set(ylabel=name, xlabel="Остаток r", xticks=range(-3, 4))
        for edge in (-1, 1):
            ax.axvline(edge, ls=":", lw=1.1, color=INK)
    legend(left, 2)
    legend(right, 2)
    fig.savefig(out / "loss.png", dpi=300)

    fig, (ax,) = figure(height=3.0)
    ax.plot(GRID, f, lw=1.8, color=INK, label="Точная функция")
    ax.scatter(x[~marked], y[~marked], s=18, color=HUBER, label="Измерения")
    ax.scatter(x[marked], y[marked], s=52, marker="x", lw=2, color=BAD, label="Выбросы")
    for i in np.flatnonzero(marked):
        ax.annotate(f"i = {i}", (x[i], y[i]), xytext=(7, -3), textcoords="offset points", color=BAD)
    ax.set(ylabel="Значение", ylim=(-2.65, 2.65))
    xaxis(ax)
    legend(ax)
    fig.savefig(out / "sample.png", dpi=300)

    fig, (top, bottom) = figure(rows=2, height=4.75)
    top.plot(GRID, f, ":", lw=1.9, color=INK, label="Точная функция", zorder=4)
    lines(top, GRID, a(GRID), b(GRID))
    top.set_ylabel("Значение")
    legend(top)
    lines(bottom, GRID, abs(a(GRID) - f), abs(b(GRID) - f))
    bottom.set(ylabel="Модуль ошибки", ylim=(0, .48))
    for ax in (top, bottom):
        xaxis(ax)
        for xi in x[marked]:
            ax.axvline(xi, ls=":", lw=.95, color=BAD, alpha=.68)
    top.set_xlabel("")
    fig.savefig(out / "comparison.png", dpi=300)

    fig, (ax,) = figure(height=2.3)
    idx = np.arange(len(x))
    ax.vlines(idx, b.weights, 1, color=np.where(marked, BAD, HUBER), lw=1.25)
    ax.scatter(idx[~marked], b.weights[~marked], color=HUBER, s=16)
    ax.scatter(idx[marked], b.weights[marked], color=BAD, s=29, marker="D")
    for i in np.flatnonzero(b.weights < 1):
        ax.annotate(str(i), (i, b.weights[i]), xytext=(0, -15 if not marked[i] else 12),
                    textcoords="offset points", ha="center", backgroundcolor="white", fontsize=9)
    ax.set(ylabel="Вес", xlabel="Номер узла i", ylim=(-.02, 1.1), xlim=(-.6, 60.6))
    fig.savefig(out / "weights.png", dpi=300)

    fig, (ax,) = figure(height=2.65)
    scale, e1, e2, _ = np.array(influence).T
    lines(ax, scale, e1, e2)
    ax.set(ylabel="RMSE", xlabel="Множитель амплитуды A", xlim=(0, 2), ylim=(0, .38))
    legend(ax, 2)
    fig.savefig(out / "amplitude.png", dpi=300)

    fig, (ax,) = figure(height=2.95)
    _, group, _ = sample(0)
    group[28:33] += 1.5
    basic = fit(x, group, LAM)
    resistant = fit(x, group, LAM, DELTA)
    ax.plot(GRID, f, ":", lw=2, color=INK, label="Точная функция", zorder=4)
    lines(ax, GRID, basic(GRID), resistant(GRID))
    ax.scatter(x, group, color="#8295A1", s=18, label="Измерения")
    ax.scatter(x[28:33], group[28:33], marker="x", color=BAD, s=54, zorder=5, lw=1.7)
    ax.set(xlabel="x", ylabel="Значение", xlim=(1.9, 4.4), ylim=(-1.2, 2.1))
    legend(ax, 4)
    fig.savefig(out / "cluster.png", dpi=300)
