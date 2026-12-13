"""Интерактивное сравнение сглаживающих сплайнов. Запуск: python demo.py."""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from data import DELTA, GRID, LAM, sample, truth
from spline import fit


OLS, HUBER, OUTLIER = "#B75025", "#006B74", "#A32355"


def number(value, fmt=".5f"):
    if fmt == ".5f" and abs(value) < .000005:
        value = 0
    return format(value, fmt).replace(".", ",")


def draw_chart(figure, x, y, outliers, reference, ordinary, robust, weights):
    figure.clear()
    curves, points = figure.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    figure.subplots_adjust(left=.085, right=.977, top=.88, bottom=.12, hspace=.12)
    for ax in (curves, points):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#DFE5E8", linewidth=.7)
        ax.margins(x=.012)

    curves.plot(GRID, reference, ":", color="#222D38", lw=2, label="Точная функция", zorder=4)
    curves.plot(GRID, ordinary, "--", color=OLS, lw=1.9, label="МНК", zorder=3)
    curves.plot(GRID, robust, color=HUBER, lw=2.5, label="Хьюбер")
    curves.scatter(x[~outliers], y[~outliers], s=21, color="#81909F", label="Измерения")
    if outliers.any():
        curves.scatter(x[outliers], y[outliers], marker="x", s=58, linewidths=2,
                       color=OUTLIER, label="Выбросы", zorder=5)
    curves.set_ylabel("Значение")
    curves.yaxis.set_major_formatter(lambda y, pos: number(y, "g").replace("-", "−"))
    curves.margins(y=.08)
    curves.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=5,
                  columnspacing=1.4, fontsize=10)

    colors = np.where(outliers, OUTLIER, HUBER)
    points.vlines(x, weights, 1, color=colors, lw=1.3, alpha=.65)
    points.scatter(x, weights, color=colors, s=22)
    points.set(ylim=(-.06, 1.12), yticks=[0, .5, 1], yticklabels=["0", "0,5", "1"],
               ylabel="Вес", xlabel="x")
    points.set_xticks(np.arange(9) * np.pi / 4,
                      ["0", "π/4", "π/2", "3π/4", "π", "5π/4", "3π/2", "7π/4", "2π"])


def make_table(tabs, title, caption, headings):
    frame = ttk.Frame(tabs)
    tabs.add(frame, text=title)
    ttk.Label(frame, text=caption, padding=10).pack(anchor="w")
    table = ttk.Treeview(frame, columns=headings, show="headings", selectmode="browse")
    for key in headings:
        table.heading(key, text=key)
        table.column(key, width=48 if key == "i" else 90, anchor="center")
    bar = ttk.Scrollbar(frame, command=table.yview)
    table.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)
    return table


class App:
    def __init__(self, root):
        self.root = root
        root.title("Численные методы — курсовая работа, вариант 7")
        width = min(1120, root.winfo_screenwidth() - 40)
        height = min(770, root.winfo_screenheight() - 85)
        root.geometry(f"{width}x{height}")
        root.minsize(min(880, width), min(570, height))

        header = ttk.Frame(root, padding=(15, 10, 15, 4))
        header.pack(fill="x")
        ttk.Label(header, text="Робастный сглаживающий сплайн",
                  font=("Segoe UI", 16, "bold")).pack(side="left")
        ttk.Label(header, text="Численные методы     /     Вариант 7").pack(side="right")

        panel = ttk.Frame(root, padding=(15, 6))
        panel.pack(fill="x")
        self.enabled = tk.BooleanVar()
        self.lam, self.delta, self.scale = tk.StringVar(), tk.StringVar(), tk.StringVar()
        for label, variable, choices in (
            ("Сглаживание λ", self.lam, [0, .0001, .0003, .001, .003, .01, .03, .1, .3, 1]),
            ("Порог δ", self.delta, [.02, .04, .08, .12, .16, .24, .5, 1, 2]),
            ("Выбросы ×", self.scale, [.1, .2, .5, 1, 1.5, 2, 3]),
        ):
            if variable is self.scale:
                ttk.Checkbutton(panel, text=label, variable=self.enabled,
                                command=self.calculate).pack(side="left")
            else:
                ttk.Label(panel, text=label).pack(side="left")
            entry = ttk.Combobox(panel, textvariable=variable, width=8,
                                 values=[number(v, "g") for v in choices])
            entry.pack(side="left", padx=(5, 16))
            entry.bind("<Return>", self.calculate)
            entry.bind("<<ComboboxSelected>>", self.calculate)
            if variable is self.scale:
                self.scale_entry = entry
        ttk.Button(panel, text="Как в отчёте", command=self.reset).pack(side="right")
        ttk.Button(panel, text="Рассчитать", command=self.calculate).pack(side="right", padx=8)

        summary = ttk.Frame(root, padding=(15, 6, 15, 10))
        summary.pack(fill="x")
        ttk.Label(summary, text=f"RMSE на сетке из {len(GRID)} точек").pack(side="left")
        self.scores = []
        for color in (OLS, HUBER):
            label = ttk.Label(summary, foreground=color, font=("Segoe UI", 11, "bold"))
            label.pack(side="left", padx=(22, 0))
            self.scores.append(label)
        self.status = ttk.Label(summary)
        self.status.pack(side="right")

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=15, pady=(0, 12))
        graph = ttk.Frame(self.tabs)
        self.tabs.add(graph, text="Сплайны и веса")
        ttk.Label(graph, text="Щёлкните по графику, чтобы открыть ближайший узел в таблице.",
                  padding=(9, 5)).pack(side="bottom", anchor="w")
        self.figure = Figure(figsize=(10.5, 5.2))
        self.canvas = FigureCanvasTkAgg(self.figure, master=graph)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.pick_node)
        self.nodes = make_table(
            self.tabs, "Узлы и ошибки",
            "Выбросы выделены цветом. Абсолютные ошибки вычислены относительно точной функции.",
            ("i", "x", "f(x)", "Измерение", "МНК", "Хьюбер", "|e| МНК", "|e| Хьюбер", "Вес"))
        self.nodes.tag_configure("outlier", background="#FCE9EF", foreground=OUTLIER)
        self.steps = make_table(
            self.tabs, "Итерации",
            "Первый шаг совпадает с МНК. На каждом следующем шаге веса вычислены по предыдущим остаткам.",
            ("Шаг", "Функционал J", "max |Δz|", "Мин. вес", "Узлов с весом < 1"))
        self.reset()

    def reset(self):
        self.lam.set(number(LAM, "g"))
        self.delta.set(number(DELTA, "g"))
        self.scale.set("1")
        self.enabled.set(True)
        self.tabs.select(0)
        self.calculate()

    def calculate(self, event=None):
        self.scale_entry.configure(state="normal" if self.enabled.get() else "disabled")
        try:
            lam = float(self.lam.get().replace(",", "."))
            delta = float(self.delta.get().replace(",", "."))
            scale = float(self.scale.get().replace(",", ".")) if self.enabled.get() else 0
            if not np.isfinite(scale) or scale < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Параметры", "Введите числа. Множитель выбросов должен быть неотрицательным.")
            return

        x, y, shifts = sample(scale)
        try:
            ordinary = fit(x, y, lam)
            robust = fit(x, y, lam, delta)
        except (ValueError, np.linalg.LinAlgError) as err:
            messagebox.showerror("Ошибка расчёта", str(err))
            return

        self.x = x
        outliers = shifts != 0
        reference, ols, huber = truth(GRID), ordinary(GRID), robust(GRID)
        for label, name, curve in zip(self.scores, ("МНК", "Хьюбер"), (ols, huber)):
            rmse = np.sqrt(np.mean((curve - reference)**2))
            label.configure(text=f"{name}   {number(rmse)}")
        result = f"Выбросов {outliers.sum()} из {len(x)}      Итераций {len(robust.history)}"
        if not robust.converged:
            result += "   Точность не достигнута"
        self.status.configure(text=result, foreground="" if robust.converged else OUTLIER)

        self.nodes.delete(*self.nodes.get_children())
        for i, exact in enumerate(truth(x)):
            a, b = ordinary.values[i], robust.values[i]
            row = (x[i], exact, y[i], a, b, abs(a - exact), abs(b - exact), robust.weights[i])
            self.nodes.insert("", "end", iid=str(i), values=(i, *map(number, row)),
                              tags=("outlier",) if outliers[i] else ())
        self.steps.delete(*self.steps.get_children())
        for k, step in enumerate(robust.history, 1):
            change = "—" if step.change is None else number(step.change, ".4e")
            self.steps.insert("", "end", values=(k, number(step.objective, ".10f"), change,
                                                 number(step.weights.min()), sum(step.weights < 1)))

        draw_chart(self.figure, x, y, outliers, reference, ols, huber, robust.weights)
        self.canvas.draw_idle()

    def pick_node(self, event):
        if event.inaxes is not None and event.button == 1:
            row = str(np.argmin(np.abs(self.x - event.xdata)))
            self.tabs.select(1)
            self.nodes.selection_set(row)
            self.nodes.see(row)


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
