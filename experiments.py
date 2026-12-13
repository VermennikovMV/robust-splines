"""Пересчитать таблицы и рисунки курсовой работы."""

import csv
from pathlib import Path

import numpy as np

from data import DELTA, GRID, LAM, sample, truth
from spline import fit


OUT = Path(__file__).parent / "results"


def save(name, header, rows):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(f"{v:.12g}".replace(".", ",") if isinstance(v, float) else v for v in row)


def robust(x, y, lam=LAM, delta=DELTA):
    model = fit(x, y, lam, delta)
    if not model.converged:
        raise RuntimeError(f"Достигнут предел итераций при λ={lam}, δ={delta}")
    return model


def metrics(model):
    error = np.abs(model(GRID) - truth(GRID))
    return np.sqrt(np.mean(error**2)), np.mean(error), np.max(error)


def comparison(x, y, lam=LAM):
    return fit(x, y, lam), robust(x, y, lam)


def cross_validation(x, y):
    """Медиана погрешностей прогноза по внутренним узлам. Эталон f не нужен."""
    for lam in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        errors = []
        for i in range(1, len(x) - 1):
            model = robust(np.delete(x, i), np.delete(y, i), lam)
            errors.append(abs(y[i] - model(x[i])))
        yield lam, np.median(errors)


def repeated_trials():
    # Для всех испытаний сохраняем настройку основного опыта.
    for seed in range(100, 200):
        x, y, _ = sample(0, seed)
        scattered = y.copy()
        scattered[[8, 18, 28, 38, 48]] += 1.5
        cluster = y.copy()
        cluster[28:33] += 1.5
        for name, values in (("Шум", y), ("Основной", sample(1, seed)[1]),
                             ("Раздельно", scattered), ("Подряд", cluster)):
            a, b = comparison(x, values)
            yield name, seed, metrics(a)[0], metrics(b)[0]


def run():
    from plots import plot_results

    OUT.mkdir(exist_ok=True)
    x, y, shifts = sample()
    a, b = comparison(x, y)
    save("nodes", "i x f y сдвиг МНК Хьюбер остаток вес",
         zip(range(len(x)), x, truth(x), y, shifts, a.values, b.values, y - b.values, b.weights))
    save("curves", "x f МНК Хьюбер", zip(GRID, truth(GRID), a(GRID), b(GRID)))
    save("iterations", "k J изменение z19 w19",
         ((k, step.objective, step.change, step.values[19], step.weights[19])
          for k, step in enumerate(b.history, 1)))
    small = robust([0, 1, 2], [0, 10, 0], lam=1, delta=1)
    save("example", "k z0 z1 z2 w0 w1 w2 J",
         ((k, *s.values, *s.weights, s.objective) for k, s in enumerate(small.history, 1)))

    cv = list(cross_validation(x, y))
    chosen = min(cv, key=lambda row: row[1])[0]
    print(f"Перекрёстная проверка: λ = {chosen:g}")
    save("lambda", "lambda медиана RMSE_МНК RMSE_Хьюбер",
         ((lam, score, *(metrics(m)[0] for m in comparison(x, y, lam))) for lam, score in cv))
    thresholds = []
    for delta in (0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.5, 1.0, 2.0):
        m = robust(x, y, delta=delta)
        thresholds.append((delta, metrics(m)[0], np.sum(m.weights < 1), len(m.history)))
    save("delta", "delta RMSE понижено_весов итераций", thresholds)

    summary, influence = [], []
    for factor in np.linspace(0, 2, 41):
        _, observations, _ = sample(factor)
        models = comparison(x, observations)
        influence.append((factor, *(metrics(m)[0] for m in models), models[1].weights[19]))
        if factor in (0, 1):
            for name, model in zip(("МНК", "Хьюбер"), models):
                residual = np.sqrt(np.mean((observations - model.values)**2))
                summary.append((factor, name, *metrics(model), residual))
                print(f"A = {factor:g}, {name}: RMSE = {metrics(model)[0]:.6f}")
    save("errors", "A метод RMSE MAE максимум СКО_остатков", summary)
    save("amplitude", "A RMSE_МНК RMSE_Хьюбер w19", influence)
    trials = list(repeated_trials())
    save("trials", "режим seed RMSE_МНК RMSE_Хьюбер", trials)
    totals = []
    for scenario in dict.fromkeys(row[0] for row in trials):
        u, v = np.array([row[2:] for row in trials if row[0] == scenario]).T
        totals.append((scenario, u.mean(), u.std(ddof=1), v.mean(), v.std(ddof=1), sum(v < u)))
    save("summary", "режим среднее_МНК s_МНК среднее_Хьюбер s_Хьюбер меньше_у_Хьюбера", totals)
    plot_results(OUT, a, b, influence)
    print(f"Таблицы и графики: {OUT}")


if __name__ == "__main__":
    run()
