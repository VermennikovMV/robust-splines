"""Натуральный кубический сглаживающий сплайн с обычными и робастными весами."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Iteration:
    values: np.ndarray
    weights: np.ndarray
    objective: float
    change: float | None


@dataclass
class Spline:
    x: np.ndarray
    values: np.ndarray
    second: np.ndarray
    weights: np.ndarray
    history: list[Iteration]
    converged: bool

    def __call__(self, grid):
        """Вычислить сплайн в заданных точках внутри отрезка."""
        t = np.asarray(grid, dtype=float)
        x, z, m = self.x, self.values, self.second
        if np.any((t < x[0]) | (t > x[-1])):
            raise ValueError("Точки должны лежать в пределах сетки")

        i = np.searchsorted(x, t, side="right") - 1
        i = np.minimum(i, len(x) - 2)
        h = x[i + 1] - x[i]
        a = (x[i + 1] - t) / h
        b = (t - x[i]) / h
        return (a * z[i] + b * z[i + 1]
                + h**2 / 6 * ((a**3 - a) * m[i] + (b**3 - b) * m[i + 1]))


def _matrices(x):
    """Матрицы связи Qᵀz = Rm, где m содержит внутренние вторые производные."""
    n = len(x)
    h = np.diff(x)
    Q = np.zeros((n, n - 2))
    R = np.zeros((n - 2, n - 2))
    for j in range(n - 2):
        left, right = h[j], h[j + 1]
        Q[j:j + 3, j] = 1 / left, -1 / left - 1 / right, 1 / right
        R[j, j] = (left + right) / 3
        if j > 0:
            R[j - 1, j] = R[j, j - 1] = left / 6
    return Q, R


def _loss(residual, delta):
    loss = residual**2 / 2
    if delta is not None:
        a = np.abs(residual)
        loss = np.where(a <= delta, loss, delta * (a - delta / 2))
    return loss.sum()


def fit(x, y, lam, delta=None, tol=1e-8, max_iter=100):
    """Минимизировать сумму потерь со штрафом (λ/2)∫(s″)² dx.

    При delta=None потери квадратичные. В остальных случаях delta задаёт
    порог Хьюбера в единицах y. Первое решение всегда имеет единичные веса.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Нужны два вектора одинаковой длины, минимум три узла")
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or np.any(np.diff(x) <= 0):
        raise ValueError("Данные должны быть конечными, x должен строго возрастать")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("Параметр сглаживания должен быть неотрицательным")
    if delta is not None and (not np.isfinite(delta) or delta <= 0):
        raise ValueError("Порог Хьюбера должен быть положительным")
    if tol <= 0 or max_iter < 1:
        raise ValueError("Точность и число итераций должны быть положительными")

    Q, R = _matrices(x)
    rhs = Q.T @ y
    weights = np.ones(len(x))
    history = []
    for _ in range(max_iter):
        # Деление строк Q на веса заменяет умножение на диагональную W⁻¹.
        weighted_Q = Q / weights[:, None]
        m = np.linalg.solve(R + lam * (Q.T @ weighted_Q), rhs)
        z = y - lam * (weighted_Q @ m)

        residual = y - z
        objective = _loss(residual, delta) + lam / 2 * (m @ R @ m)
        change = np.max(np.abs(z - history[-1].values)) if history else None
        history.append(Iteration(z, weights, objective, change))
        converged = delta is None or (change is not None and change <= tol)
        if converged:
            break
        weights = delta / np.maximum(delta, np.abs(residual))

    return Spline(x, z, np.r_[0, m, 0], history[-1].weights, history, bool(converged))
