"""Воспроизводимые измерения для графиков, таблиц и демонстрации."""

import numpy as np


SEED = 7
SIGMA = 0.08
DELTA = 1.5 * SIGMA
LAM = 0.01
GRID = np.linspace(0, 2 * np.pi, 1001)


def truth(x):
    return np.sin(x) + 0.35 * np.sin(3 * x)


def sample(amplitude=1.0, seed=SEED):
    """Множитель меняет только величину выбросов, сохраняя тот же шум."""
    x = np.linspace(0, 2 * np.pi, 61)
    noise = np.random.default_rng(seed).normal(0, SIGMA, x.size)
    shifts = np.zeros_like(x)
    shifts[[8, 19, 32, 44, 55]] = [1.4, -1.7, 1.6, 1.45, -1.5]
    shifts *= amplitude
    return x, truth(x) + noise + shifts, shifts
