"""Целевая функция варианта 8: функция Захарова.

    f(x) = sum_i x_i^2 + (sum_i 0.5 i x_i)^2 + (sum_i 0.5 i x_i)^4,
    x in [-5, 10]^d,  d = 5 + (V mod 6) = 7 при V = 8.

Глобальный минимум: f(0) = 0 (функция выпукла как сумма выпуклых слагаемых).
"""
from __future__ import annotations

import numpy as np

VARIANT = 8
DIM = 5 + (VARIANT % 6)          # = 7
LOWER = -5.0
UPPER = 10.0
F_OPT = 0.0


def bounds(dim: int = DIM) -> tuple[np.ndarray, np.ndarray]:
    """Векторы нижних и верхних границ области поиска D."""
    return np.full(dim, LOWER), np.full(dim, UPPER)


def zakharov(x: np.ndarray) -> np.ndarray:
    """Значение функции Захарова.

    Принимает одну точку формы (d,) или матрицу точек формы (n, d);
    возвращает скаляр или вектор длины n соответственно.
    """
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    i = np.arange(1, d + 1, dtype=float)
    s1 = np.sum(x * x, axis=-1)
    s2 = np.sum(0.5 * i * x, axis=-1)
    return s1 + s2 ** 2 + s2 ** 4


class CountingObjective:
    """Обёртка, считающая число вычислений целевой функции (FE)."""

    def __init__(self, func=zakharov):
        self.func = func
        self.evaluations = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        self.evaluations += x.shape[0]
        return self.func(x)
