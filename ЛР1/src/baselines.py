"""Базовые методы для сравнения при том же бюджете вычислений функции.

* random_search      — равномерная случайная выборка в D (обязательное сравнение);
* local_search_fixed — (1+1)-локальный поиск с фиксированным шагом
                       (иллюстрация к вопросу о сложности функции для
                       простого локального поиска);
* local_search_adaptive — (1+1)-поиск с адаптацией шага по правилу 1/5
                       (справочно: показывает, что именно адаптация шага,
                       а не популяция, критична для этой функции).
"""
from __future__ import annotations

import time

import numpy as np

from ga import RunResult, reflect_into_bounds


def random_search(objective, lo, hi, max_evals: int, seed: int, batch: int = 50) -> RunResult:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_f, best_x = np.inf, None
    h_fe, h_best = [], []
    evals = 0
    while evals < max_evals:
        n = min(batch, max_evals - evals)
        x = lo + rng.random((n, lo.size)) * (hi - lo)
        f = objective(x)
        evals += n
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = float(f[i]), x[i].copy()
        h_fe.append(evals)
        h_best.append(best_f)
    return RunResult(best_x=best_x, best_f=best_f, evaluations=evals,
                     generations=len(h_fe), history_fe=np.array(h_fe),
                     history_best=np.array(h_best), history_mean=np.array(h_best),
                     history_scale=np.zeros(len(h_fe)), wall_time=time.perf_counter() - t0)


def _one_plus_one(objective, lo, hi, max_evals, seed, scale, adaptive, record_every=50):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    width = hi - lo
    x = lo + rng.random(lo.size) * width
    fx = float(objective(x)[0])
    evals = 1
    h_fe, h_best, h_scale = [evals], [fx], [scale]
    successes, window = 0, 0
    while evals < max_evals:
        y = reflect_into_bounds(x + rng.normal(0.0, 1.0, lo.size) * scale * width, lo, hi)
        fy = float(objective(y)[0])
        evals += 1
        window += 1
        if fy < fx:
            x, fx = y, fy
            successes += 1
        if adaptive and window == 10 * lo.size:   # правило 1/5 по окну из 10d шагов
            rate = successes / window
            scale = scale / 0.85 if rate > 0.2 else scale * 0.85
            scale = float(np.clip(scale, 1e-12, 0.5))
            successes, window = 0, 0
        if evals % record_every == 0 or evals == max_evals:
            h_fe.append(evals)
            h_best.append(fx)
            h_scale.append(scale)
    return RunResult(best_x=x, best_f=fx, evaluations=evals, generations=len(h_fe),
                     history_fe=np.array(h_fe), history_best=np.array(h_best),
                     history_mean=np.array(h_best), history_scale=np.array(h_scale),
                     wall_time=time.perf_counter() - t0)


def local_search_fixed(objective, lo, hi, max_evals, seed, scale=0.05):
    return _one_plus_one(objective, lo, hi, max_evals, seed, scale, adaptive=False)


def local_search_adaptive(objective, lo, hi, max_evals, seed, scale=0.05):
    return _one_plus_one(objective, lo, hi, max_evals, seed, scale, adaptive=True)
