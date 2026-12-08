"""Базовые методы сравнения при том же бюджете вычислений.

* greedy_multistart — конструктивная жадная эвристика со случайным порядком
  студентов, повторяемая до исчерпания бюджета (одна конструкция = одно
  вычисление целевой функции);
* random_repair — случайный допустимый поиск: случайный вектор назначений,
  ремонт, оценка; лучший из B.
"""
from __future__ import annotations

import time

import numpy as np

from ga import RunResult
from model import cost, violations
from operators import greedy_construct, random_individual, repair


def _search(inst, make, max_evals, seed, target, record_every=50):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, best_c = None, np.inf
    h_fe, h_best, fe_target = [], [], np.nan
    for e in range(1, max_evals + 1):
        a = make(rng)
        if violations(inst, a)["total"][0] == 0:
            c = float(cost(inst, a)[0])
            if c < best_c:
                best, best_c = a, c
        if target is not None and np.isnan(fe_target) and best_c <= target:
            fe_target = float(e)
        if e % record_every == 0 or e == max_evals:
            h_fe.append(e)
            h_best.append(best_c)
    return RunResult(best_feasible=best, best_feasible_cost=best_c, returned=best,
                     returned_cost=best_c, returned_violation=0, evaluations=max_evals,
                     history_fe=np.array(h_fe), history_best=np.array(h_best),
                     history_feas_share=np.ones(len(h_fe)), fe_to_target=fe_target,
                     wall_time=time.perf_counter() - t0)


def greedy_multistart(inst, max_evals, seed, target=None):
    return _search(inst, lambda rng: greedy_construct(inst, rng.permutation(inst.n), rng),
                   max_evals, seed, target)


def random_repair(inst, max_evals, seed, target=None):
    return _search(inst, lambda rng: repair(inst, random_individual(inst, rng), rng)[0],
                   max_evals, seed, target)
