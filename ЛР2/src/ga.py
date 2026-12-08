"""Генетический алгоритм для задачи назначения студентов на проекты.

Схема: поколенческая с элитизмом; турнирная селекция; кроссовер (равномерный
или одноточечный); мутация (перевод, обмен или их смесь); обработка
ограничений — штрафная функция либо ремонт; останов по бюджету вычислений.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import time

import numpy as np

from instance import Instance
from model import cost, violations
from operators import (CROSSOVERS, mutate, random_individual, repair, tournament)


@dataclass
class GAConfig:
    pop_size: int = 50
    max_evals: int = 20_000
    n_elite: int = 2
    tournament_k: int = 2
    p_crossover: float = 0.9
    crossover: str = "uniform"          # uniform | one_point
    mutation: str = "reassign"          # reassign | swap | mixed
    p_mutation: float = 1.0             # вероятность мутации потомка
    p_more: float = 0.5                 # вероятность ещё одного элементарного изменения
    constraints: str = "repair"         # repair | penalty
    penalty: float = 50.0               # lambda для штрафной функции

    def to_dict(self):
        return asdict(self)


@dataclass
class RunResult:
    best_feasible: np.ndarray | None   # лучшее допустимое решение
    best_feasible_cost: float
    returned: np.ndarray               # лучшая особь по фитнес-функции
    returned_cost: float
    returned_violation: int
    evaluations: int
    history_fe: np.ndarray
    history_best: np.ndarray           # лучшая допустимая стоимость (inf, если нет)
    history_feas_share: np.ndarray     # доля допустимых особей в популяции
    fe_to_target: float
    wall_time: float
    repair_failures: int = 0


class Evaluator:
    """Вычисление фитнес-функции со счётчиком и учётом лучшего допустимого решения."""

    def __init__(self, inst: Instance, cfg: GAConfig, rng, target: float | None):
        self.inst, self.cfg, self.rng, self.target = inst, cfg, rng, target
        self.evals = 0
        self.best_feasible, self.best_cost = None, np.inf
        self.fe_to_target = np.nan
        self.repair_failures = 0

    def __call__(self, P: np.ndarray):
        inst, cfg = self.inst, self.cfg
        if cfg.constraints == "repair":
            for r in range(P.shape[0]):
                P[r], ok = repair(inst, P[r], self.rng)
                self.repair_failures += (not ok)
        c = cost(inst, P)
        v = violations(inst, P)["total"]
        fit = c + (cfg.penalty * v if cfg.constraints == "penalty" else 1e3 * v)
        self.evals += P.shape[0]
        feas = v == 0
        if feas.any():
            i = np.nonzero(feas)[0][np.argmin(c[feas])]
            if c[i] < self.best_cost:
                self.best_cost, self.best_feasible = float(c[i]), P[i].copy()
        if self.target is not None and np.isnan(self.fe_to_target) and self.best_cost <= self.target:
            self.fe_to_target = float(self.evals)
        return fit, c, v


def run_ga(inst: Instance, cfg: GAConfig, seed: int, target: float | None = None) -> RunResult:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    ev = Evaluator(inst, cfg, rng, target)
    mu = cfg.pop_size
    xover = CROSSOVERS[cfg.crossover]

    pop = np.array([random_individual(inst, rng) for _ in range(mu)])
    fit, _, viol = ev(pop)
    h_fe, h_best, h_feas = [ev.evals], [ev.best_cost], [float(np.mean(viol == 0))]

    while ev.evals < cfg.max_evals:
        n_off = min(mu - cfg.n_elite, cfg.max_evals - ev.evals)
        n_par = 2 * ((n_off + 1) // 2)
        idx = tournament(fit, n_par, cfg.tournament_k, rng)
        kids = []
        for t in range(0, n_par, 2):
            p1, p2 = pop[idx[t]], pop[idx[t + 1]]
            if rng.random() < cfg.p_crossover:
                c1, c2 = xover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            kids += [c1, c2]
        kids = np.array(kids[:n_off])
        for r in range(kids.shape[0]):
            if rng.random() < cfg.p_mutation:
                mutate(inst, kids[r], cfg.mutation, rng, cfg.p_more)
        kfit, _, kviol = ev(kids)
        elite = np.argsort(fit, kind="stable")[:cfg.n_elite]
        pop = np.vstack([pop[elite], kids])
        fit = np.concatenate([fit[elite], kfit])
        viol = np.concatenate([viol[elite], kviol])
        h_fe.append(ev.evals)
        h_best.append(ev.best_cost)
        h_feas.append(float(np.mean(viol == 0)))

    b = int(np.argmin(fit))
    vb = int(violations(inst, pop[b])["total"][0])
    return RunResult(best_feasible=ev.best_feasible, best_feasible_cost=ev.best_cost,
                     returned=pop[b].copy(), returned_cost=float(cost(inst, pop[b])[0]),
                     returned_violation=vb, evaluations=ev.evals,
                     history_fe=np.array(h_fe), history_best=np.array(h_best),
                     history_feas_share=np.array(h_feas), fe_to_target=ev.fe_to_target,
                     wall_time=time.perf_counter() - t0, repair_failures=ev.repair_failures)
