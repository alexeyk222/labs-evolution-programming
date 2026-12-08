"""Эволюционное программирование конечных автоматов (схема Л. Фогеля).

* популяция из mu автоматов; каждый родитель порождает одного потомка мутацией
  (кроссовер не используется — классическая схема ЭП);
* мутации: изменение выхода, изменение перехода, добавление состояния,
  удаление состояния, смена начального состояния (модуль fsm);
* пригодность F = Q - lambda * (c - 1), где Q — средняя доля убранной грязи
  на обучающем наборе сред (симуляционная фитнес-функция), c — число
  достижимых состояний;
* отбор (mu + mu) стохастическим q-турниром: каждая из 2mu особей сравнивается
  с q случайными соперниками, получает очко за каждого соперника с меньшей F;
  в следующее поколение проходят mu особей с наибольшим числом очков;
* останов по бюджету вычислений пригодности.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import time

import numpy as np

from env import EnvSet
from fsm import FSM, mutate, random_fsm
from sim import quality

DEFAULT_PROBS = {"output": 0.3, "transition": 0.3, "add": 0.15, "delete": 0.15, "initial": 0.1}


@dataclass
class EPConfig:
    pop_size: int = 50
    max_evals: int = 20_000
    k_max: int = 6
    k_init_max: int = 6            # начальное число состояний ~ U{1, ..., min(k_init_max, k_max)}
    penalty: float = 0.005         # lambda — штраф за каждое состояние сверх первого
    q: int = 10                    # число соперников в q-турнире
    p_more: float = 0.5            # вероятность ещё одной элементарной мутации, E[m] = 2
    structure: str = "variable"    # variable | fixed (без добавления и удаления состояний)
    probs: dict = field(default_factory=lambda: dict(DEFAULT_PROBS))

    def to_dict(self):
        return asdict(self)

    def mutation_probs(self) -> dict:
        if self.structure == "fixed":
            return {k: v for k, v in self.probs.items() if k not in ("add", "delete")}
        return self.probs


@dataclass
class RunResult:
    best: FSM                      # лучший автомат (без недостижимых состояний)
    fitness: float
    q_train: float
    complexity: int
    evaluations: int
    history_fe: np.ndarray
    history_best_f: np.ndarray
    history_best_q: np.ndarray
    history_best_c: np.ndarray
    history_mean_c: np.ndarray     # средняя сложность популяции
    wall_time: float
    final_pop: list = field(default_factory=list)
    final_q: np.ndarray | None = None


class Evaluator:
    def __init__(self, envs: EnvSet, penalty: float):
        self.envs, self.penalty, self.evals = envs, penalty, 0

    def __call__(self, ms: list[FSM]):
        q = quality(ms, self.envs, chunk=len(ms))
        c = np.array([m.complexity() for m in ms])
        self.evals += len(ms)
        return q - self.penalty * (c - 1), q, c


def q_tournament(f: np.ndarray, mu: int, q: int, rng) -> np.ndarray:
    n = f.size
    opp = rng.integers(0, n - 1, size=(n, q))
    opp += opp >= np.arange(n)[:, None]           # соперник не совпадает с самой особью
    wins = (f[:, None] > f[opp]).sum(axis=1)
    order = np.lexsort((-f, -wins))                # по очкам, при равенстве — по F
    return order[:mu]


def run_ep(envs: EnvSet, cfg: EPConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    ev = Evaluator(envs, cfg.penalty)
    mu, probs = cfg.pop_size, cfg.mutation_probs()
    k0 = min(cfg.k_init_max, cfg.k_max)
    if cfg.structure == "fixed":
        pop = [random_fsm(rng, cfg.k_max) for _ in range(mu)]
    else:
        pop = [random_fsm(rng, int(rng.integers(1, k0 + 1))) for _ in range(mu)]
    f, qv, c = ev(pop)
    H = {k: [] for k in ("fe", "f", "q", "c", "mc")}

    def log():
        b = int(np.argmax(f))
        H["fe"].append(ev.evals); H["f"].append(f[b]); H["q"].append(qv[b])
        H["c"].append(c[b]); H["mc"].append(c.mean())

    log()
    while ev.evals < cfg.max_evals:
        n_off = min(mu, cfg.max_evals - ev.evals)
        parents = np.arange(mu) if n_off == mu else rng.choice(mu, size=n_off, replace=False)
        kids = [mutate(pop[p], rng, cfg.k_max, probs, cfg.p_more) for p in parents]
        kf, kq, kc = ev(kids)
        allm = pop + kids
        af, aq, ac = np.r_[f, kf], np.r_[qv, kq], np.r_[c, kc]
        sel = q_tournament(af, mu, cfg.q, rng)
        pop = [allm[i] for i in sel]
        f, qv, c = af[sel], aq[sel], ac[sel]
        log()

    b = int(np.argmax(f))
    return RunResult(best=pop[b].pruned(), fitness=float(f[b]), q_train=float(qv[b]),
                     complexity=int(c[b]), evaluations=ev.evals,
                     history_fe=np.array(H["fe"]), history_best_f=np.array(H["f"]),
                     history_best_q=np.array(H["q"]), history_best_c=np.array(H["c"]),
                     history_mean_c=np.array(H["mc"]), wall_time=time.perf_counter() - t0,
                     final_pop=[m.pruned() for m in pop], final_q=qv.copy())


def random_search(envs: EnvSet, cfg: EPConfig, seed: int, batch: int = 50) -> RunResult:
    """Базовый метод: случайные автоматы (K ~ U{1..K_max}) при том же бюджете;
    возвращается автомат с наибольшей F."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    ev = Evaluator(envs, cfg.penalty)
    best, bf, bq, bc = None, -np.inf, 0.0, 0
    H = {k: [] for k in ("fe", "f", "q", "c")}
    while ev.evals < cfg.max_evals:
        n = min(batch, cfg.max_evals - ev.evals)
        ms = [random_fsm(rng, int(rng.integers(1, cfg.k_max + 1))) for _ in range(n)]
        f, q, c = ev(ms)
        i = int(np.argmax(f))
        if f[i] > bf:
            best, bf, bq, bc = ms[i], float(f[i]), float(q[i]), int(c[i])
        H["fe"].append(ev.evals); H["f"].append(bf); H["q"].append(bq); H["c"].append(bc)
    return RunResult(best=best.pruned(), fitness=bf, q_train=bq, complexity=bc,
                     evaluations=ev.evals, history_fe=np.array(H["fe"]),
                     history_best_f=np.array(H["f"]), history_best_q=np.array(H["q"]),
                     history_best_c=np.array(H["c"]), history_mean_c=np.array(H["c"], float),
                     wall_time=time.perf_counter() - t0)
