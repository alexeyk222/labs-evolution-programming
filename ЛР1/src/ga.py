"""Генетический алгоритм с вещественным кодированием (реализация автора).

Состав алгоритма:
  * инициализация — равномерно в области D;
  * селекция — турнирная (размер k) либо линейная ранговая (давление s);
  * рекомбинация — SBX (simulated binary crossover) с параметром eta_c;
  * мутация — гауссовская, покоординатная с вероятностью p_m, масштаб
    sigma_j = s * (u_j - l_j); s фиксирован либо адаптируется
    по правилу успеха 1/5 (дополнительное задание);
  * выход за границы — отражение от границы с последующим усечением;
  * замещение — поколенческое с элитизмом (переносятся n_elite лучших);
  * останов — исчерпание бюджета вычислений функции (max_evals).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import time

import numpy as np


@dataclass
class GAConfig:
    pop_size: int = 50
    max_evals: int = 20_000
    n_elite: int = 2
    selection: str = "tournament"      # "tournament" | "rank"
    tournament_k: int = 3
    rank_pressure: float = 1.8          # s в линейном ранжировании, 1 < s <= 2
    p_crossover: float = 0.9
    sbx_eta: float = 15.0
    p_mutation: float | None = None     # None -> 1/d
    mutation_scale: float = 0.05        # s0: доля ширины интервала
    adaptive_mutation: bool = True
    adapt_factor: float = 0.85          # c в правиле 1/5
    target_success: float = 0.2
    min_scale: float = 1e-12
    max_scale: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunResult:
    best_x: np.ndarray
    best_f: float
    evaluations: int
    generations: int
    history_fe: np.ndarray      # число FE после каждого поколения
    history_best: np.ndarray    # лучшее найденное значение после поколения
    history_mean: np.ndarray    # среднее значение f в популяции
    history_scale: np.ndarray   # текущий масштаб мутации s
    wall_time: float


# --------------------------------------------------------------------------
# Операторы
# --------------------------------------------------------------------------

def reflect_into_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Отражение координат, вышедших за границы, внутрь [lo, hi]."""
    x = np.where(x < lo, 2.0 * lo - x, x)
    x = np.where(x > hi, 2.0 * hi - x, x)
    return np.clip(x, lo, hi)   # на случай вылета дальше ширины интервала


def tournament_select(fit: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Индексы n победителей турниров размера k (минимизация)."""
    contestants = rng.integers(0, fit.size, size=(n, k))
    winners = np.argmin(fit[contestants], axis=1)
    return contestants[np.arange(n), winners]


def rank_select(fit: np.ndarray, n: int, s: float, rng: np.random.Generator) -> np.ndarray:
    """Линейная ранговая селекция (Baker): лучший получает вероятность s/mu,
    худший (2-s)/mu; выбор методом стохастической универсальной выборки."""
    mu = fit.size
    order = np.argsort(fit)                     # от лучшего к худшему
    ranks = np.empty(mu)
    ranks[order] = np.arange(mu)                # 0 — лучший
    p = (s - (2.0 * s - 2.0) * ranks / (mu - 1)) / mu
    cum = np.cumsum(p)
    cum[-1] = 1.0
    start = rng.random() / n
    pointers = start + np.arange(n) / n
    idx = np.searchsorted(cum, pointers)
    rng.shuffle(idx)
    return idx


def sbx_crossover(p1: np.ndarray, p2: np.ndarray, eta: float, rng: np.random.Generator
                  ) -> tuple[np.ndarray, np.ndarray]:
    """SBX для пары матриц родителей формы (m, d). Каждая координата
    рекомбинируется с вероятностью 0.5 (стандартная схема Deb & Agrawal)."""
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5,
                    (2.0 * u) ** (1.0 / (eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
    swap_mask = rng.random(p1.shape) < 0.5
    beta = np.where(swap_mask, beta, 1.0)       # beta=1 -> копия родителя
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
    return c1, c2


def gaussian_mutation(x: np.ndarray, p_m: float, sigma: np.ndarray, rng: np.random.Generator
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Покоординатная гауссовская мутация. Возвращает новую матрицу и маску
    особей, у которых изменилась хотя бы одна координата."""
    mask = rng.random(x.shape) < p_m
    # гарантируем изменение хотя бы одной координаты у каждой особи
    empty = ~mask.any(axis=1)
    if empty.any():
        cols = rng.integers(0, x.shape[1], size=empty.sum())
        mask[np.where(empty)[0], cols] = True
    noise = rng.normal(0.0, 1.0, size=x.shape) * sigma
    return x + mask * noise, mask.any(axis=1)


# --------------------------------------------------------------------------
# Основной цикл
# --------------------------------------------------------------------------

def run_ga(objective, lo: np.ndarray, hi: np.ndarray, cfg: GAConfig, seed: int) -> RunResult:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    d = lo.size
    mu = cfg.pop_size
    p_m = cfg.p_mutation if cfg.p_mutation is not None else 1.0 / d
    width = hi - lo
    scale = cfg.mutation_scale

    # 1. Инициализация в допустимой области
    pop = lo + rng.random((mu, d)) * width
    fit = objective(pop)
    evals = mu

    best_idx = int(np.argmin(fit))
    best_x, best_f = pop[best_idx].copy(), float(fit[best_idx])

    h_fe, h_best, h_mean, h_scale = [evals], [best_f], [float(fit.mean())], [scale]
    gen = 0
    n_off_full = mu - cfg.n_elite

    while evals < cfg.max_evals:
        n_off = min(n_off_full, cfg.max_evals - evals)
        # 2. Селекция родителей (по два на пару потомков)
        n_par = 2 * ((n_off + 1) // 2)
        if cfg.selection == "tournament":
            idx = tournament_select(fit, n_par, cfg.tournament_k, rng)
        elif cfg.selection == "rank":
            idx = rank_select(fit, n_par, cfg.rank_pressure, rng)
        else:
            raise ValueError(cfg.selection)
        pa, pb = pop[idx[0::2]], pop[idx[1::2]]
        fa, fb = fit[idx[0::2]], fit[idx[1::2]]

        # 3. Рекомбинация SBX с вероятностью p_c
        do_cx = rng.random(pa.shape[0]) < cfg.p_crossover
        c1, c2 = pa.copy(), pb.copy()
        if do_cx.any():
            x1, x2 = sbx_crossover(pa[do_cx], pb[do_cx], cfg.sbx_eta, rng)
            c1[do_cx], c2[do_cx] = x1, x2
        children = np.vstack([c1, c2])[:n_off]
        parent_best = np.concatenate([np.minimum(fa, fb), np.minimum(fa, fb)])[:n_off]

        # 4. Мутация
        children, _ = gaussian_mutation(children, p_m, scale * width, rng)

        # 5. Обработка выхода за границы
        children = reflect_into_bounds(children, lo, hi)

        # 6. Оценка потомков
        child_fit = objective(children)
        evals += n_off

        # 7. Адаптация масштаба мутации по правилу 1/5
        if cfg.adaptive_mutation:
            success = float(np.mean(child_fit < parent_best))
            if success > cfg.target_success:
                scale /= cfg.adapt_factor
            elif success < cfg.target_success:
                scale *= cfg.adapt_factor
            scale = float(np.clip(scale, cfg.min_scale, cfg.max_scale))

        # 8. Замещение с элитизмом
        elite = np.argsort(fit)[:cfg.n_elite]
        pop = np.vstack([pop[elite], children])
        fit = np.concatenate([fit[elite], child_fit])

        gen += 1
        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best_f, best_x = float(fit[i]), pop[i].copy()
        h_fe.append(evals)
        h_best.append(best_f)
        h_mean.append(float(fit.mean()))
        h_scale.append(scale)

    return RunResult(best_x=best_x, best_f=best_f, evaluations=evals, generations=gen,
                     history_fe=np.array(h_fe), history_best=np.array(h_best),
                     history_mean=np.array(h_mean), history_scale=np.array(h_scale),
                     wall_time=time.perf_counter() - t0)
