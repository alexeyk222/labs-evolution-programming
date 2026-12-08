"""Генетические операторы для вектора назначений.

Закреплённые гены (C3) не изменяются ни одним оператором: начальная генерация
выставляет их, кроссовер берёт их от любого из родителей (они совпадают),
мутация выбирает только незакреплённых студентов. Тем самым (C3) выполняется
по построению (специализированная генерация).
"""
from __future__ import annotations

import numpy as np

from instance import Instance


# ---------------------------------------------------------------- инициализация
def random_individual(inst: Instance, rng: np.random.Generator) -> np.ndarray:
    a = rng.integers(0, inst.m, size=inst.n)
    for i, j in inst.pinned.items():
        a[i] = j
    return a


# ---------------------------------------------------------------- селекция
def tournament(fit: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    c = rng.integers(0, fit.size, size=(n, k))
    return c[np.arange(n), np.argmin(fit[c], axis=1)]


# ---------------------------------------------------------------- кроссовер
def uniform_crossover(p1, p2, rng):
    """Каждый студент наследует назначение одного из родителей с вероятностью 1/2."""
    mask = rng.random(p1.shape) < 0.5
    return np.where(mask, p1, p2), np.where(mask, p2, p1)


def one_point_crossover(p1, p2, rng):
    """Одноточечный кроссовер по порядку номеров студентов (для сравнения)."""
    cut = rng.integers(1, p1.size)
    c1 = np.concatenate([p1[:cut], p2[cut:]])
    c2 = np.concatenate([p2[:cut], p1[cut:]])
    return c1, c2


CROSSOVERS = {"uniform": uniform_crossover, "one_point": one_point_crossover}


# ---------------------------------------------------------------- мутация
PREF_BIAS = 0.8


def mutate_reassign(inst: Instance, a: np.ndarray, rng, bias: float = PREF_BIAS) -> None:
    """M1: случайный незакреплённый студент переводится в другой проект.
    С вероятностью bias новый проект выбирается равновероятно из списка
    предпочтений студента (кроме текущего), иначе — из всех остальных проектов.
    Изменяет размеры двух команд."""
    i = inst.free[rng.integers(inst.free.size)]
    if rng.random() < bias:
        cand = [j for j in inst.prefs[i] if j != a[i]]
        a[i] = cand[rng.integers(len(cand))]
    else:
        j = rng.integers(inst.m - 1)
        a[i] = j if j < a[i] else j + 1


def mutate_swap(inst: Instance, a: np.ndarray, rng) -> None:
    """M2: два незакреплённых студента из разных команд меняются проектами.
    Размеры всех команд сохраняются, поэтому (C1) и (C2) не нарушаются."""
    for _ in range(20):
        i, k = inst.free[rng.choice(inst.free.size, size=2, replace=False)]
        if a[i] != a[k]:
            a[i], a[k] = a[k], a[i]
            return


def mutate(inst: Instance, a: np.ndarray, kind: str, rng, p_more: float = 0.5) -> None:
    """Число элементарных изменений K ~ Geom(1 - p_more), E[K] = 1/(1 - p_more)."""
    while True:
        op = kind if kind != "mixed" else ("reassign" if rng.random() < 0.5 else "swap")
        (mutate_reassign if op == "reassign" else mutate_swap)(inst, a, rng)
        if rng.random() >= p_more:
            break


# ---------------------------------------------------------------- ремонт
def _conflict_free(inst: Instance, a: np.ndarray, i: int, j: int) -> bool:
    return all(a[q] != j for q in inst.conflict_adj[i])


def repair(inst: Instance, a: np.ndarray, rng) -> tuple[np.ndarray, bool]:
    """Жадный ремонт: устраняет нарушения (C4), затем (C1), затем (C2).

    Каждое перемещение студента выбирается с минимальным приростом стоимости
    среди перемещений, не создающих новых нарушений. Возвращает исправленный
    вектор (записывается в генотип — ламарковская схема) и признак успеха.
    """
    a = a.copy()
    for i, j in inst.pinned.items():
        a[i] = j
    C, U, L, m = inst.cost, inst.cap_max, inst.cap_min, inst.m
    sizes = np.bincount(a, minlength=m)
    pinned = inst.pinned

    def move(i, j):
        sizes[a[i]] -= 1
        sizes[j] += 1
        a[i] = j

    # (C4) конфликты: переводим одного из пары в лучший проект со свободным местом
    for idx in rng.permutation(len(inst.conflicts)):
        p, q = inst.conflicts[idx]
        if a[p] != a[q]:
            continue
        best = None
        for i in (p, q):
            if i in pinned:
                continue
            for j in range(m):
                if j == a[i] or sizes[j] >= U[j] or not _conflict_free(inst, a, i, j):
                    continue
                d = C[i, j] - C[i, a[i]]
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best is None:   # мест нет: разрешаем переполнение, его устранит следующий шаг
            for i in (p, q):
                if i in pinned:
                    continue
                for j in range(m):
                    if j != a[i] and _conflict_free(inst, a, i, j):
                        d = C[i, j] - C[i, a[i]]
                        if best is None or d < best[0]:
                            best = (d, i, j)
        if best is not None:
            move(best[1], best[2])

    # (C1) переполненные команды
    for j in rng.permutation(m):
        while sizes[j] > U[j]:
            best = None
            for i in np.nonzero(a == j)[0]:
                if i in pinned:
                    continue
                for k in range(m):
                    if k == j or sizes[k] >= U[k] or not _conflict_free(inst, a, i, k):
                        continue
                    d = C[i, k] - C[i, j]
                    if best is None or d < best[0]:
                        best = (d, i, k)
            if best is None:
                break
            move(best[1], best[2])

    # (C2) недоукомплектованные команды
    for j in rng.permutation(m):
        while sizes[j] < L[j]:
            best = None
            for i in inst.free:
                k = a[i]
                if k == j or sizes[k] <= L[k] or not _conflict_free(inst, a, i, j):
                    continue
                d = C[i, j] - C[i, k]
                if best is None or d < best[0]:
                    best = (d, i, j)
            if best is None:
                break
            move(best[1], best[2])

    ok = bool(np.all(sizes <= U) and np.all(sizes >= L) and
              all(a[p] != a[q] for p, q in inst.conflicts))
    return a, ok


# ---------------------------------------------------------------- жадная эвристика
def greedy_construct(inst: Instance, order: np.ndarray, rng) -> np.ndarray:
    """Конструктивная эвристика: студенты в заданном порядке получают наиболее
    предпочтительный проект, в котором есть место и нет конфликтующих студентов.
    Нижние границы размеров команд затем обеспечиваются ремонтом."""
    a = np.full(inst.n, -1)
    sizes = np.zeros(inst.m, dtype=int)
    for i, j in inst.pinned.items():
        a[i] = j
        sizes[j] += 1
    for i in order:
        if i in inst.pinned:
            continue
        choice = None
        for j in np.argsort(inst.cost[i], kind="stable"):
            if sizes[j] < inst.cap_max[j] and all(a[q] != j for q in inst.conflict_adj[i]):
                choice = j
                break
        if choice is None:
            choice = int(np.argmin(inst.cost[i]))
        a[i] = choice
        sizes[choice] += 1
    a, _ = repair(inst, a, rng)
    return a
