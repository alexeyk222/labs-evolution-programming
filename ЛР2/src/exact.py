"""Точное решение экземпляра — ТОЛЬКО для проверки качества ГА.

Без конфликтных пар (C4) задача сводится к задаче о назначениях: каждый проект j
представляется L_j «обязательными» местами со стоимостью c_ij - M и U_j - L_j
«дополнительными» местами со стоимостью c_ij; закрепление (C3) задаётся
запретом остальных мест. Задача о назначениях решается венгерским методом
(scipy.optimize.linear_sum_assignment). Конфликты учитываются методом ветвей и
границ: если в решении релаксации пара (p, q) оказалась в проекте j, порождаются
две подзадачи — «p не в j» и «q не в j». Нижняя граница — значение релаксации.

Модуль не участвует в работе генетического алгоритма: он нужен, чтобы получить
доказуемо оптимальное значение и измерить отклонение от него.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e6        # запрет назначения
BONUS = 1e3      # «премия» за заполнение обязательного места (M)


def relaxed_lsa(inst, forbidden: set[tuple[int, int]]):
    """Оптимум задачи без ограничения (C4) при запрете пар (студент, проект)."""
    cols, is_mand = [], []
    for j in range(inst.m):
        for k in range(int(inst.cap_max[j])):
            cols.append(j)
            is_mand.append(k < inst.cap_min[j])
    cols = np.array(cols)
    is_mand = np.array(is_mand)
    C = inst.cost[:, cols].astype(float) - BONUS * is_mand[None, :]
    for i, j in inst.pinned.items():
        C[i, cols != j] += BIG
    for i, j in forbidden:
        C[i, cols == j] += BIG
    rows, assigned = linear_sum_assignment(C)
    a = np.empty(inst.n, dtype=int)
    a[rows] = cols[assigned]
    total = float(inst.cost[np.arange(inst.n), a].sum())
    filled_mand = int(is_mand[assigned].sum())
    ok = filled_mand == int(inst.cap_min.sum()) and C[rows, assigned].max() < BIG / 2
    return a, (total if ok else np.inf)


def branch_and_bound(inst, max_nodes: int = 200_000):
    """Точный оптимум с учётом конфликтов. Возвращает (a*, cost*, число узлов, нижняя граница корня)."""
    root_a, root_z = relaxed_lsa(inst, set())
    best_a, best_z = None, np.inf
    heap = [(root_z, 0, frozenset(), root_a)]
    counter, nodes = 1, 0
    while heap and nodes < max_nodes:
        z, _, forb, a = heapq.heappop(heap)
        nodes += 1
        if z >= best_z:
            continue
        viol = [(p, q) for p, q in inst.conflicts if a[p] == a[q]]
        if not viol:
            best_a, best_z = a, z
            continue
        p, q = viol[0]
        j = int(a[p])
        for child in (forb | {(int(p), j)}, forb | {(int(q), j)}):
            ca, cz = relaxed_lsa(inst, set(child))
            if cz < best_z:
                heapq.heappush(heap, (cz, counter, child, ca))
                counter += 1
    return best_a, best_z, nodes, root_z
