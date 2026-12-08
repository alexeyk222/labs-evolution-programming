"""Модель решения: генотип — вектор назначений a ∈ {0..m-1}^n.

Фенотип — разбиение студентов на команды T_j = {i : a_i = j}.
Ограничения:
  (C1) |T_j| <= U_j            — вместимость команды;
  (C2) |T_j| >= L_j            — минимальный размер команды;
  (C3) a_i = pi_i для i ∈ F    — закреплённые назначения;
  (C4) a_p != a_q для (p,q) ∈ K — конфликтные пары.
Целевая функция (минимизация): суммарная неудовлетворённость
  cost(a) = sum_i c_{i, a_i}.
"""
from __future__ import annotations

import numpy as np

from instance import Instance


def cost(inst: Instance, A: np.ndarray) -> np.ndarray:
    """Стоимость для одного вектора (n,) или популяции (P, n)."""
    A = np.atleast_2d(A)
    return inst.cost[np.arange(inst.n)[None, :], A].sum(axis=1)


def team_sizes(inst: Instance, A: np.ndarray) -> np.ndarray:
    A = np.atleast_2d(A)
    sizes = np.zeros((A.shape[0], inst.m), dtype=int)
    for j in range(inst.m):
        sizes[:, j] = (A == j).sum(axis=1)
    return sizes


def violations(inst: Instance, A: np.ndarray) -> dict[str, np.ndarray]:
    """Покомпонентная мера нарушений для каждой особи популяции."""
    A = np.atleast_2d(A)
    sizes = team_sizes(inst, A)
    over = np.maximum(0, sizes - inst.cap_max[None, :]).sum(axis=1)
    under = np.maximum(0, inst.cap_min[None, :] - sizes).sum(axis=1)
    if len(inst.conflicts):
        conf = (A[:, inst.conflicts[:, 0]] == A[:, inst.conflicts[:, 1]]).sum(axis=1)
    else:
        conf = np.zeros(A.shape[0], dtype=int)
    if inst.pinned:
        idx = np.array(list(inst.pinned.keys()))
        val = np.array(list(inst.pinned.values()))
        pin = (A[:, idx] != val[None, :]).sum(axis=1)
    else:
        pin = np.zeros(A.shape[0], dtype=int)
    return {"over": over, "under": under, "conflict": conf, "pinned": pin,
            "total": over + under + conf + pin}


def is_feasible(inst: Instance, a: np.ndarray) -> bool:
    return bool(violations(inst, a)["total"][0] == 0)


def rank_histogram(inst: Instance, a: np.ndarray) -> np.ndarray:
    """Число студентов, получивших 1-й, 2-й, 3-й, 4-й выбор и проект вне списка."""
    h = np.zeros(inst.prefs.shape[1] + 1, dtype=int)
    for i in range(inst.n):
        r = inst.rank_of(i, int(a[i]))
        h[r - 1 if r > 0 else -1] += 1
    return h


def describe(inst: Instance, a: np.ndarray) -> list[dict]:
    """Решение в терминах предметной области: состав каждой команды."""
    rows = []
    for j in range(inst.m):
        members = [i for i in range(inst.n) if a[i] == j]
        rows.append({
            "project": f"P{j + 1}", "name": inst.projects[j],
            "limits": (int(inst.cap_min[j]), int(inst.cap_max[j])),
            "members": [(f"S{i + 1:02d}", inst.rank_of(i, j), i in inst.pinned) for i in members],
        })
    return rows
