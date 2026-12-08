"""Экземпляр задачи варианта 8: назначение студентов на проекты.

Данные синтетические, генерируются детерминированно по seed (по умолчанию 2026)
и сохраняются в каталог data/ в форматах JSON и CSV.

Процедура генерации
-------------------
1. m = 8 проектов с вместимостью U_j и минимальным размером команды L_j = 3.
2. n = 40 студентов. Каждый студент ранжирует r = 4 проекта: список строится
   выбором без возвращения с вероятностями, пропорциональными популярности
   проекта w_j (модель Плакетта–Льюса). Популярность неравномерна, поэтому
   вместимость популярных проектов является существенным ограничением.
3. Стоимость назначения студента на проект его ранга k (k = 1..4):
   0, 1, 3, 6 (треугольные числа); на проект вне списка — 15.
4. Три студента закреплены за проектами (продолжают работу прошлого семестра).
5. Конфликтные пары (студенты, которых нельзя включать в одну команду)
   выбираются среди пар, оказавшихся в одной команде в оптимуме задачи
   без конфликтов. Так ограничение гарантированно является существенным:
   без него оптимум был бы недопустим.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np

PROJECTS = [
    "Сервис расписания",
    "Мобильное приложение кафедры",
    "Анализ данных успеваемости",
    "Распознавание изображений",
    "Чат-бот приёмной комиссии",
    "Встраиваемая метеостанция",
    "Учебная игра",
    "Робот-манипулятор",
]
POPULARITY = np.array([1.0, 1.2, 2.4, 2.8, 1.6, 0.5, 1.5, 0.7])
CAP_MAX = np.array([6, 5, 6, 5, 5, 5, 6, 5])
CAP_MIN = np.array([3, 3, 3, 3, 3, 3, 3, 3])
RANK_COST = [0, 1, 3, 6]
UNRANKED_COST = 15
N_STUDENTS = 40
LIST_LEN = 4
N_PINNED = 3
N_CONFLICTS = 10


@dataclass
class Instance:
    n: int
    m: int
    projects: list[str]
    cap_min: np.ndarray            # L_j
    cap_max: np.ndarray            # U_j
    prefs: np.ndarray              # (n, r) — индексы проектов по убыванию предпочтения
    cost: np.ndarray               # (n, m) — c_ij
    pinned: dict[int, int]         # студент -> проект
    conflicts: np.ndarray          # (K, 2) — пары студентов
    seed: int = 0
    free: np.ndarray = field(init=False)     # индексы незакреплённых студентов
    conflict_adj: list[list[int]] = field(init=False)

    def __post_init__(self):
        self.free = np.array([i for i in range(self.n) if i not in self.pinned])
        self.conflict_adj = [[] for _ in range(self.n)]
        for p, q in self.conflicts:
            self.conflict_adj[p].append(int(q))
            self.conflict_adj[q].append(int(p))

    def rank_of(self, i: int, j: int) -> int:
        """Ранг проекта j в списке студента i (1..r) или 0, если проекта нет в списке."""
        hit = np.nonzero(self.prefs[i] == j)[0]
        return int(hit[0]) + 1 if hit.size else 0

    # ------------------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "seed": self.seed, "n": self.n, "m": self.m, "projects": self.projects,
            "cap_min": self.cap_min.tolist(), "cap_max": self.cap_max.tolist(),
            "prefs": self.prefs.tolist(), "rank_cost": RANK_COST,
            "unranked_cost": UNRANKED_COST,
            "pinned": {str(k): v for k, v in self.pinned.items()},
            "conflicts": self.conflicts.tolist(),
        }

    @staticmethod
    def from_json(d: dict) -> "Instance":
        n, m = d["n"], d["m"]
        prefs = np.array(d["prefs"], dtype=int)
        return Instance(n=n, m=m, projects=d["projects"], cap_min=np.array(d["cap_min"]),
                        cap_max=np.array(d["cap_max"]), prefs=prefs,
                        cost=build_cost(prefs, m, d["rank_cost"], d["unranked_cost"]),
                        pinned={int(k): int(v) for k, v in d["pinned"].items()},
                        conflicts=np.array(d["conflicts"], dtype=int).reshape(-1, 2),
                        seed=d["seed"])


def build_cost(prefs, m, rank_cost=RANK_COST, unranked=UNRANKED_COST) -> np.ndarray:
    n = prefs.shape[0]
    c = np.full((n, m), unranked, dtype=float)
    for i in range(n):
        for k, j in enumerate(prefs[i]):
            c[i, j] = rank_cost[k]
    return c


def load(path: str) -> Instance:
    with open(path, encoding="utf-8") as fh:
        return Instance.from_json(json.load(fh))


def generate(seed: int = 2026) -> Instance:
    from exact import relaxed_lsa   # используется только при генерации конфликтов

    rng = np.random.default_rng(seed)
    m = len(PROJECTS)
    prefs = np.zeros((N_STUDENTS, LIST_LEN), dtype=int)
    for i in range(N_STUDENTS):
        w = POPULARITY.copy()
        for k in range(LIST_LEN):
            j = rng.choice(m, p=w / w.sum())
            prefs[i, k] = j
            w[j] = 0.0
    cost = build_cost(prefs, m)

    # закреплённые студенты: за наименее популярными проектами, из числа тех,
    # у кого этот проект есть в списке
    pinned = {}
    for j in np.argsort(POPULARITY)[:N_PINNED]:
        cand = [i for i in range(N_STUDENTS) if j in prefs[i] and i not in pinned]
        pinned[int(rng.choice(cand))] = int(j)

    inst = Instance(n=N_STUDENTS, m=m, projects=PROJECTS, cap_min=CAP_MIN.copy(),
                    cap_max=CAP_MAX.copy(), prefs=prefs, cost=cost, pinned=pinned,
                    conflicts=np.zeros((0, 2), dtype=int), seed=seed)

    # конфликтные пары среди будущих сокомандников в оптимуме без конфликтов
    a, _ = relaxed_lsa(inst, forbidden=set())
    pairs = [(p, q) for p in range(N_STUDENTS) for q in range(p + 1, N_STUDENTS)
             if a[p] == a[q] and p not in pinned and q not in pinned]
    rng.shuffle(pairs)
    chosen, degree = [], np.zeros(N_STUDENTS, dtype=int)
    for p, q in pairs:
        if degree[p] < 2 and degree[q] < 2:
            chosen.append((p, q))
            degree[p] += 1
            degree[q] += 1
        if len(chosen) == N_CONFLICTS:
            break
    inst.conflicts = np.array(sorted(chosen), dtype=int)
    inst.__post_init__()
    return inst


def save(inst: Instance, data_dir: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, "instance.json"), "w", encoding="utf-8") as fh:
        json.dump(inst.to_json(), fh, ensure_ascii=False, indent=1)
    with open(os.path.join(data_dir, "projects.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["project_id", "name", "min_team", "max_team"])
        for j in range(inst.m):
            w.writerow([f"P{j + 1}", inst.projects[j], inst.cap_min[j], inst.cap_max[j]])
    with open(os.path.join(data_dir, "students.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["student_id", "choice_1", "choice_2", "choice_3", "choice_4", "pinned_to"])
        for i in range(inst.n):
            pin = f"P{inst.pinned[i] + 1}" if i in inst.pinned else ""
            w.writerow([f"S{i + 1:02d}"] + [f"P{j + 1}" for j in inst.prefs[i]] + [pin])
    with open(os.path.join(data_dir, "conflicts.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["student_a", "student_b"])
        for p, q in inst.conflicts:
            w.writerow([f"S{p + 1:02d}", f"S{q + 1:02d}"])


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    inst = generate(args.seed)
    save(inst, args.out)
    print(f"Экземпляр сохранён в {args.out}: n={inst.n}, m={inst.m}, "
          f"закреплено={len(inst.pinned)}, конфликтов={len(inst.conflicts)}")
