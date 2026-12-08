"""Одномерная среда робота-пылесоса (вариант 8, трек B).

Коридор из L клеток. Клетка либо свободна, либо занята препятствием.
Препятствия образуют группы длины 1 (одиночные; их можно перепрыгнуть)
и длины 2 (стены; непроходимы). Края коридора также непроходимы.
Свободная клетка загрязнена с вероятностью rho. Робот стартует в случайной
свободной клетке со случайным направлением. Запас хода (заряд батареи)
T = ceil(tau * n_reach) тактов, где n_reach — число клеток, достижимых из старта:
чем больше помещение, тем больше заряд, но он ограничен.

Для пакетного моделирования набор сред хранится в массивах одинаковой ширины
W = L_max + 4: по две клетки-препятствия добавлены с каждого края, поэтому
индексы pos +- 1 и pos +- 2 всегда допустимы, а край ведёт себя как стена.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np

PAD = 2


@dataclass
class EnvConfig:
    L_min: int = 30
    L_max: int = 60
    mean_gap: float = 3.0       # средняя длина свободного промежутка между группами препятствий
    p_wall: float = 0.2         # доля групп длины 2 (стен) среди групп препятствий
    rho: float = 0.5            # вероятность загрязнения свободной клетки
    tau: float = 2.5            # тактов на достижимую клетку: T = ceil(tau * n_reach)
    min_reach: int = 6          # минимальный размер достижимой области

    def to_dict(self):
        return asdict(self)


@dataclass
class EnvSet:
    """Набор из N сред в выровненных массивах."""
    obst: np.ndarray      # (N, W) bool — препятствие (включая края)
    dirt: np.ndarray      # (N, W) bool — грязь
    reach: np.ndarray     # (N, W) bool — клетка достижима из старта
    pos: np.ndarray       # (N,) стартовая клетка (индекс в выровненном массиве)
    dir: np.ndarray       # (N,) стартовое направление, +1 или -1
    T: np.ndarray         # (N,) число тактов
    L: np.ndarray         # (N,) длина коридора
    R: np.ndarray         # (N,) число загрязнённых достижимых клеток (> 0)

    @property
    def n(self) -> int:
        return self.obst.shape[0]

    @property
    def width(self) -> int:
        return self.obst.shape[1]

    def subset(self, idx) -> "EnvSet":
        return EnvSet(*(getattr(self, f)[idx] for f in
                        ("obst", "dirt", "reach", "pos", "dir", "T", "L", "R")))

    def save(self, path: str) -> None:
        np.savez_compressed(path, **{f: getattr(self, f) for f in
                                     ("obst", "dirt", "reach", "pos", "dir", "T", "L", "R")})

    @staticmethod
    def load(path: str) -> "EnvSet":
        z = np.load(path)
        return EnvSet(*(z[f] for f in ("obst", "dirt", "reach", "pos", "dir", "T", "L", "R")))


def _layout(rng: np.random.Generator, L: int, cfg: EnvConfig) -> np.ndarray:
    """Чередование свободных промежутков (длина ~ Geom, >= 1) и групп препятствий."""
    cells = np.zeros(L, dtype=bool)
    i = rng.geometric(1.0 / cfg.mean_gap)          # первый свободный промежуток
    while i < L:
        k = 2 if rng.random() < cfg.p_wall else 1
        cells[i:i + k] = True
        i += k + rng.geometric(1.0 / cfg.mean_gap)
    return cells


def reachable(obst: np.ndarray, start: int) -> np.ndarray:
    """Множество клеток, достижимых из start шагами на 1 (в свободную клетку)
    и прыжками на 2 (через одиночное препятствие в свободную клетку)."""
    W = obst.size
    seen = np.zeros(W, dtype=bool)
    stack = [start]
    seen[start] = True
    while stack:
        p = stack.pop()
        for d in (-1, 1):
            q = p + d
            if 0 <= q < W and not obst[q] and not seen[q]:
                seen[q] = True
                stack.append(q)
            q2 = p + 2 * d
            if 0 <= q2 < W and obst[q] and not obst[q2] and not seen[q2]:
                seen[q2] = True
                stack.append(q2)
    return seen


def generate(n: int, seed: int, cfg: EnvConfig = EnvConfig()) -> EnvSet:
    rng = np.random.default_rng(seed)
    W = cfg.L_max + 2 * PAD
    obst = np.ones((n, W), dtype=bool)
    dirt = np.zeros((n, W), dtype=bool)
    reach = np.zeros((n, W), dtype=bool)
    pos = np.zeros(n, dtype=np.int64)
    dr = np.zeros(n, dtype=np.int64)
    T = np.zeros(n, dtype=np.int64)
    Ls = np.zeros(n, dtype=np.int64)
    R = np.zeros(n, dtype=np.int64)
    for e in range(n):
        while True:
            L = int(rng.integers(cfg.L_min, cfg.L_max + 1))
            row = np.ones(W, dtype=bool)
            row[PAD:PAD + L] = _layout(rng, L, cfg)
            free = np.nonzero(~row)[0]
            if free.size == 0:
                continue
            s = int(rng.choice(free))
            rc = reachable(row, s)
            if rc.sum() < cfg.min_reach:
                continue
            d = (~row) & (rng.random(W) < cfg.rho)
            if (d & rc).sum() == 0:
                continue
            break
        obst[e], dirt[e], reach[e] = row, d, rc
        pos[e], dr[e] = s, (1 if rng.random() < 0.5 else -1)
        T[e], Ls[e], R[e] = math.ceil(cfg.tau * rc.sum()), L, int((d & rc).sum())
    return EnvSet(obst, dirt, reach, pos, dr, T, Ls, R)


def render(env: EnvSet, e: int) -> str:
    """Текстовое изображение среды: # — препятствие, o — грязь, . — чисто,
    > или < — старт робота и направление."""
    L = int(env.L[e])
    out = []
    for c in range(PAD, PAD + L):
        if c == env.pos[e]:
            out.append(">" if env.dir[e] > 0 else "<")
        elif env.obst[e, c]:
            out.append("#")
        else:
            out.append("o" if env.dirt[e, c] else ".")
    return "".join(out)
