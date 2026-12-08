"""Пакетное моделирование: M автоматов на N средах одновременно (M*N пар).

Такт моделирования для каждой пары (автомат, среда):
  1) восприятие: d = грязь в текущей клетке, b = клетка впереди непроходима;
  2) вход i = 2d + b; действие a = act[s, i]; новое состояние s' = nxt[s, i];
  3) SUCK убирает грязь (если она есть), FWD сдвигает на 1 (если b = 0),
     TURN меняет направление, JUMP сдвигает на 2, если впереди препятствие,
     а за ним свободная клетка; иначе действие не имеет эффекта.
Пара моделируется T тактов своей среды.
"""
from __future__ import annotations

import numpy as np

from env import EnvSet
from fsm import FSM

SUCK, FWD, TURN, JUMP = range(4)


def pack(machines: list[FSM]) -> tuple[np.ndarray, np.ndarray]:
    k = max(m.K for m in machines)
    act = np.zeros((len(machines), k, 4), dtype=np.int8)
    nxt = np.zeros((len(machines), k, 4), dtype=np.int8)
    for j, m in enumerate(machines):
        act[j, :m.K], nxt[j, :m.K] = m.act, m.nxt
    return act, nxt


def simulate(machines: list[FSM] | None, envs: EnvSet, *, rng=None, n_random: int = 0,
             trace: bool = False):
    """Возвращает словарь:
       share  (M, N) — доля убранной достижимой грязи;
       t_done (M, N) — такт, на котором убрана вся достижимая грязь (inf, если не убрана);
       wasted (M, N) — число тактов без эффекта (неудачные FWD/JUMP, SUCK на чистой клетке);
       states (M, N) — число различных посещённых состояний автомата.
    Если machines is None, моделируется случайная стратегия (n_random повторов на каждой среде)."""
    N, W = envs.n, envs.width
    if machines is None:
        M = n_random
        act = nxt = None
        kmax = 1
    else:
        M = len(machines)
        act, nxt = pack(machines)
        kmax = act.shape[1]
    P = M * N
    mi = np.repeat(np.arange(M), N)
    ei = np.tile(np.arange(N), M)
    obst = envs.obst[ei]
    dirt = envs.dirt[ei] & envs.reach[ei]
    pos = envs.pos[ei].copy()
    dr = envs.dir[ei].copy()
    T = envs.T[ei]
    R = envs.R[ei]
    st = np.zeros(P, dtype=np.int64)
    cleaned = np.zeros(P, dtype=np.int64)
    wasted = np.zeros(P, dtype=np.int64)
    t_done = np.full(P, np.inf)
    visited = np.zeros((P, kmax), dtype=bool)
    visited[:, 0] = True
    ar = np.arange(P)
    hist = [] if trace else None
    for t in range(int(T.max())):
        live = t < T
        d = dirt[ar, pos]
        b = obst[ar, pos + dr]
        if machines is None:
            a = rng.integers(0, 4, size=P)
            ns = st
        else:
            inp = 2 * d + b
            a = act[mi, st, inp]
            ns = nxt[mi, st, inp]
        a = np.where(live, a, -1)
        if trace:
            hist.append((pos.copy(), dr.copy(), st.copy(), a.copy()))
        suck = (a == SUCK) & d
        fwd = (a == FWD) & ~b
        jmp = (a == JUMP) & b & ~obst[ar, pos + 2 * dr]
        noop = ((a == SUCK) & ~d) | ((a == FWD) & b) | ((a == JUMP) & ~jmp)
        dirt[ar[suck], pos[suck]] = False
        cleaned += suck
        wasted += noop
        pos = pos + dr * fwd + 2 * dr * jmp
        dr = np.where(a == TURN, -dr, dr)
        st = np.where(live, ns, st)
        visited[ar, st] = True
        newly = suck & (cleaned == R)
        t_done[newly] = t + 1
    out = {
        "share": (cleaned / R).reshape(M, N),
        "t_done": t_done.reshape(M, N),
        "wasted": wasted.reshape(M, N),
        "states": visited.sum(axis=1).reshape(M, N),
    }
    if trace:
        out["trace"] = hist
    return out


def quality(machines: list[FSM], envs: EnvSet, chunk: int = 64) -> np.ndarray:
    """Средняя доля убранной грязи по средам для каждого автомата."""
    res = []
    for k in range(0, len(machines), chunk):
        res.append(simulate(machines[k:k + chunk], envs)["share"].mean(axis=1))
    return np.concatenate(res)
