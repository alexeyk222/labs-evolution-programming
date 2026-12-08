"""Простые базовые модели.

* случайная стратегия — действие выбирается равновероятно на каждом такте;
* ручные реактивные правила (один состояние):
    H1-T: грязь -> убрать; впереди свободно -> вперёд; впереди препятствие -> развернуться;
    H1-J: то же, но перед препятствием -> прыжок;
* ручное семейство H-k (k состояний): перед препятствием сделать до k-1 попыток
  прыжка подряд, затем развернуться; после любого другого действия вернуться в q0;
* точный оптимум среди всех 4^4 = 256 автоматов с одним состоянием (перебор).
"""
from __future__ import annotations

import itertools

import numpy as np

from fsm import FSM, from_rules
from sim import quality

D0B0, D0B1, D1B0, D1B1 = range(4)


def hand_turn() -> FSM:
    return from_rules({(0, D0B0): ("FWD", 0), (0, D0B1): ("TURN", 0),
                       (0, D1B0): ("SUCK", 0), (0, D1B1): ("SUCK", 0)})


def hand_jump() -> FSM:
    return from_rules({(0, D0B0): ("FWD", 0), (0, D0B1): ("JUMP", 0),
                       (0, D1B0): ("SUCK", 0), (0, D1B1): ("SUCK", 0)})


def hand_k(k: int) -> FSM:
    """q_s (s < k-1): препятствие -> прыжок, переход в q_{s+1}; q_{k-1}: препятствие -> разворот, q0."""
    if k == 1:
        return hand_turn()
    r = {}
    for s in range(k):
        r[(s, D0B0)] = ("FWD", 0)
        r[(s, D1B0)] = ("SUCK", 0)
        r[(s, D1B1)] = ("SUCK", 0)
        r[(s, D0B1)] = ("JUMP", s + 1) if s < k - 1 else ("TURN", 0)
    return from_rules(r)


def all_one_state() -> list[FSM]:
    return [FSM(np.array([a], dtype=np.int8), np.zeros((1, 4), dtype=np.int8))
            for a in itertools.product(range(4), repeat=4)]


def best_one_state(envs) -> tuple[FSM, float, np.ndarray]:
    ms = all_one_state()
    q = quality(ms, envs)
    i = int(np.argmax(q))
    return ms[i], float(q[i]), q
