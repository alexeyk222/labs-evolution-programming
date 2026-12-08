"""Конечный автомат Мили — объект эволюции.

Язык представления
------------------
* Входной алфавит: 4 символа, i = 2*d + b, где d — в текущей клетке есть грязь,
  b — клетка впереди непроходима (препятствие или край).
* Выходной алфавит (действия): 0 SUCK — убрать грязь, 1 FWD — шаг вперёд,
  2 TURN — развернуться, 3 JUMP — прыжок на две клетки через препятствие.
* Состояния: 0, ..., K-1; начальное состояние — 0.
* Генотип: две таблицы размера K x 4 — act[s, i] (действие) и nxt[s, i]
  (следующее состояние). Синтаксически корректен, если 1 <= K <= K_max и все
  nxt[s, i] in {0, ..., K-1}. Все операторы мутации сохраняют это свойство.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_IN, N_ACT = 4, 4
ACTIONS = ("SUCK", "FWD", "TURN", "JUMP")
ACT_RU = ("убрать", "вперёд", "развернуться", "прыжок")
INPUTS = ("d=0,b=0", "d=0,b=1", "d=1,b=0", "d=1,b=1")


@dataclass
class FSM:
    act: np.ndarray   # (K, 4) int8
    nxt: np.ndarray   # (K, 4) int8

    @property
    def K(self) -> int:
        return self.act.shape[0]

    def copy(self) -> "FSM":
        return FSM(self.act.copy(), self.nxt.copy())

    def is_valid(self, k_max: int) -> bool:
        return (1 <= self.K <= k_max and self.act.shape == (self.K, N_IN)
                and self.nxt.shape == (self.K, N_IN)
                and bool(np.all((self.act >= 0) & (self.act < N_ACT)))
                and bool(np.all((self.nxt >= 0) & (self.nxt < self.K))))

    def reachable_states(self) -> np.ndarray:
        """Состояния, достижимые из начального по графу переходов (при любых входах)."""
        seen = np.zeros(self.K, dtype=bool)
        seen[0] = True
        stack = [0]
        while stack:
            s = stack.pop()
            for t in self.nxt[s]:
                if not seen[t]:
                    seen[t] = True
                    stack.append(int(t))
        return seen

    def complexity(self) -> int:
        """Мера сложности — число достижимых состояний."""
        return int(self.reachable_states().sum())

    def pruned(self) -> "FSM":
        """Автомат без недостижимых состояний (поведение не меняется)."""
        r = np.nonzero(self.reachable_states())[0]
        remap = -np.ones(self.K, dtype=np.int64)
        remap[r] = np.arange(r.size)
        return FSM(self.act[r].copy(), remap[self.nxt[r]].astype(np.int8))

    def key(self) -> bytes:
        return bytes([self.K]) + self.act.tobytes() + self.nxt.tobytes()

    def to_dict(self):
        return {"act": self.act.tolist(), "nxt": self.nxt.tolist()}

    @staticmethod
    def from_dict(d) -> "FSM":
        return FSM(np.array(d["act"], dtype=np.int8), np.array(d["nxt"], dtype=np.int8))

    def table(self) -> str:
        rows = []
        for s in range(self.K):
            cells = [f"{ACTIONS[self.act[s, i]]}/{self.nxt[s, i]}" for i in range(N_IN)]
            rows.append(f"q{s}: " + "  ".join(f"{INPUTS[i]} -> {c:<8}" for i, c in enumerate(cells)))
        return "\n".join(rows)


def random_fsm(rng: np.random.Generator, K: int) -> FSM:
    return FSM(rng.integers(0, N_ACT, size=(K, N_IN)).astype(np.int8),
               rng.integers(0, K, size=(K, N_IN)).astype(np.int8))


def from_rules(rules: dict) -> FSM:
    """Автомат из словаря {(s, i): (действие, s')}; удобно для ручных стратегий."""
    K = 1 + max(max(s, t) for (s, _), (_, t) in rules.items())
    act = np.zeros((K, N_IN), dtype=np.int8)
    nxt = np.zeros((K, N_IN), dtype=np.int8)
    for (s, i), (a, t) in rules.items():
        act[s, i] = ACTIONS.index(a) if isinstance(a, str) else a
        nxt[s, i] = t
    return FSM(act, nxt)


# ---------------------------------------------------------------- мутации (по Фогелю)
def mut_output(m: FSM, rng, k_max) -> bool:
    """Изменение выходного символа: случайная пара (s, i) получает другое действие."""
    s, i = rng.integers(m.K), rng.integers(N_IN)
    m.act[s, i] = (m.act[s, i] + rng.integers(1, N_ACT)) % N_ACT
    return True


def mut_transition(m: FSM, rng, k_max) -> bool:
    """Изменение перехода: случайная пара (s, i) получает другое следующее состояние."""
    if m.K == 1:
        return False
    s, i = rng.integers(m.K), rng.integers(N_IN)
    m.nxt[s, i] = (m.nxt[s, i] + rng.integers(1, m.K)) % m.K
    return True


def mut_add_state(m: FSM, rng, k_max) -> bool:
    """Добавление состояния: новое состояние K со случайными выходами и переходами
    в {0, ..., K}; один случайный переход существующего состояния перенаправляется
    в новое состояние, иначе оно было бы недостижимо."""
    if m.K >= k_max:
        return False
    K = m.K
    act = np.vstack([m.act, rng.integers(0, N_ACT, size=(1, N_IN))]).astype(np.int8)
    nxt = np.vstack([m.nxt, rng.integers(0, K + 1, size=(1, N_IN))]).astype(np.int8)
    s, i = rng.integers(K), rng.integers(N_IN)
    nxt[s, i] = K
    m.act, m.nxt = act, nxt
    return True


def mut_delete_state(m: FSM, rng, k_max) -> bool:
    """Удаление состояния k != 0. Переходы, ведущие в k, перенаправляются
    в случайные оставшиеся состояния; номера состояний > k уменьшаются на 1."""
    if m.K == 1:
        return False
    k = int(rng.integers(1, m.K))
    keep = np.r_[0:k, k + 1:m.K]
    act, nxt = m.act[keep].copy(), m.nxt[keep].astype(np.int64)
    hit = nxt == k
    nxt[hit] = rng.integers(0, m.K - 1, size=int(hit.sum()))      # уже в новой нумерации
    nxt[~hit & (nxt > k)] -= 1
    m.act, m.nxt = act, nxt.astype(np.int8)
    return True


def mut_initial(m: FSM, rng, k_max) -> bool:
    """Смена начального состояния: состояние k становится начальным. Реализуется
    перенумерацией 0 <-> k, поэтому начальным по-прежнему считается состояние 0."""
    if m.K == 1:
        return False
    k = int(rng.integers(1, m.K))
    perm = np.arange(m.K)
    perm[0], perm[k] = k, 0
    m.act = m.act[perm].copy()
    m.nxt = perm[m.nxt[perm]].astype(np.int8)          # perm — инволюция
    return True


OPERATORS = {
    "output": mut_output,
    "transition": mut_transition,
    "add": mut_add_state,
    "delete": mut_delete_state,
    "initial": mut_initial,
}


def mutate(m: FSM, rng, k_max: int, probs: dict, p_more: float) -> FSM:
    """Копия m после K ~ Geom(1 - p_more) успешных элементарных мутаций.
    Неприменимый оператор (например, добавление при K = K_max) заменяется
    повторным выбором."""
    c = m.copy()
    names = list(probs)
    p = np.array([probs[n] for n in names], dtype=float)
    p /= p.sum()
    while True:
        for _ in range(20):
            if OPERATORS[names[rng.choice(len(names), p=p)]](c, rng, k_max):
                break
        if rng.random() >= p_more:
            return c
