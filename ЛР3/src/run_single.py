"""Одиночный запуск ЭП: печать найденного автомата, качества и траектории на тестовой среде.

    python src/run_single.py --seed 1 [--k-max 6] [--penalty 0.005] [--env 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from env import EnvConfig, generate, render, PAD             # noqa: E402
from ep import EPConfig, run_ep                              # noqa: E402
from fsm import ACTIONS                                      # noqa: E402
from sim import simulate                                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--penalty", type=float, default=None)
    ap.add_argument("--env", type=int, default=0, help="номер тестовой среды для траектории")
    a = ap.parse_args()
    conf = json.load(open(a.config, encoding="utf-8"))
    env_cfg = EnvConfig(**conf["env"])
    cfg = EPConfig(**conf["base"])
    if a.k_max is not None:
        cfg.k_max = a.k_max
    if a.penalty is not None:
        cfg.penalty = a.penalty
    train = generate(conf["n_train"], conf["train_seed0"] + a.seed, env_cfg)
    test = generate(conf["n_test"], conf["test_seed"], env_cfg)
    res = run_ep(train, cfg, a.seed)
    m = res.best
    r = simulate([m], test)
    print(f"seed={a.seed}  K_max={cfg.k_max}  lambda={cfg.penalty}")
    print(f"F = {res.fitness:.4f}, Q_train = {res.q_train:.4f}, состояний = {m.K}, "
          f"время {res.wall_time:.1f} с")
    print(f"Q_test = {r['share'].mean():.4f}, убрано полностью: {np.isfinite(r['t_done']).mean():.1%}")
    print("\nТаблица переходов (действие/следующее состояние):")
    print(m.table())
    e = a.env
    one = test.subset([e])
    tr = simulate([m], one, trace=True)
    print(f"\nТестовая среда {e}: {render(test, e)}  (T = {test.T[e]})")
    print("Обозначения: # — препятствие, o — достижимая грязь, > и < — робот; справа — действие.")
    L = int(test.L[e])
    dirt = (test.dirt[e] & test.reach[e]).copy()
    for t, (pos, dr, st, act) in enumerate(tr["trace"]):
        p = int(pos[0])
        line = ["#" if test.obst[e, c] else ("o" if dirt[c] else ".") for c in range(PAD, PAD + L)]
        line[p - PAD] = ">" if dr[0] > 0 else "<"
        if act[0] == 0:
            dirt[p] = False
        print(f"{t:3d} q{int(st[0])} {''.join(line)}  {ACTIONS[act[0]]}")
    print(f"убрано {tr['share'][0, 0]:.0%}")


if __name__ == "__main__":
    main()
