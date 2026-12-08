"""Одиночный запуск ГА (базовая конфигурация) с выводом составов команд.

    python src/run_single.py --seed 1 [--config config.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from instance import load                         # noqa: E402
from ga import GAConfig, run_ga                   # noqa: E402
from model import describe, rank_histogram, violations   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    inst = load(conf["instance"])
    cfg = GAConfig(max_evals=conf["budget_evals"], **conf["base"])
    res = run_ga(inst, cfg, args.seed)
    a = res.best_feasible
    print(f"seed={args.seed}: лучшая допустимая стоимость {res.best_feasible_cost:.0f}, "
          f"вычислений {res.evaluations}, время {res.wall_time:.2f} с")
    print("нарушения:", {k: int(v[0]) for k, v in violations(inst, a).items()})
    h = rank_histogram(inst, a)
    print(f"выбор №1: {h[0]}, №2: {h[1]}, №3: {h[2]}, №4: {h[3]}, вне списка: {h[4]}")
    for t in describe(inst, a):
        mem = ", ".join(f"{s}({r if r else '-'}){'*' if p else ''}" for s, r, p in t["members"])
        print(f"{t['project']} {t['name']:<30s} [{t['limits'][0]}..{t['limits'][1]}] "
              f"n={len(t['members'])}: {mem}")


if __name__ == "__main__":
    main()
