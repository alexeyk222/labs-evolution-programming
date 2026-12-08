"""Одиночный запуск ГА с выводом траектории (для демонстрации и проверки).

    python src/run_single.py --seed 29 [--config config.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from problem import CountingObjective, bounds, DIM   # noqa: E402
from ga import GAConfig, run_ga                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--every", type=int, default=25, help="шаг печати поколений")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    cfg = GAConfig(max_evals=conf["budget_evals"], **conf["base"])
    lo, hi = bounds(DIM)
    obj = CountingObjective()
    res = run_ga(obj, lo, hi, cfg, args.seed)
    print(f"seed={args.seed}  d={DIM}  бюджет={cfg.max_evals}  поколений={res.generations}")
    print(f"{'поколение':>9} {'FE':>7} {'лучшее f':>12} {'среднее f':>12} {'s_t':>10}")
    for g in list(range(0, res.generations + 1, args.every)) + [res.generations]:
        print(f"{g:9d} {res.history_fe[g]:7d} {res.history_best[g]:12.4e} "
              f"{res.history_mean[g]:12.4e} {res.history_scale[g]:10.3e}")
    print("x_best =", " ".join(f"{v:.3e}" for v in res.best_x))
    print(f"f(x_best) = {res.best_f:.6e}; вычислений f: {obj.evaluations}; время {res.wall_time:.3f} с")


if __name__ == "__main__":
    main()
