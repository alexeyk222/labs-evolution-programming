"""Серии независимых запусков для ЛР1.

Пример:
    python src/experiments.py --config config.json --out results --workers 8

Каждая конфигурация запускается с seed = seed0, seed0+1, ..., seed0+runs-1.
Результаты:
    results/runs.csv        — по одной строке на запуск;
    results/histories.npz   — траектории лучшего значения (для графиков);
    results/config_used.json — фактически использованные параметры.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from problem import CountingObjective, bounds, DIM          # noqa: E402
from ga import GAConfig, run_ga                              # noqa: E402
from baselines import random_search, local_search_fixed, local_search_adaptive  # noqa: E402


def fe_to_target(res, eps: float) -> float:
    hit = np.nonzero(res.history_best <= eps)[0]
    return float(res.history_fe[hit[0]]) if hit.size else float("nan")


def _job(args):
    kind, name, cfg_dict, budget, seed, targets = args
    lo, hi = bounds(DIM)
    obj = CountingObjective()
    if kind == "ga":
        cfg = GAConfig(**cfg_dict)
        res = run_ga(obj, lo, hi, cfg, seed)
    elif name == "RS":
        res = random_search(obj, lo, hi, budget, seed)
    elif name == "LS-fixed":
        res = local_search_fixed(obj, lo, hi, budget, seed)
    elif name == "LS-1/5":
        res = local_search_adaptive(obj, lo, hi, budget, seed)
    else:
        raise ValueError(name)
    assert obj.evaluations == res.evaluations <= budget, (obj.evaluations, res.evaluations)
    row = {
        "config": name, "seed": seed, "best_f": res.best_f,
        "evaluations": res.evaluations, "generations": res.generations,
        "wall_time_s": res.wall_time,
        "best_x": " ".join(f"{v:.6e}" for v in res.best_x),
    }
    for eps in targets:
        row[f"fe_to_{eps:.0e}"] = fe_to_target(res, eps)
    return name, seed, row, res.history_fe, res.history_best, res.history_mean, res.history_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=None, help="переопределить число запусков")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    runs = args.runs or conf["runs"]
    seeds = list(range(conf["seed0"], conf["seed0"] + runs))
    budget = conf["budget_evals"]
    targets = conf["targets"]

    base = GAConfig(max_evals=budget, **conf["base"])
    jobs, used = [], {}
    for exp in conf["experiments"]:
        cfg = replace(base, **exp["override"])
        used[exp["name"]] = cfg.to_dict()
        jobs += [("ga", exp["name"], cfg.to_dict(), budget, s, targets) for s in seeds]
    for bl in conf["baselines"]:
        used[bl["name"]] = {"max_evals": budget}
        jobs += [("bl", bl["name"], None, budget, s, targets) for s in seeds]

    os.makedirs(args.out, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(_job, jobs, chunksize=4))

    rows = [o[2] for o in out]
    with open(os.path.join(args.out, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    hist = {}
    for name, seed, _, fe, best, mean, scale in out:
        hist[f"{name}|{seed}|fe"] = fe
        hist[f"{name}|{seed}|best"] = best
        hist[f"{name}|{seed}|mean"] = mean
        hist[f"{name}|{seed}|scale"] = scale
    np.savez_compressed(os.path.join(args.out, "histories.npz"), **hist)

    with open(os.path.join(args.out, "config_used.json"), "w", encoding="utf-8") as fh:
        json.dump({"seeds": seeds, "budget_evals": budget, "configs": used}, fh,
                  ensure_ascii=False, indent=2)
    print(f"Готово: {len(rows)} запусков -> {args.out}/runs.csv")


if __name__ == "__main__":
    main()
