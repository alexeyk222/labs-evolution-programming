"""Серии независимых запусков для ЛР2.

    python src/experiments.py --config config.json --out results --workers 8

Перед запусками методом ветвей и границ вычисляется точный оптимум экземпляра
(только для оценки качества; в работе ГА не используется).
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

from instance import load                                  # noqa: E402
from model import cost, violations, rank_histogram        # noqa: E402
from ga import GAConfig, run_ga                            # noqa: E402
from baselines import greedy_multistart, random_repair     # noqa: E402
from exact import branch_and_bound, relaxed_lsa            # noqa: E402

_INST = None


def _init(path):
    global _INST
    _INST = load(path)


def _job(args):
    kind, name, cfg_dict, budget, seed, opt = args
    inst = _INST
    if kind == "ga":
        res = run_ga(inst, GAConfig(**cfg_dict), seed, target=opt)
    elif name == "Greedy-MS":
        res = greedy_multistart(inst, budget, seed, target=opt)
    else:
        res = random_repair(inst, budget, seed, target=opt)
    assert res.evaluations <= budget
    hist = rank_histogram(inst, res.best_feasible) if res.best_feasible is not None else [np.nan] * 5
    row = {
        "config": name, "seed": seed,
        "best_feasible_cost": res.best_feasible_cost,
        "returned_cost": res.returned_cost,
        "returned_violation": res.returned_violation,
        "returned_feasible": int(res.returned_violation == 0),
        "gap_to_opt": res.best_feasible_cost - opt,
        "hit_opt": int(res.best_feasible_cost <= opt),
        "fe_to_opt": res.fe_to_target,
        "evaluations": res.evaluations,
        "repair_failures": res.repair_failures,
        "wall_time_s": res.wall_time,
        "rank1": hist[0], "rank2": hist[1], "rank3": hist[2], "rank4": hist[3], "unranked": hist[4],
        "assignment": " ".join(str(int(v) + 1) for v in res.best_feasible)
                      if res.best_feasible is not None else "",
    }
    return name, seed, row, res.history_fe, res.history_best, res.history_feas_share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    inst = load(conf["instance"])
    runs = args.runs or conf["runs"]
    seeds = list(range(conf["seed0"], conf["seed0"] + runs))
    budget = conf["budget_evals"]

    a_opt, opt, nodes, lb = branch_and_bound(inst)
    a_lb, _ = relaxed_lsa(inst, set())
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "exact.json"), "w", encoding="utf-8") as fh:
        json.dump({"optimum": opt, "bb_nodes": nodes, "relaxation_lower_bound": lb,
                   "relaxation_conflicts_violated": int(violations(inst, a_lb)["conflict"][0]),
                   "optimal_assignment": [int(v) + 1 for v in a_opt],
                   "optimal_rank_histogram": rank_histogram(inst, a_opt).tolist()},
                  fh, ensure_ascii=False, indent=1)
    print(f"Точный оптимум: {opt} (узлов B&B: {nodes}, нижняя граница релаксации: {lb})")

    base = GAConfig(max_evals=budget, **conf["base"])
    jobs, used = [], {}
    for exp in conf["experiments"]:
        cfg = replace(base, **exp["override"])
        used[exp["name"]] = cfg.to_dict()
        jobs += [("ga", exp["name"], cfg.to_dict(), budget, s, opt) for s in seeds]
    for bl in conf["baselines"]:
        used[bl["name"]] = {"max_evals": budget}
        jobs += [("bl", bl["name"], None, budget, s, opt) for s in seeds]

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(conf["instance"],)) as ex:
        out = list(ex.map(_job, jobs, chunksize=2))

    rows = [o[2] for o in out]
    with open(os.path.join(args.out, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    hist = {}
    for name, seed, _, fe, best, feas in out:
        hist[f"{name}|{seed}|fe"] = fe
        hist[f"{name}|{seed}|best"] = best
        hist[f"{name}|{seed}|feas"] = feas
    np.savez_compressed(os.path.join(args.out, "histories.npz"), **hist)
    with open(os.path.join(args.out, "config_used.json"), "w", encoding="utf-8") as fh:
        json.dump({"seeds": seeds, "budget_evals": budget, "optimum": opt, "configs": used},
                  fh, ensure_ascii=False, indent=2)
    print(f"Готово: {len(rows)} запусков -> {args.out}/runs.csv")


if __name__ == "__main__":
    main()
