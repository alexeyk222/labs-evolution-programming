"""Серии запусков ЛР3.

Для запуска r (seed = seed0 + r - 1) обучающий набор сред генерируется из
seed train_seed0 + r; он одинаков во всех конфигурациях с одинаковым N_train
(общие случайные числа). Среды генерируются последовательно одним генератором, поэтому
при другом N_train набор запуска r является начальным отрезком или продолжением того же
набора. Результаты конфигураций при одном r зависимы, и сравнение выполняется парным
критерием (report_assets.paired_test).
Лучший автомат каждого запуска оценивается на отдельном тестовом наборе
(n_test сред, seed test_seed), который не участвует в эволюции.

Результаты: results/runs.csv, results/histories.npz, results/best_fsms.json,
results/baselines.json, results/config_used.json, data/test_envs.npz.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from env import EnvConfig, EnvSet, generate                      # noqa: E402
from ep import EPConfig, random_search, run_ep                   # noqa: E402
from sim import simulate                                         # noqa: E402
import baselines as bl                                           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_metrics(machines, envs: EnvSet) -> dict:
    r = simulate(machines, envs)
    share = r["share"]
    done = np.isfinite(r["t_done"])
    with np.errstate(invalid="ignore"):
        t_rel = np.where(done, r["t_done"] / envs.T[None, :], np.nan)
    return {
        "q_test": share.mean(axis=1),
        "full_test": done.mean(axis=1),                 # доля сред, убранных полностью
        "t_rel_test": np.nanmedian(t_rel, axis=1) if done.any() else np.full(len(machines), np.nan),
        "wasted_test": (r["wasted"] / envs.T[None, :]).mean(axis=1),
        "states_used": r["states"].max(axis=1),
    }


def task(args):
    exp, run, conf = args
    seed = conf["seed0"] + run - 1
    env_cfg = EnvConfig(**conf["env"])
    n_train = exp.get("n_train", conf["n_train"])
    train = generate(n_train, conf["train_seed0"] + run, env_cfg)
    cfg = EPConfig(**{**conf["base"], **exp["override"]})
    algo = random_search if exp.get("algorithm") == "random_search" else run_ep
    res = algo(train, cfg, seed)
    test = EnvSet.load(os.path.join(ROOT, "data", "test_envs.npz"))
    tm = test_metrics([res.best], test)
    row = {
        "config": exp["name"], "run": run, "seed": seed, "n_train": n_train,
        "k_max": cfg.k_max, "penalty": cfg.penalty,
        "fitness": res.fitness, "q_train": res.q_train, "complexity": res.complexity,
        **{k: float(v[0]) for k, v in tm.items()},
        "evaluations": res.evaluations, "wall_time": res.wall_time,
    }
    hist = {"fe": res.history_fe, "f": res.history_best_f, "q": res.history_best_q,
            "c": res.history_best_c, "mc": res.history_mean_c}
    return row, hist, res.best.to_dict()


def baselines(conf, test: EnvSet) -> dict:
    out = {}
    ms = {"H1-T": bl.hand_turn(), "H1-J": bl.hand_jump()}
    for k in range(2, 7):
        ms[f"H-{k}"] = bl.hand_k(k)
    tm = test_metrics(list(ms.values()), test)
    for j, (name, m) in enumerate(ms.items()):
        out[name] = {"complexity": m.complexity(), "fsm": m.to_dict(),
                     **{k: float(v[j]) for k, v in tm.items()}}
    m1, q1, qall = bl.best_one_state(test)
    tm = test_metrics([m1], test)
    out["Opt-1(test)"] = {"complexity": 1, "fsm": m1.to_dict(),
                          "n_optimal": int(np.sum(np.isclose(qall, q1))),
                          **{k: float(v[0]) for k, v in tm.items()}}
    rng = np.random.default_rng(conf["test_seed"] + 1)
    r = simulate(None, test, rng=rng, n_random=10)
    out["Random"] = {"complexity": 0, "q_test": float(r["share"].mean()),
                     "full_test": float(np.isfinite(r["t_done"]).mean()),
                     "wasted_test": float((r["wasted"] / test.T[None, :]).mean())}
    # оптимум среди автоматов с одним состоянием на каждом обучающем наборе (для проверки EP-K1)
    opt1 = {}
    for run in range(1, conf["runs"] + 1):
        train = generate(conf["n_train"], conf["train_seed0"] + run, EnvConfig(**conf["env"]))
        _, q, _ = bl.best_one_state(train)
        opt1[run] = q
    out["opt1_train"] = opt1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="имена конфигураций")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    conf = json.load(open(a.config, encoding="utf-8"))
    if a.runs:
        conf["runs"] = a.runs
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)

    test = generate(conf["n_test"], conf["test_seed"], EnvConfig(**conf["env"]))
    test.save(os.path.join(ROOT, "data", "test_envs.npz"))
    generate(conf["n_train"], conf["train_seed0"] + 1,
             EnvConfig(**conf["env"])).save(os.path.join(ROOT, "data", "train_envs_run1.npz"))

    exps = [e for e in conf["experiments"] if a.only is None or e["name"] in a.only]
    jobs = [(e, r, conf) for e in exps for r in range(1, conf["runs"] + 1)]
    # самые долгие задачи — первыми (равномерная загрузка процессов)
    cost = lambda j: (j[0]["override"].get("max_evals", conf["base"]["max_evals"])
                      * j[0].get("n_train", conf["n_train"]))
    jobs.sort(key=cost, reverse=True)
    t0 = time.time()
    rows, hists, fsms = [], {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for (e, r, _), (row, h, f) in zip(jobs, ex.map(task, jobs, chunksize=1)):
            rows.append(row)
            for k, v in h.items():
                hists[f"{e['name']}|{r}|{k}"] = v
            fsms[f"{e['name']}|{r}"] = f
    print(f"{len(jobs)} запусков за {time.time() - t0:.0f} с")

    with open(os.path.join(a.out, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(a.out, "histories.npz"), **hists)
    json.dump(fsms, open(os.path.join(a.out, "best_fsms.json"), "w", encoding="utf-8"))
    b = baselines(conf, test)
    b["opt1_train"] = {str(k): v for k, v in b["opt1_train"].items()}
    json.dump(b, open(os.path.join(a.out, "baselines.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(conf, open(os.path.join(a.out, "config_used.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
