"""Графики и LaTeX-таблицы для отчёта ЛР2.

    python src/report_assets.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style                                              # noqa: E402
from plot_style import PALETTE                                 # noqa: E402
from instance import load                                      # noqa: E402
from model import cost, violations, rank_histogram, team_sizes  # noqa: E402
from operators import greedy_construct                         # noqa: E402
from exact import relaxed_lsa                                  # noqa: E402

import matplotlib.pyplot as plt                                # noqa: E402

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(LAB, "results")
FIG = os.path.join(LAB, "figures")
TAB = os.path.join(RES, "tables")


def load_runs():
    rows = defaultdict(list)
    with open(os.path.join(RES, "runs.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["config"]].append(r)
    for k in rows:                                   # пары для парного критерия: по seed
        rows[k].sort(key=lambda r: int(r["seed"]))
    return rows


def col(rows, name, key):
    return np.array([float(r[key]) for r in rows[name]])


def on_grid(fe, val, grid):
    idx = np.clip(np.searchsorted(fe, grid, side="right") - 1, 0, len(fe) - 1)
    out = val[idx].astype(float)
    out[grid < fe[0]] = np.inf
    return out


def traj(hist, name, seeds, grid, key="best"):
    return np.array([on_grid(hist[f"{name}|{s}|fe"], hist[f"{name}|{s}|{key}"], grid) for s in seeds])


def run_quantile(M, q):
    """Квантиль уровня q (в процентах) по запускам (ось 0), линейная интерполяция как в
    np.percentile. Значение inf означает, что у запуска ещё нет допустимого решения; такие
    запуски считаются худшими. Квантиль определён, только если обе порядковые статистики,
    между которыми ведётся интерполяция, конечны; иначе возвращается NaN."""
    S = np.sort(M, axis=0)
    h = (S.shape[0] - 1) * q / 100
    lo, hi = int(np.floor(h)), int(np.ceil(h))
    ok = np.isfinite(S[hi])                       # S[lo] <= S[hi], поэтому S[lo] тоже конечно
    out = np.full(S.shape[1:], np.nan)
    out[ok] = S[lo][ok] + (S[hi][ok] - S[lo][ok]) * (h - lo)
    return out


def paired_test(x, base):
    """Двусторонний критерий знаковых рангов Уилкоксона для парных выборок.

    Пара -- запуски двух конфигураций с одним seed. Нулевые разности исключаются; если модули
    оставшихся разностей различны, p-значение вычисляется по точному распределению статистики,
    иначе -- по нормальной аппроксимации с поправкой на совпадающие ранги. Возвращает
    (p, направление): направление (+1 / -1) -- знак разности сумм рангов положительных и
    отрицательных разностей x - base; если все пары совпадают, p = nan.
    """
    d = np.round(np.asarray(x, float) - np.asarray(base, float), 12)
    d = d[d != 0]
    if d.size == 0:
        return np.nan, 0
    exact = np.unique(np.abs(d)).size == d.size
    p = wilcoxon(d, alternative="two-sided", method="exact" if exact else "asymptotic").pvalue
    r = rankdata(np.abs(d))
    return float(p), int(np.sign(r[d > 0].sum() - r[d < 0].sum()))


def dfmt(x):
    """Разность со знаком; целая печатается без дробной части, нулевая -- без знака."""
    x = float(x)
    if x == 0:
        return "0"
    return f"{x:+.0f}" if x == int(x) else f"{x:+.1f}"


def pfmt(p):
    if not np.isfinite(p):
        return "---"
    if p < 1e-4:
        return r"$<\num{e-4}$"
    if p < 0.01:
        return rf"\num{{{p:.1e}}}"
    return rf"\num{{{p:.3f}}}"


# --------------------------------------------------------------------------
def fig_convergence(hist, seeds, budget, opt, labels):
    grid = np.linspace(50, budget, 400)
    panels = [("а) способ учёта ограничений", ["GA-R", "GA-P5", "GA-P50"]),
              ("б) операторы вариации", ["GA-R", "GA-R-M2", "GA-R-M3", "GA-R-1PX"]),
              ("в) базовые методы", ["GA-R", "Greedy-MS", "Rand-R"])]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True)
    for ax, (title, names) in zip(axes, panels):
        for j, n in enumerate(names):
            M = traj(hist, n, seeds, grid)
            med, q1, q3 = (run_quantile(M, q) for q in (50, 25, 75))
            # полоса заливается только там, где определены оба квартиля
            band = np.isfinite(q1) & np.isfinite(q3)
            ax.fill_between(grid, q1, q3, where=band, color=PALETTE[j], alpha=0.15, lw=0)
            ok = np.isfinite(med)
            ax.plot(grid[ok], med[ok], color=PALETTE[j], label=labels[n])
        ax.axhline(opt, color="k", ls="--", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(r"вычисления $\Phi$")
        ax.set_ylim(25, 70)
        ax.legend(loc="upper right", fontsize=6.8)
    axes[0].set_ylabel("лучшая допустимая стоимость")
    axes[0].text(budget * 0.98, opt - 3.2, "оптимум $C^*=30$", ha="right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_convergence.pdf"))
    plt.close(fig)


def fig_feasible(hist, seeds, labels):
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for j, n in enumerate(["GA-P5", "GA-P50", "GA-R"]):
        F = np.array([hist[f"{n}|{s}|feas"] for s in seeds])
        L = min(len(r) for r in F)
        F = np.array([r[:L] for r in F])
        g = np.arange(L)
        ax.fill_between(g, np.percentile(F, 25, 0), np.percentile(F, 75, 0), color=PALETTE[j],
                        alpha=0.15, lw=0)
        ax.plot(g, np.median(F, 0), color=PALETTE[j], label=labels[n])
    ax.set_xlabel("поколение")
    ax.set_ylabel("доля допустимых особей")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_feasible_share.pdf"))
    plt.close(fig)


def fig_box(rows, order, opt):
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    data = [col(rows, n, "best_feasible_cost") for n in order]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True,
                    medianprops=dict(color="k"), showfliers=False)
    rng = np.random.default_rng(0)
    for j, d in enumerate(data):
        bp["boxes"][j].set_facecolor(PALETTE[0] if order[j].startswith("GA") else PALETTE[1])
        bp["boxes"][j].set_alpha(0.35)
        ax.scatter(d, j + 1 + rng.uniform(-0.18, 0.18, d.size), s=6, color="k", alpha=0.6, lw=0)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.axvline(opt, color="k", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([30, 35, 40, 50, 60, 80, 100, 130])
    ax.set_xticklabels(["30", "35", "40", "50", "60", "80", "100", "130"])
    ax.set_xlabel("лучшая допустимая стоимость в конце запуска (логарифмическая шкала)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_boxplot.pdf"))
    plt.close(fig)


def fig_ranks(examples):
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    cats = ["1-й", "2-й", "3-й", "4-й", "вне списка"]
    x = np.arange(len(cats))
    w = 0.8 / len(examples)
    for j, (lab, h) in enumerate(examples):
        ax.bar(x + (j - (len(examples) - 1) / 2) * w, h, width=w, color=PALETTE[j], label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_xlabel("какой по счёту выбор студента удовлетворён")
    ax.set_ylabel("число студентов")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_ranks.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    plot_style.setup(LAB)
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(LAB, "config.json"), encoding="utf-8") as fh:
        conf = json.load(fh)
    with open(os.path.join(RES, "config_used.json"), encoding="utf-8") as fh:
        used = json.load(fh)
    with open(os.path.join(RES, "exact.json"), encoding="utf-8") as fh:
        exact = json.load(fh)
    inst = load(os.path.join(LAB, conf["instance"]))
    rows = load_runs()
    hist = np.load(os.path.join(RES, "histories.npz"))
    seeds, budget, opt = used["seeds"], used["budget_evals"], exact["optimum"]
    order = [e["name"] for e in conf["experiments"]] + [b["name"] for b in conf["baselines"]]
    labels = {e["name"]: e["label"] for e in conf["experiments"]}
    labels.update({b["name"]: b["label"] for b in conf["baselines"]})
    labels["GA-R"] = "ремонт (базовая)"

    # ---------------- сводная таблица
    S = {}
    for n in order:
        c = col(rows, n, "best_feasible_cost")
        fe = col(rows, n, "fe_to_opt")
        S[n] = dict(c=c, best=c.min(), mean=c.mean(), med=np.median(c), std=c.std(ddof=1),
                    worst=c.max(), hit=int(col(rows, n, "hit_opt").sum()),
                    feas=int(col(rows, n, "returned_feasible").sum()),
                    fe=np.nanmedian(fe) if np.isfinite(fe).sum() * 2 >= fe.size else np.nan,
                    fe_c=np.where(np.isfinite(fe), fe, 2 * budget),
                    t=1000 * col(rows, n, "wall_time_s").mean(),
                    gap=np.mean(c - opt), seeds=col(rows, n, "seed"))
    with open(os.path.join(TAB, "tab_summary.tex"), "w", encoding="utf-8") as fh:
        for n in order:
            s = S[n]
            fe = "---" if not np.isfinite(s["fe"]) else rf"\num{{{int(s['fe'])}}}"
            fh.write(f"{n} & {s['best']:.0f} & {s['mean']:.2f} & {s['med']:.1f} & {s['std']:.2f} & "
                     f"{s['worst']:.0f} & {s['feas']}/30 & {s['hit']}/30 & {fe} & {s['t']:.0f} \\\\\n")
    # Парное сравнение с GA-R: запуск с seed r сопоставляется с запуском GA-R с тем же seed.
    base = S["GA-R"]
    P = {}
    with open(os.path.join(TAB, "tab_tests.tex"), "w", encoding="utf-8") as fh:
        for n in order[1:]:
            assert np.array_equal(S[n]["seeds"], base["seeds"]), f"{n}: seed не совпадают с GA-R"
            p1, sg1 = paired_test(S[n]["c"], base["c"])
            p2, sg2 = paired_test(S[n]["fe_c"], base["fe_c"])
            P[n] = (p1, p2)
            v1 = "равны" if not np.isfinite(p1) else (
                "н/р" if p1 >= 0.05 else ("хуже" if sg1 > 0 else "лучше"))
            v2 = "равны" if not np.isfinite(p2) else (
                "н/р" if p2 >= 0.05 else ("медленнее" if sg2 > 0 else "быстрее"))
            dc = dfmt(np.median(S[n]["c"] - base["c"]))
            fh.write(f"{n} & {labels[n]} & ${dc}$ & {pfmt(p1)} & {v1} & {pfmt(p2)} & {v2} \\\\\n")

    # ---------------- примеры решений
    first = np.array([inst.prefs[i, 0] for i in range(inst.n)])
    for i, j in inst.pinned.items():
        first[i] = j
    a_lb, z_lb = relaxed_lsa(inst, set())
    rng = np.random.default_rng(0)
    a_greedy = greedy_construct(inst, np.arange(inst.n), rng)
    a_opt = np.array(exact["optimal_assignment"]) - 1
    best_row = min(rows["GA-R"], key=lambda r: (float(r["best_feasible_cost"]), int(r["seed"])))
    a_ga = np.array([int(v) - 1 for v in best_row["assignment"].split()])
    examples = [("Н1: каждому студенту~--- первый выбор", first),
                ("Н2: оптимум без учёта конфликтов", a_lb),
                ("Д1: жадная эвристика (порядок по номерам)", a_greedy),
                ("Д2: лучшее решение ГА", a_ga)]
    with open(os.path.join(TAB, "tab_examples.tex"), "w", encoding="utf-8") as fh:
        for lab, a in examples:
            v = violations(inst, a)
            fh.write(f"{lab} & {cost(inst, a)[0]:.0f} & {v['over'][0]} & {v['under'][0]} & "
                     f"{v['conflict'][0]} & {v['pinned'][0]} & "
                     f"{'да' if v['total'][0] == 0 else 'нет'} \\\\\n")
    sz_first = team_sizes(inst, first)[0]
    conf_lb = [(p, q) for p, q in inst.conflicts if a_lb[p] == a_lb[q]]

    # ---------------- лучшее решение в терминах предметной области
    with open(os.path.join(TAB, "tab_teams.tex"), "w", encoding="utf-8") as fh:
        for j in range(inst.m):
            mem = [i for i in range(inst.n) if a_ga[i] == j]
            cells = []
            for i in mem:
                r = inst.rank_of(i, j)
                tag = f"S{i + 1:02d}" + (r"$^{\ast}$" if i in inst.pinned else "")
                cells.append(f"{tag}\\,({r if r else '--'})")
            fh.write(f"P{j + 1} & {inst.projects[j]} & {inst.cap_min[j]}--{inst.cap_max[j]} & "
                     f"{len(mem)} & {', '.join(cells)} \\\\\n")
    # данные экземпляра
    with open(os.path.join(TAB, "tab_projects.tex"), "w", encoding="utf-8") as fh:
        firsts = np.bincount(inst.prefs[:, 0], minlength=inst.m)
        anyl = np.bincount(inst.prefs.ravel(), minlength=inst.m)
        for j in range(inst.m):
            fh.write(f"P{j + 1} & {inst.projects[j]} & {inst.cap_min[j]} & {inst.cap_max[j]} & "
                     f"{firsts[j]} & {anyl[j]} \\\\\n")
    with open(os.path.join(TAB, "tab_students.tex"), "w", encoding="utf-8") as fh:
        half = (inst.n + 1) // 2
        def cell(i):
            pin = f"P{inst.pinned[i] + 1}" if i in inst.pinned else ""
            return f"S{i + 1:02d} & " + " & ".join(f"P{j + 1}" for j in inst.prefs[i]) + f" & {pin}"
        for k in range(half):
            right = cell(k + half) if k + half < inst.n else " & & & & & "
            fh.write(cell(k) + " & " + right + " \\\\\n")

    # ---------------- гистограмма рангов
    greedy_best = min(rows["Greedy-MS"], key=lambda r: (float(r["best_feasible_cost"]), int(r["seed"])))
    med_greedy_row = sorted(rows["Greedy-MS"], key=lambda r: float(r["best_feasible_cost"]))[15]
    a_gm = np.array([int(v) - 1 for v in med_greedy_row["assignment"].split()])
    rr = sorted(rows["Rand-R"], key=lambda r: float(r["best_feasible_cost"]))[15]
    a_rr = np.array([int(v) - 1 for v in rr["assignment"].split()])
    fig_ranks([("ГА, ремонт (стоимость 30)", rank_histogram(inst, a_ga)),
               (f"жадная, мультистарт, медианный запуск ({cost(inst, a_gm)[0]:.0f})", rank_histogram(inst, a_gm)),
               (f"жадная, один проход ({cost(inst, a_greedy)[0]:.0f})", rank_histogram(inst, a_greedy)),
               (f"случайный допустимый поиск ({cost(inst, a_rr)[0]:.0f})", rank_histogram(inst, a_rr))])

    # ---------------- макросы
    def m(k, v):
        return f"\\newcommand{{\\{k}}}{{{v}}}\n"
    h_ga = rank_histogram(inst, a_ga)
    with open(os.path.join(TAB, "macros.tex"), "w", encoding="utf-8") as fh:
        fh.write(m("Opt", f"{opt:.0f}"))
        # парное сравнение 1PX с UX по числу вычислений до оптимума (упоминается в тексте)
        d_fe = S["GA-R-1PX"]["fe_c"] - base["fe_c"]
        fh.write(m("OnePXFeP", pfmt(P["GA-R-1PX"][1])))
        fh.write(m("OnePXSlower", int(np.sum(d_fe > 0))))
        fh.write(m("OnePXFaster", int(np.sum(d_fe < 0))))
        fh.write(m("LB", f"{exact['relaxation_lower_bound']:.0f}"))
        fh.write(m("BBnodes", exact["bb_nodes"]))
        fh.write(m("LBconf", exact["relaxation_conflicts_violated"]))
        fh.write(m("GaSeed", best_row["seed"]))
        for k, v in zip(["One", "Two", "Three", "Four", "Out"], h_ga):
            fh.write(m(f"GaRank{k}", int(v)))
        fh.write(m("GreedyOne", f"{cost(inst, a_greedy)[0]:.0f}"))
        fh.write(m("FirstCost", f"{cost(inst, first)[0]:.0f}"))
        fh.write(m("FirstOver", int(violations(inst, first)['over'][0])))
        fh.write(m("FirstUnder", int(violations(inst, first)['under'][0])))
        fh.write(m("FirstSizes", ", ".join(f"{s}" for s in sz_first)))
        fh.write(m("LBconfPairs", ", ".join(f"(S{p + 1:02d}, S{q + 1:02d})" for p, q in conf_lb[:3])))
        for key, n in [("R", "GA-R"), ("PFive", "GA-P5"), ("PFifty", "GA-P50"), ("MTwo", "GA-R-M2"),
                       ("MThree", "GA-R-M3"), ("OnePX", "GA-R-1PX"), ("Greedy", "Greedy-MS"),
                       ("Rand", "Rand-R")]:
            s = S[n]
            fh.write(m(f"Med{key}", f"{s['med']:.0f}" if s["med"] == int(s["med"]) else f"{s['med']:.1f}"))
            fh.write(m(f"Mean{key}", f"{s['mean']:.2f}"))
            fh.write(m(f"Best{key}", f"{s['best']:.0f}"))
            fh.write(m(f"Worst{key}", f"{s['worst']:.0f}"))
            fh.write(m(f"Hit{key}", s["hit"]))
            fh.write(m(f"Fe{key}", "---" if not np.isfinite(s["fe"]) else rf"\num{{{int(s['fe'])}}}"))
            fh.write(m(f"Gap{key}", f"{100 * (s['mean'] - opt) / opt:.1f}"))
        fh.write(m("GreedyBestSeed", greedy_best["seed"]))

    # машиночитаемая сводка
    with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "runs", "best", "mean", "median", "std", "worst",
                    "returned_feasible", "hit_optimum", "median_fe_to_optimum", "mean_time_ms"])
        for n in order:
            s = S[n]
            w.writerow([n, 30, s["best"], s["mean"], s["med"], s["std"], s["worst"], s["feas"],
                        s["hit"], s["fe"], s["t"]])

    fig_convergence(hist, seeds, budget, opt, labels)
    fig_feasible(hist, seeds, labels)
    fig_box(rows, order, opt)
    print("ok:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
