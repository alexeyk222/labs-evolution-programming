"""Графики и LaTeX-таблицы для отчёта ЛР1 по результатам experiments.py.

    python src/report_assets.py --results results --figures figures
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style                                         # noqa: E402
from plot_style import PALETTE                            # noqa: E402
from problem import zakharov, LOWER, UPPER, DIM          # noqa: E402

import matplotlib.pyplot as plt                           # noqa: E402

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS_MAIN = 1e-8


# --------------------------------------------------------------------------
def load(results_dir):
    rows = defaultdict(list)
    with open(os.path.join(results_dir, "runs.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["config"]].append(r)
    for k in rows:                                   # пары для парного критерия: по seed
        rows[k].sort(key=lambda r: int(r["seed"]))
    hist = np.load(os.path.join(results_dir, "histories.npz"))
    return rows, hist


def on_grid(fe, val, grid):
    """Ступенчатая интерполяция «лучшее к моменту FE» на общую сетку."""
    idx = np.searchsorted(fe, grid, side="right") - 1
    idx = np.clip(idx, 0, len(fe) - 1)
    return val[idx]


def traj_matrix(hist, name, seeds, grid):
    return np.array([on_grid(hist[f"{name}|{s}|fe"], hist[f"{name}|{s}|best"], grid) for s in seeds])


def num(v, digits=2):
    if v is None or not np.isfinite(v):
        return "---"
    if v == 0:
        return r"\num{0}"
    return rf"\num{{{v:.{digits}e}}}"


def fe_num(v):
    return "---" if not np.isfinite(v) else rf"\num{{{int(round(v))}}}"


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


def pval(p):
    if not np.isfinite(p):
        return "---"
    if p < 1e-4:
        return r"$<\num{e-4}$"
    if p < 0.01:
        return rf"\num{{{p:.1e}}}"
    return rf"\num{{{p:.3f}}}"


# --------------------------------------------------------------------------
def fig_landscape(fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    ax = axes[0]
    g = np.linspace(LOWER, UPPER, 401)
    X, Y = np.meshgrid(g, g)
    Z = zakharov(np.stack([X, Y], axis=-1))
    cs = ax.contourf(X, Y, np.log10(Z + 1e-12), levels=np.arange(-2, 6.01, 0.5), cmap="viridis",
                     extend="both")
    ax.contour(X, Y, np.log10(Z + 1e-12), levels=np.arange(-2, 6.01, 1.0), colors="k",
               linewidths=0.35, alpha=0.6)
    a = np.array([0.5, 1.0])
    a = a / np.linalg.norm(a)
    ax.annotate("", xy=(4 * a[0], 4 * a[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="w", lw=1.2))
    ax.plot(0, 0, marker="*", color="#ffd400", ms=10, mec="k", mew=0.5)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("а) $\\lg f$ при $d=2$; стрелка — направление $\\mathbf{a}$")
    ax.set_aspect("equal")
    ax.grid(False)
    cb = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$\\lg f(\\mathbf{x})$")

    ax = axes[1]
    i = np.arange(1, DIM + 1)
    a = 0.5 * i
    e_a = a / np.linalg.norm(a)
    # ортогональное к a направление: проекция e_1 на ортогональное дополнение
    e1 = np.zeros(DIM)
    e1[0] = 1.0
    e_p = e1 - e1.dot(e_a) * e_a
    e_p /= np.linalg.norm(e_p)
    t = np.linspace(-3, 3, 601)
    ax.semilogy(t, zakharov(np.outer(t, e_a)) + 1e-16, color=PALETTE[1],
                label="вдоль $\\mathbf{a}/\\|\\mathbf{a}\\|$")
    ax.semilogy(t, zakharov(np.outer(t, e_p)) + 1e-16, color=PALETTE[0],
                label="вдоль $\\mathbf{e}_\\perp \\perp \\mathbf{a}$")
    ax.set_xlabel("смещение $t$ от оптимума")
    ax.set_ylabel("$f(t\\,\\mathbf{e})$")
    ax.set_ylim(1e-4, 1e6)
    ax.set_title("б) сечения при $d=7$")
    ax.legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_landscape.pdf"))
    plt.close(fig)


def fig_convergence(hist, seeds, fig_dir):
    name = "GA-base"
    best = np.array([hist[f"{name}|{s}|best"] for s in seeds])
    mean = np.array([hist[f"{name}|{s}|mean"] for s in seeds])
    scale = np.array([hist[f"{name}|{s}|scale"] for s in seeds])
    gen = np.arange(best.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax = axes[0]
    ax.fill_between(gen, best.min(0), best.max(0), color=PALETTE[0], alpha=0.15,
                    label="мин.–макс. по 30 запускам", lw=0)
    ax.fill_between(gen, np.percentile(best, 25, 0), np.percentile(best, 75, 0),
                    color=PALETTE[0], alpha=0.35, label="межквартильный размах", lw=0)
    ax.semilogy(gen, np.median(best, 0), color=PALETTE[0], label="медиана лучшего $f$")
    ax.semilogy(gen, 10 ** np.mean(np.log10(best), 0), color="k", ls=":", lw=1.1,
                label="среднее лучшего $f$ (по $\\lg f$)")
    ax.semilogy(gen, np.median(mean, 0), color=PALETTE[1], ls="--", lw=1.0,
                label="медиана среднего $f$ в популяции")
    ax.set_xlabel("поколение $t$")
    ax.set_ylabel("$f$")
    ax.set_title("а) сходимость базовой конфигурации")
    ax.legend(loc="upper right", fontsize=7.5)
    ax = axes[1]
    ax.fill_between(gen, scale.min(0), scale.max(0), color=PALETTE[2], alpha=0.2, lw=0)
    ax.semilogy(gen, np.median(scale, 0), color=PALETTE[2])
    ax.set_xlabel("поколение $t$")
    ax.set_ylabel("$s_t$")
    ax.set_title("б) масштаб мутации (правило 1/5)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_convergence.pdf"))
    plt.close(fig)


def fig_factors(hist, seeds, conf, fig_dir, budget):
    grid = np.linspace(50, budget, 400)
    groups = [("mutation", "а) масштаб мутации"), ("population", "б) размер популяции"),
              ("selection", "в) вид селекции"), ("crossover", "г) вероятность кроссовера")]
    labels = {e["name"]: e["label"] for e in conf["experiments"]}
    base_label = {"mutation": "адаптивный $s$ (база)", "population": "$\\mu=50$ (база)",
                  "selection": "турнир $k=3$ (база)", "crossover": "$p_c=0.9$ (база)"}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2), sharex=True, sharey=True)
    for ax, (grp, title) in zip(axes.ravel(), groups):
        names = ["GA-base"] + [e["name"] for e in conf["experiments"] if e["group"] == grp]
        for j, name in enumerate(names):
            M = traj_matrix(hist, name, seeds, grid)
            lab = base_label[grp] if name == "GA-base" else labels[name]
            ax.fill_between(grid, np.percentile(M, 25, 0), np.percentile(M, 75, 0),
                            color=PALETTE[j], alpha=0.18, lw=0)
            ax.semilogy(grid, np.median(M, 0), color=PALETTE[j], label=lab)
        ax.set_title(title)
        ax.legend(loc="lower left")
        ax.set_ylim(1e-25, 1e4)
    for ax in axes[1]:
        ax.set_xlabel("число вычислений $f$")
    for ax in axes[:, 0]:
        ax.set_ylabel("лучшее $f$ (медиана, IQR)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_factors.pdf"))
    plt.close(fig)


def fig_baselines(hist, seeds, conf, fig_dir, budget):
    grid = np.linspace(50, budget, 400)
    names = ["GA-base", "RS", "LS-fixed", "LS-1/5"]
    labels = {"GA-base": "ГА (базовая конфигурация)"}
    labels.update({b["name"]: b["label"] for b in conf["baselines"]})
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for j, name in enumerate(names):
        M = traj_matrix(hist, name, seeds, grid)
        ax.fill_between(grid, np.percentile(M, 25, 0), np.percentile(M, 75, 0),
                        color=PALETTE[j], alpha=0.18, lw=0)
        ax.semilogy(grid, np.median(M, 0), color=PALETTE[j], label=labels[name],
                    ls="-" if name != "LS-1/5" else ":")
    ax.set_xlabel("число вычислений $f$")
    ax.set_ylabel("лучшее $f$ (медиана, IQR)")
    ax.legend(loc="lower left")
    ax.set_ylim(1e-25, 1e4)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_baselines.pdf"))
    plt.close(fig)


def fig_boxplot(rows, order, fig_dir):
    data = [np.log10([float(r["best_f"]) for r in rows[n]]) for n in order]
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True,
                    medianprops=dict(color="k"), flierprops=dict(marker=".", ms=3))
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PALETTE[0] if order[j].startswith("GA") else PALETTE[1])
        patch.set_alpha(0.45)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.axvline(np.log10(EPS_MAIN), color="k", ls="--", lw=0.8)
    ax.text(np.log10(EPS_MAIN) + 0.3, len(order) + 0.35, "$\\varepsilon=10^{-8}$", fontsize=8)
    ax.set_xlabel("$\\lg f$ в конце запуска (бюджет 20000 вычислений)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_boxplot.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
def summary(rows, name, budget):
    f = np.array([float(r["best_f"]) for r in rows[name]])
    fe4 = np.array([float(r["fe_to_1e-04"]) for r in rows[name]])
    fe8 = np.array([float(r["fe_to_1e-08"]) for r in rows[name]])
    t = np.array([float(r["wall_time_s"]) for r in rows[name]])
    return {
        "best": f.min(), "mean": f.mean(), "median": np.median(f), "std": f.std(ddof=1),
        "worst": f.max(), "succ": np.mean(f <= EPS_MAIN),
        "fe4": np.nanmedian(fe4) if np.isfinite(fe4).any() else np.nan,
        "fe8": np.nanmedian(fe8) if np.isfinite(fe8).all() else
               (np.nanmedian(np.where(np.isfinite(fe8), fe8, np.inf))
                if np.isfinite(fe8).sum() * 2 > fe8.size else np.nan),
        "time_ms": 1000 * t.mean(), "f": f,
        "fe8_cens": np.where(np.isfinite(fe8), fe8, 2 * budget),
        "evals": int(rows[name][0]["evaluations"]),
        "seeds": np.array([int(r["seed"]) for r in rows[name]]),
    }


def write_tables(rows, conf, used, tab_dir, budget):
    os.makedirs(tab_dir, exist_ok=True)
    order = [e["name"] for e in conf["experiments"]] + [b["name"] for b in conf["baselines"]]
    S = {n: summary(rows, n, budget) for n in order}
    labels = {e["name"]: e["label"] for e in conf["experiments"]}
    labels.update({b["name"]: b["label"] for b in conf["baselines"]})

    # --- сводная таблица
    lines = []
    group_titles = {"base": None, "mutation": "Фактор: масштаб мутации",
                    "population": "Фактор: размер популяции", "selection": "Фактор: селекция",
                    "crossover": "Фактор: вероятность кроссовера"}
    last_group = None
    for e in conf["experiments"]:
        if e["group"] != last_group and group_titles[e["group"]]:
            lines.append(r"\midrule" + "\n" + rf"\multicolumn{{8}}{{l}}{{\textit{{{group_titles[e['group']]}}}}}\\")
        last_group = e["group"]
        s = S[e["name"]]
        lines.append(f"{e['name']} & {num(s['best'])} & {num(s['mean'])} & {num(s['median'])} & "
                     f"{num(s['std'])} & {num(s['worst'])} & {100 * s['succ']:.0f} & {fe_num(s['fe8'])} \\\\")
    lines.append(r"\midrule" + "\n" + r"\multicolumn{8}{l}{\textit{Базовые методы сравнения}}\\")
    for b in conf["baselines"]:
        s = S[b["name"]]
        lines.append(f"{b['name']} & {num(s['best'])} & {num(s['mean'])} & {num(s['median'])} & "
                     f"{num(s['std'])} & {num(s['worst'])} & {100 * s['succ']:.0f} & {fe_num(s['fe8'])} \\\\")
    with open(os.path.join(tab_dir, "tab_summary.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- парное сравнение с базовой конфигурацией: запуск с seed r сопоставляется с запуском
    # GA-base с тем же seed. Итоговое f сравнивается в логарифмическом масштабе
    # (разность lg f -- порядок отношения), число вычислений -- с цензурированием 2B.
    base = S["GA-base"]
    lines, P = [], {}
    for n in order:
        if n == "GA-base":
            continue
        assert np.array_equal(S[n]["seeds"], base["seeds"]), f"{n}: seed не совпадают с GA-base"
        dlg = np.log10(S[n]["f"]) - np.log10(base["f"])
        p_f, sg_f = paired_test(np.log10(S[n]["f"]), np.log10(base["f"]))
        p_t, sg_t = paired_test(S[n]["fe8_cens"], base["fe8_cens"])
        P[n] = (p_f, p_t)
        verdict_f = "н/р" if p_f >= 0.05 else ("лучше" if sg_f < 0 else "хуже")
        verdict_t = "н/р" if p_t >= 0.05 else ("быстрее" if sg_t < 0 else "медленнее")
        dm = round(float(np.median(dlg)), 2)
        dm = "0.00" if dm == 0 else f"{dm:+.2f}"
        lines.append(f"{n} & {labels[n]} & ${dm}$ & {pval(p_f)} & {verdict_f} & {pval(p_t)} & {verdict_t} \\\\")
    with open(os.path.join(tab_dir, "tab_tests.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- время и число вычислений
    lines = []
    for n in order:
        s = S[n]
        lines.append(f"{n} & \\num{{{s['evals']}}} & {fe_num(s['fe4'])} & {fe_num(s['fe8'])} & "
                     f"{s['time_ms']:.1f} \\\\")
    with open(os.path.join(tab_dir, "tab_cost.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # --- лучшая точка базовой конфигурации
    rb = min(rows["GA-base"], key=lambda r: float(r["best_f"]))
    xs = [float(v) for v in rb["best_x"].split()]
    with open(os.path.join(tab_dir, "best_point.tex"), "w", encoding="utf-8") as fh:
        c = [rf"\num{{{v:.2e}}}" for v in xs]
        fh.write(r"\begin{aligned}\mathbf{x}^{*}_{\text{ГА}} = (&" + r",\ ".join(c[:4]) +
                 r",\\ &" + r",\ ".join(c[4:]) + r").\end{aligned}")

    # --- макросы для текста
    def m(name, val):
        return f"\\newcommand{{\\{name}}}{{{val}}}\n"
    with open(os.path.join(tab_dir, "macros.tex"), "w", encoding="utf-8") as fh:
        fh.write(m("BestSeed", rb["seed"]))
        fh.write(m("BestF", num(float(rb["best_f"]))))
        for key, n in [("Base", "GA-base"), ("RS", "RS"), ("LSfix", "LS-fixed"),
                       ("LSad", "LS-1/5"), ("FixA", "GA-fix-s0.05"), ("FixB", "GA-fix-s0.005"),
                       ("MuS", "GA-mu30"), ("MuL", "GA-mu100"), ("KTwo", "GA-k2"),
                       ("KFive", "GA-k5"), ("Rank", "GA-rank"), ("PcSix", "GA-pc0.6"),
                       ("PcZero", "GA-pc0")]:
            s = S[n]
            fh.write(m(f"Med{key}", num(s["median"])))
            fh.write(m(f"Worst{key}", num(s["worst"])))
            fh.write(m(f"Best{key}", num(s["best"])))
            fh.write(m(f"Succ{key}", f"{100 * s['succ']:.0f}"))
            fh.write(m(f"FeE{key}", fe_num(s["fe8"])))
            fh.write(m(f"FeF{key}", fe_num(s["fe4"])))
            fh.write(m(f"Time{key}", f"{s['time_ms']:.1f}"))
        fixb = np.array([float(r["fe_to_1e-04"]) for r in rows["GA-fix-s0.005"]])
        fh.write(m("FixBReachFour", int(np.isfinite(fixb).sum())))
        # p-значения парного сравнения, упоминаемые в тексте
        pc = [p for n in ("GA-pc0.6", "GA-pc0") for p in P[n]]
        fh.write(m("PcMinP", pval(min(pc))))
        fh.write(m("LSadFP", pval(P["LS-1/5"][0])))
        fh.write(m("LSadTP", pval(P["LS-1/5"][1])))
    return order


def write_params(used, tab_dir, budget, d):
    c = used["configs"]["GA-base"]
    rows = [
        ("Размерность задачи", "$d$", f"{d}"),
        ("Область поиска", "$D$", r"$[-5;\,10]^{7}$"),
        ("Размер популяции", r"$\mu$", f"{c['pop_size']}"),
        ("Бюджет вычислений функции (критерий останова)", r"$B$", f"\\num{{{budget}}}"),
        ("Число элитных особей", "$e$", f"{c['n_elite']}"),
        ("Число потомков в поколении", r"$\mu-e$", f"{c['pop_size'] - c['n_elite']}"),
        ("Селекция", "---", f"турнирная, $k={c['tournament_k']}$"),
        ("Вероятность кроссовера", "$p_c$", f"{c['p_crossover']}"),
        ("Параметр распределения SBX", r"$\eta_c$", f"{c['sbx_eta']:g}"),
        ("Вероятность мутации гена", "$p_m$", "$1/d \\approx 0.143$"),
        ("Начальный масштаб мутации", "$s_0$", f"{c['mutation_scale']}"),
        ("Множитель правила 1/5", "$c$", f"{c['adapt_factor']}"),
        ("Целевая доля успешных потомков", r"$\varphi^{*}$", f"{c['target_success']}"),
        ("Границы масштаба", r"$[s_{\min}, s_{\max}]$", r"$[10^{-12};\ 0.5]$"),
        ("Обработка границ", "---", "отражение, затем усечение"),
        ("Инициализация", "---", "равномерно в $D$"),
    ]
    with open(os.path.join(tab_dir, "tab_params.tex"), "w", encoding="utf-8") as fh:
        for a, b, v in rows:
            fh.write(f"{a} & {b} & {v} \\\\\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    plot_style.setup(LAB_DIR)
    os.makedirs(args.figures, exist_ok=True)
    with open(args.config, encoding="utf-8") as fh:
        conf = json.load(fh)
    with open(os.path.join(args.results, "config_used.json"), encoding="utf-8") as fh:
        used = json.load(fh)
    rows, hist = load(args.results)
    seeds = used["seeds"]
    budget = used["budget_evals"]
    tab_dir = os.path.join(args.results, "tables")
    order = write_tables(rows, conf, used, tab_dir, budget)
    write_params(used, tab_dir, budget, conf["dimension"])

    # машиночитаемая сводка
    with open(os.path.join(args.results, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "runs", "best", "mean", "median", "std", "worst",
                    "success_rate_1e-8", "median_fe_to_1e-4", "median_fe_to_1e-8", "mean_time_ms"])
        for n in order:
            s = summary(rows, n, budget)
            w.writerow([n, len(rows[n]), s["best"], s["mean"], s["median"], s["std"], s["worst"],
                        s["succ"], s["fe4"], s["fe8"], s["time_ms"]])

    fig_landscape(args.figures)
    fig_convergence(hist, seeds, args.figures)
    fig_factors(hist, seeds, conf, args.figures, budget)
    fig_baselines(hist, seeds, conf, args.figures, budget)
    fig_boxplot(rows, order, args.figures)
    print("Графики:", sorted(os.listdir(args.figures)))


if __name__ == "__main__":
    main()
