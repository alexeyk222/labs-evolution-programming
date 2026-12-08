"""Графики, LaTeX-таблицы и макросы для отчёта ЛР3.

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
from env import EnvSet, PAD, render                            # noqa: E402
from fsm import FSM, ACTIONS                                   # noqa: E402
from sim import simulate, quality                              # noqa: E402
from env import EnvConfig, generate                            # noqa: E402
import baselines as bl                                         # noqa: E402

import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.patches import Rectangle                       # noqa: E402

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(LAB, "results")
FIG = os.path.join(LAB, "figures")
TAB = os.path.join(RES, "tables")

IN_TEX = (r"$\bar d\bar b$", r"$\bar d b$", r"$d\bar b$", r"$d b$")
ACT_TEX = ("S", "F", "T", "J")


def load_runs():
    rows = defaultdict(list)
    with open(os.path.join(RES, "runs.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["config"]].append(r)
    for k in rows:
        rows[k].sort(key=lambda r: int(r["run"]))
    return rows


def col(rows, name, key):
    return np.array([float(r[key]) for r in rows[name]])


def on_grid(fe, val, grid):
    idx = np.clip(np.searchsorted(fe, grid, side="right") - 1, 0, len(fe) - 1)
    out = val[idx].astype(float)
    out[grid < fe[0]] = np.nan
    return out


def traj(hist, name, runs, grid, key):
    return np.array([on_grid(hist[f"{name}|{r}|fe"], hist[f"{name}|{r}|{key}"], grid) for r in runs])


def paired_test(x, base):
    """Двусторонний критерий знаковых рангов Уилкоксона для парных выборок.

    Пара -- запуски двух конфигураций с одним номером r (один seed и один обучающий набор).
    Нулевые разности исключаются; если модули оставшихся разностей различны, p-значение
    вычисляется по точному распределению статистики, иначе -- по нормальной аппроксимации
    с поправкой на совпадающие ранги. Возвращает (p, направление, число ненулевых разностей);
    направление (+1 / -1) -- знак разности сумм рангов положительных и отрицательных
    разностей; если все пары совпадают, p = nan.
    """
    d = np.round(np.asarray(x, float) - np.asarray(base, float), 12)
    d = d[d != 0]
    if d.size == 0:
        return np.nan, 0, 0
    exact = np.unique(np.abs(d)).size == d.size
    p = wilcoxon(d, alternative="two-sided", method="exact" if exact else "asymptotic").pvalue
    r = rankdata(np.abs(d))
    return float(p), int(np.sign(r[d > 0].sum() - r[d < 0].sum())), int(d.size)


def dfmt(x):
    """Разность со знаком, округлённая до 0.001; нулевая печатается без знака."""
    r = round(float(x), 3)
    return "0.000" if r == 0 else f"{r:+.3f}"


def pfmt(p):
    if not np.isfinite(p):
        return "---"
    if p < 1e-4:
        return r"$<\num{e-4}$"
    if p < 0.01:
        return rf"\num{{{p:.1e}}}"
    return rf"\num{{{p:.3f}}}"


def median_run(rows, name, key="q_test"):
    """Номер запуска с медианным (нижним медианным) значением key."""
    v = col(rows, name, key)
    order = np.argsort(v, kind="stable")
    return int(rows[name][order[(len(v) - 1) // 2]]["run"])


# ------------------------------------------------------------------ автомат в LaTeX
def fsm_table(m: FSM) -> str:
    lines = []
    for s in range(m.K):
        cells = [rf"\texttt{{{ACTIONS[m.act[s, i]]}}}\,/\,$q_{{{m.nxt[s, i]}}}$" for i in range(4)]
        lines.append(rf"$q_{{{s}}}$ & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def fsm_tikz(m: FSM, radius: float = 2.6) -> str:
    """Диаграмма переходов: вершины — состояния, дуги — переходы с метками
    «вход/действие»; переходы между одной парой состояний объединены."""
    K = m.K
    if K == 1:
        pos = [(0.0, 0.0)]
    elif K == 2:
        pos = [(0.0, 0.0), (4.6, 0.0)]
    else:
        ang = [90 + 360 * k / K for k in range(K)]
        pos = [(radius * np.cos(np.radians(a)), radius * np.sin(np.radians(a))) for a in ang]
    edges = defaultdict(list)
    for s in range(K):
        for i in range(4):
            edges[(s, int(m.nxt[s, i]))].append(f"{IN_TEX[i]}/{ACT_TEX[m.act[s, i]]}")
    out = [r"\begin{tikzpicture}[>=Stealth, node distance=2cm, every node/.style={font=\footnotesize},",
           r"  st/.style={circle, draw, thick, minimum size=9mm, inner sep=0pt},",
           r"  lab/.style={fill=white, inner sep=1pt, align=center, font=\scriptsize}]"]
    for s, (x, y) in enumerate(pos):
        style = "st, double" if s == 0 else "st"
        out.append(rf"\node[{style}] (q{s}) at ({x:.2f},{y:.2f}) {{$q_{s}$}};")
    out.append(r"\draw[->, thick] ($(q0.west)+(-0.7,0)$) -- (q0.west);")
    cx = np.mean([p[0] for p in pos])
    cy = np.mean([p[1] for p in pos])
    for (s, t), labs in edges.items():
        text = r"\\".join(labs)
        if s == t:
            x, y = pos[s]
            if K == 1:
                d = "above"
            else:
                vx, vy = x - cx, y - cy
                if abs(vy) >= abs(vx):
                    d = "above" if vy > 0 else "below"
                else:
                    d = "right" if vx > 0 else "left"
            out.append(rf"\path[->] (q{s}) edge[loop {d}, looseness=6] node[lab, {d}] {{{text}}} (q{s});")
        else:
            bend = "bend left=18" if (t, s) in edges else "bend left=8"
            out.append(rf"\path[->] (q{s}) edge[{bend}] node[lab, pos=0.5] {{{text}}} (q{t});")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ графики
def fig_traces(test: EnvSet, sols: dict, e: int):
    """Пространственно-временная диаграмма для одной тестовой среды."""
    L = int(test.L[e])
    lo, hi = PAD, PAD + L
    fig, axes = plt.subplots(1, len(sols), figsize=(6.6, 3.6), sharey=True)
    for ax, (title, m) in zip(axes, sols.items()):
        r = simulate([m], test.subset([e]), trace=True)
        T = len(r["trace"])
        for c in range(lo, hi):
            if test.obst[e, c]:
                ax.add_patch(Rectangle((c - lo - 0.5, -0.5), 1, T + 1, color="0.35", lw=0))
            elif not test.reach[e, c]:
                ax.add_patch(Rectangle((c - lo - 0.5, -0.5), 1, T + 1, color="0.88", lw=0))
        dirt = test.dirt[e] & test.reach[e]
        ax.scatter(np.nonzero(dirt[lo:hi])[0], np.full(int(dirt.sum()), -1.6), marker="v",
                   s=9, color=PALETTE[4], clip_on=False, zorder=3)
        pos = np.array([h[0][0] for h in r["trace"]]) - lo
        act = np.array([h[3][0] for h in r["trace"]])
        ax.plot(pos, np.arange(T), color=PALETTE[0], lw=1.0)
        sk = act == 0
        ax.scatter(pos[sk], np.arange(T)[sk], s=7, color=PALETTE[1], zorder=3)
        ax.set_xlim(-0.5, L - 0.5)
        ax.set_ylim(T, -2.5)
        share = r["share"][0, 0]
        ax.set_title(f"{title}\nубрано {share:.0%}", fontsize=9)
        ax.set_xlabel("клетка")
        ax.grid(False)
    axes[0].set_ylabel("такт")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_traces.pdf"))
    plt.close(fig)


def fig_convergence(hist, runs, budget):
    grid = np.linspace(50, budget, 200)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axes[0]
    for j, (n, lab) in enumerate([("EP-base", "ЭП, переменная структура"),
                                  ("EP-fixed", "ЭП, фиксированная структура"),
                                  ("RS", "случайный поиск")]):
        Y = traj(hist, n, runs, grid, "f")
        ax.plot(grid, np.nanmedian(Y, 0), color=PALETTE[j], label=lab)
        ax.fill_between(grid, *np.nanpercentile(Y, [25, 75], 0), color=PALETTE[j], alpha=0.18, lw=0)
    ax.set_xlabel("вычисления $F$")
    ax.set_ylabel(r"лучшее $F$ (обучение)")
    ax.set_title("а) пригодность лучшего автомата")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_ylim(0.4, 1.0)
    ax = axes[1]
    for j, (n, lab) in enumerate([("EP-L0", r"$\lambda=0$"), ("EP-base", r"$\lambda=0.005$"),
                                  ("EP-L02", r"$\lambda=0.02$"), ("EP-L05", r"$\lambda=0.05$")]):
        Y = traj(hist, n, runs, grid, "mc")
        ax.plot(grid, np.nanmedian(Y, 0), color=PALETTE[j], label=lab)
        ax.fill_between(grid, *np.nanpercentile(Y, [25, 75], 0), color=PALETTE[j], alpha=0.15, lw=0)
    ax.set_xlabel("вычисления $F$")
    ax.set_ylabel("среднее число состояний")
    ax.set_title("б) сложность автоматов в популяции")
    ax.set_ylim(0.8, 6.4)
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_convergence.pdf"))
    plt.close(fig)


def pareto_front(c, q):
    order = np.lexsort((-q, c))
    front, best = [], -np.inf
    for i in order:
        if q[i] > best + 1e-12:
            front.append(i)
            best = q[i]
    return np.array(front)


def fig_tradeoff(rows, base, configs):
    allc = np.concatenate([col(rows, n, "complexity") for n in configs])
    allq = np.concatenate([col(rows, n, "q_test") for n in configs])
    c, q = allc, allq
    f = pareto_front(c, q)
    cmax = int(c.max())
    hk = np.arange(1, 7)
    hq = np.array([base["H1-J"]["q_test"]] + [base[f"H-{k}"]["q_test"] for k in range(2, 7)])
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.17, 0.17, c.size)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, zoom in zip(axes, (False, True)):
        sel = c >= 3 if zoom else np.ones(c.size, bool)
        ax.scatter(c[sel] + jit[sel], q[sel], s=8, alpha=0.45, color=PALETTE[0], lw=0,
                   label=f"решения ЭП ({c.size} запусков)")
        ff = f[c[f] >= 3] if zoom else f
        ax.step(c[ff], q[ff], where="post", color=PALETTE[1], lw=1.1, ls="--",
                label="недоминируемые решения ЭП")
        hs = hk >= 3 if zoom else np.ones(hk.size, bool)
        ax.plot(hk[hs], hq[hs], "s-", color="0.2", ms=3.5, lw=0.9, label="ручное семейство H-$k$")
        ax.set_xlabel("число достижимых состояний $c$")
        if zoom:
            ax.set_xlim(2.5, cmax + 0.5)
            ax.set_xticks(range(3, cmax + 1))
            ax.set_ylim(0.88, 1.0)
            ax.set_title("б) область $c \\geq 3$")
        else:
            ax.axhline(base["Random"]["q_test"], color="0.5", lw=0.8, ls=":")
            ax.text(cmax + 0.4, base["Random"]["q_test"] + 0.015, "случайная стратегия",
                    ha="right", fontsize=7)
            ax.set_xlim(0.5, cmax + 0.5)
            ax.set_xticks(range(1, cmax + 1))
            ax.set_ylim(0.15, 1.02)
            ax.set_ylabel(r"$Q_{\mathrm{test}}$")
            ax.set_title("а) все решения")
            ax.legend(loc="center right", fontsize=6.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_tradeoff.pdf"))
    plt.close(fig)
    return c, q, f


def fig_box(rows, order, base):
    data = [col(rows, n, "q_test") for n in order]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    y = np.arange(len(order))[::-1]
    bp = ax.boxplot(data, positions=y, orientation="horizontal", widths=0.55, patch_artist=True,
                    medianprops=dict(color="k", lw=1.2), flierprops=dict(ms=2.5))
    for p in bp["boxes"]:
        p.set_facecolor("#9fb3c8")
        p.set_alpha(0.8)
    rng = np.random.default_rng(1)
    for yi, d in zip(y, data):
        ax.scatter(d, yi + rng.uniform(-0.15, 0.15, d.size), s=4, color="k", alpha=0.5, zorder=3)
    ax.axvline(base["H-4"]["q_test"], color=PALETTE[1], ls="--", lw=0.9,
               label="ручная стратегия H-4")
    ax.axvline(base["H1-J"]["q_test"], color="0.4", ls=":", lw=0.9,
               label="оптимум при $c=1$ (перебор)")
    ax.legend(loc="center left", bbox_to_anchor=(0.36, 0.55), fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_ylim(-0.8, len(order) - 0.1)
    ax.set_xlabel(r"доля убранной грязи на тестовом наборе $Q_{\mathrm{test}}$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_boxplot.pdf"))
    plt.close(fig)


def fig_generalization(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    cfgs = [("EP-N20", 20), ("EP-N50", 50), ("EP-base", 100), ("EP-N200", 200)]
    for j, (n, N) in enumerate(cfgs):
        ax.scatter(col(rows, n, "q_train"), col(rows, n, "q_test"), s=10, color=PALETTE[j],
                   label=rf"$N_{{\mathrm{{train}}}}={N}$", alpha=0.75, lw=0)
    ax.plot([0.8, 1.0], [0.8, 1.0], color="k", lw=0.7, ls="--")
    ax.set_xlim(0.94, 1.003)
    ax.set_ylim(0.82, 1.003)
    ax.set_xlabel(r"$Q_{\mathrm{train}}$")
    ax.set_ylabel(r"$Q_{\mathrm{test}}$")
    ax.set_title("а) обучение и тест")
    ax.legend(loc="lower left", fontsize=7)
    ax = axes[1]
    gaps = [col(rows, n, "q_train") - col(rows, n, "q_test") for n, _ in cfgs]
    bp = ax.boxplot(gaps, positions=range(len(cfgs)), widths=0.5, patch_artist=True,
                    medianprops=dict(color="k"), flierprops=dict(ms=2.5))
    for p, c in zip(bp["boxes"], PALETTE):
        p.set_facecolor(c)
        p.set_alpha(0.45)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([str(N) for _, N in cfgs])
    ax.set_xlabel(r"число обучающих сред $N_{\mathrm{train}}$")
    ax.set_ylabel(r"$Q_{\mathrm{train}} - Q_{\mathrm{test}}$")
    ax.set_title("б) разрыв обобщения")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_generalization.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    plot_style.setup(LAB)
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    conf = json.load(open(os.path.join(LAB, "config.json"), encoding="utf-8"))
    rows = load_runs()
    hist = np.load(os.path.join(RES, "histories.npz"))
    fsms = json.load(open(os.path.join(RES, "best_fsms.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(RES, "baselines.json"), encoding="utf-8"))
    test = EnvSet.load(os.path.join(LAB, "data", "test_envs.npz"))
    runs = list(range(1, conf["runs"] + 1))
    budget = conf["base"]["max_evals"]
    order = [e["name"] for e in conf["experiments"]]
    M = {}                                                     # макросы

    # ---------------- сводная таблица
    S = {}
    for n in order:
        q = col(rows, n, "q_test")
        S[n] = dict(q=q, qtr=col(rows, n, "q_train"), c=col(rows, n, "complexity"),
                    full=col(rows, n, "full_test"), t=col(rows, n, "wall_time"),
                    waste=col(rows, n, "wasted_test"), run=col(rows, n, "run"))
    with open(os.path.join(TAB, "tab_summary.tex"), "w", encoding="utf-8") as fh:
        for n in order:
            s = S[n]
            q = s["q"]
            cmin, cmed, cmax = int(s["c"].min()), np.median(s["c"]), int(s["c"].max())
            cm = f"{cmed:.0f}" if cmed == int(cmed) else f"{cmed:.1f}"
            crange = cm if cmin == cmax else f"{cm} ({cmin}--{cmax})"
            fh.write(f"{n} & {q.max():.3f} & {q.mean():.3f} & {np.median(q):.3f} & {q.std(ddof=1):.3f} & "
                     f"{q.min():.3f} & {np.median(s['qtr']):.3f} & {crange} & "
                     f"{100 * np.median(s['full']):.1f} & {s['t'].mean():.1f} \\\\\n")
    B = S["EP-base"]
    labels = {e["name"]: e["label"] for e in conf["experiments"]}

    def verdict(p, sign, equal="равна"):
        if not np.isfinite(p):
            return equal
        return "н/р" if p >= 0.05 else ("выше" if sign > 0 else "ниже")

    # Парное сравнение с EP-base: запуск r каждой конфигурации сопоставляется с запуском r
    # базовой (один seed и один обучающий набор), см. paired_test.
    P = {}
    with open(os.path.join(TAB, "tab_tests.tex"), "w", encoding="utf-8") as fh:
        for n in order[1:]:
            s = S[n]
            assert np.array_equal(s["run"], B["run"]), f"{n}: номера запусков не совпадают с EP-base"
            P[n] = {k: paired_test(s[k], B[k]) for k in ("q", "qtr", "c")}
            p1, sg1, _ = P[n]["q"]
            p2, sg2, _ = P[n]["c"]
            dmed = np.median(s["q"] - B["q"])
            fh.write(f"{n} & {labels[n]} & ${dfmt(dmed)}$ & {pfmt(p1)} & {verdict(p1, sg1)} & "
                     f"{pfmt(p2)} & {verdict(p2, sg2)} \\\\\n")

    # ---------------- базовые модели
    bl_order = [("Random", "случайная стратегия"), ("H1-T", "H1-T: перед препятствием разворот"),
                ("H1-J", "H1-J: перед препятствием прыжок"),
                ("Opt-1(test)", "оптимум среди автоматов с $c=1$ (перебор 256)")] + \
               [(f"H-{k}", f"H-{k}: {w}, затем разворот") for k, w in
                ((2, "одна попытка прыжка"), (3, "до двух попыток прыжка"),
                 (4, "до трёх попыток прыжка"), (5, "до четырёх попыток прыжка"),
                 (6, "до пяти попыток прыжка"))]
    with open(os.path.join(TAB, "tab_baselines.tex"), "w", encoding="utf-8") as fh:
        for k, lab in bl_order:
            b = base[k]
            c = "---" if k == "Random" else str(b["complexity"])
            fh.write(f"{lab} & {c} & {b['q_test']:.3f} & {100 * b['full_test']:.1f} & "
                     f"{100 * b['wasted_test']:.1f} \\\\\n")

    # ---------------- проверка EP-K1 по перебору
    opt1 = base["opt1_train"]
    hit1 = sum(abs(float(r["q_train"]) - opt1[r["run"]]) < 1e-9 for r in rows["EP-K1"])
    M["KOneHit"] = hit1
    M["OptOneTest"] = f"{base['Opt-1(test)']['q_test']:.3f}"
    M["OptOneCount"] = base["Opt-1(test)"]["n_optimal"]
    M["RandQ"] = f"{base['Random']['q_test']:.3f}"
    for k in ("H1-T", "H1-J"):
        M[k.replace("-", "").replace("1", "One") + "Q"] = f"{base[k]['q_test']:.3f}"
    names = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
             8: "Eight", 9: "Nine", 10: "Ten"}
    M["HandOneJWaste"] = f"{100 * base['H1-J']['wasted_test']:.1f}"
    for k in range(2, 7):
        M[f"Hand{names[k]}Q"] = f"{base[f'H-{k}']['q_test']:.3f}"
        M[f"Hand{names[k]}Full"] = f"{100 * base[f'H-{k}']['full_test']:.1f}"
        M[f"Hand{names[k]}Waste"] = f"{100 * base[f'H-{k}']['wasted_test']:.1f}"

    # ---------------- статистика по конфигурациям
    tag = {"EP-base": "Base", "EP-K1": "KOne", "EP-K2": "KTwo", "EP-K3": "KThree", "EP-K4": "KFour",
           "EP-K10": "KTen", "EP-L0": "LZero", "EP-L02": "LTwo", "EP-L05": "LFive",
           "EP-fixed": "Fixed", "EP-N20": "NTwenty", "EP-N50": "NFifty", "EP-N200": "NTwoH",
           "EP-B60k": "BigB", "RS": "RS"}
    for n, t in tag.items():
        s = S[n]
        M[f"{t}Med"] = f"{np.median(s['q']):.3f}"
        M[f"{t}Mean"] = f"{s['q'].mean():.3f}"
        M[f"{t}Best"] = f"{s['q'].max():.3f}"
        M[f"{t}Worst"] = f"{s['q'].min():.3f}"
        M[f"{t}TrMed"] = f"{np.median(s['qtr']):.3f}"
        cmed = np.median(s["c"])
        M[f"{t}CMed"] = f"{cmed:.0f}" if cmed == int(cmed) else f"{cmed:.1f}"
        M[f"{t}CMean"] = f"{s['c'].mean():.2f}"
        M[f"{t}Gap"] = f"{np.median(s['qtr'] - s['q']):.3f}"
        M[f"{t}Full"] = f"{100 * np.median(s['full']):.1f}"
        M[f"{t}Waste"] = f"{100 * np.median(s['waste']):.1f}"
        M[f"{t}Time"] = f"{s['t'].mean():.1f}"
        for k in range(1, 11):
            cnt = int(np.sum(s["c"] == k))
            if cnt:
                M[f"{t}C{names[k]}"] = cnt
    # доля запусков базовой конфигурации, превзошедших ручной H-4 на тесте и на обучении
    M["BaseBeatHFour"] = int(np.sum(B["q"] >= base["H-4"]["q_test"]))
    # парное сравнение с EP-base: p-значения, медиана разности и число запусков,
    # в которых конфигурация лучше (Up) или хуже (Down) EP-base с тем же номером
    for n, t in tag.items():
        if n == "EP-base":
            continue
        M[f"{t}TestP"] = pfmt(P[n]["q"][0])
        M[f"{t}TrainP"] = pfmt(P[n]["qtr"][0])
        M[f"{t}CP"] = pfmt(P[n]["c"][0])
        for key, w in (("q", "Test"), ("qtr", "Train")):
            d = np.round(S[n][key] - B[key], 12)
            M[f"{t}{w}Diff"] = dfmt(np.median(d))
            M[f"{t}{w}Up"] = int(np.sum(d > 0))
            M[f"{t}{w}Down"] = int(np.sum(d < 0))
            M[f"{t}{w}MaxUp"] = f"{d.max():.3f}"
    # EP-B60k: запуски с неизменной пригодностью, в которых лучший автомат заменён
    # нейтральным вариантом (та же F, другое поведение на тесте)
    same_f = np.abs(col(rows, "EP-B60k", "fitness") - col(rows, "EP-base", "fitness")) < 1e-12
    M["BigBSameF"] = int(same_f.sum())
    M["BigBNeutral"] = int(np.sum(same_f & (S["EP-B60k"]["q"] != B["q"])))

    # ---------------- сравнение с ручным семейством на тех же обучающих наборах
    hands = [bl.hand_jump()] + [bl.hand_k(k) for k in range(2, 7)]
    beat_tr, excess = 0, []
    for r in rows["EP-base"]:
        tr = generate(conf["n_train"], conf["train_seed0"] + int(r["run"]), EnvConfig(**conf["env"]))
        hq = quality(hands, tr)
        hf = (hq - conf["base"]["penalty"] * np.arange(6)).max()
        beat_tr += float(r["fitness"]) >= hf - 1e-12
        excess.append(float(r["fitness"]) - hf)
    M["BaseBeatHandTrain"] = int(beat_tr)
    M["BaseHandExcess"] = f"{np.median(excess):.3f}"
    for n, k, t in (("EP-K2", 2, "KTwo"), ("EP-K3", 3, "KThree"), ("EP-K4", 4, "KFour"),
                    ("EP-N200", 4, "NTwoH")):
        M[f"{t}BeatHand"] = int(np.sum(S[n]["q"] >= base[f"H-{k}"]["q_test"]))
    # ---------------- динамика: медиана лучшего F при заданном числе вычислений
    for n, t in (("EP-base", "Base"), ("EP-fixed", "Fixed"), ("RS", "RS")):
        for fe, w in ((1000, "OneK"), (2000, "TwoK"), (5000, "FiveK"), (10000, "TenK"), (20000, "Full")):
            v = traj(hist, n, runs, np.array([fe], float), "f")[:, 0]
            M[f"{t}F{w}"] = f"{np.nanmedian(v):.3f}"
    fe_conv = []
    for r in runs:
        fe_h, f_h = hist[f"EP-base|{r}|fe"], hist[f"EP-base|{r}|f"]
        fe_conv.append(fe_h[np.argmax(f_h >= f_h[-1] - 0.01)])
    M["BaseFeConv"] = rf"\num{{{int(np.median(fe_conv))}}}"
    M["EvalMs"] = f"{1000 * S['EP-base']['t'].mean() / budget:.2f}"
    M["MeanTrainSteps"] = rf"\num{{{int(round(np.mean([generate(conf['n_train'], conf['train_seed0'] + r, EnvConfig(**conf['env'])).T.sum() for r in runs]), -2))}}}"
    k1bad = [r for r in rows["EP-K1"] if float(r["q_test"]) < base["H1-J"]["q_test"] - 1e-9]
    M["KOneOddCount"] = len(k1bad)
    if k1bad:
        M["KOneOddRun"] = k1bad[0]["run"]
        M["KOneOddQ"] = f"{float(k1bad[0]['q_test']):.3f}"

    # ---------------- три (четыре) эволюционировавших решения
    picks = [("EP-K1", "А"), ("EP-K2", "Б"), ("EP-K3", "В"), ("EP-base", "Г")]
    sols = {}
    with open(os.path.join(TAB, "tab_solutions.tex"), "w", encoding="utf-8") as fh:
        for n, letter in picks:
            r = median_run(rows, n)
            m = FSM.from_dict(fsms[f"{n}|{r}"])
            row = next(x for x in rows[n] if int(x["run"]) == r)
            sols[letter] = (n, r, m, row)
            fh.write(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Автомат {letter}: {n}, запуск {r}; "
                     rf"$c = {m.K}$, $Q_{{\mathrm{{train}}}} = {float(row['q_train']):.3f}$, "
                     rf"$Q_{{\mathrm{{test}}}} = {float(row['q_test']):.3f}$}}}} \\" + "\n")
            fh.write(fsm_table(m))
            fh.write(r"\midrule" + "\n" if letter != "Г" else "")
            with open(os.path.join(TAB, f"fsm_{n}.tex"), "w", encoding="utf-8") as g:
                g.write(fsm_tikz(m))
    for letter, (n, r, m, row) in sols.items():
        lt = {"А": "A", "Б": "B", "В": "V", "Г": "G"}[letter]
        M[f"Sol{lt}K"] = m.K
        M[f"Sol{lt}Run"] = r
        M[f"Sol{lt}Q"] = f"{float(row['q_test']):.3f}"
        M[f"Sol{lt}Tr"] = f"{float(row['q_train']):.3f}"
        M[f"Sol{lt}Full"] = f"{100 * float(row['full_test']):.1f}"
        M[f"Sol{lt}Waste"] = f"{100 * float(row['wasted_test']):.1f}"
    json.dump({k: {"config": v[0], "run": v[1], "fsm": v[2].to_dict()} for k, v in sols.items()},
              open(os.path.join(RES, "selected_solutions.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---------------- графики
    machines = {f"{k}: $c={v[2].K}$": v[2] for k, v in sols.items() if k in ("А", "Б", "Г")}
    ms = list(machines.values())
    res = simulate(ms, test)["share"]
    # среда для иллюстрации: средняя длина, решения различаются, лучшее убирает всё
    cand = np.nonzero((res[0] < res[1]) & (res[1] < res[2]) & (res[2] == 1.0)
                      & (test.L <= 40) & (test.reach.sum(1) >= 14))[0]
    e = int(cand[0]) if cand.size else int(np.argmax(res[2] - res[0]))
    M["TraceEnv"] = e
    M["TraceLayout"] = render(test, e).replace("#", r"\#")
    M["TraceL"] = int(test.L[e])
    M["TraceT"] = int(test.T[e])
    M["TraceR"] = int(test.R[e])
    fig_traces(test, machines, e)
    fig_convergence(hist, runs, budget)
    trade_cfgs = ["EP-K1", "EP-K2", "EP-K3", "EP-K4", "EP-base", "EP-K10", "EP-L0", "EP-L02", "EP-L05"]
    c, q, f = fig_tradeoff(rows, base, trade_cfgs)
    with open(os.path.join(TAB, "tab_front.tex"), "w", encoding="utf-8") as fh:
        for i in f:
            fh.write(f"{int(c[i])} & {q[i]:.3f} \\\\\n")
    # медиана Q_test по числу состояний среди всех решений ЭП (из перечисленных конфигураций)
    with open(os.path.join(TAB, "tab_bycomplexity.tex"), "w", encoding="utf-8") as fh:
        for k in sorted(set(c.astype(int))):
            sel = c == k
            hk = base["H1-J"]["q_test"] if k == 1 else base.get(f"H-{k}", {}).get("q_test", np.nan)
            hs = "---" if not np.isfinite(hk) else f"{hk:.3f}"
            fh.write(f"{k} & {int(sel.sum())} & {np.median(q[sel]):.3f} & {q[sel].max():.3f} & {hs} \\\\\n")
    fig_box(rows, order, base)
    fig_generalization(rows)

    # ---------------- сводный CSV
    with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "q_test_best", "q_test_mean", "q_test_median", "q_test_std",
                    "q_test_worst", "q_train_median", "complexity_median", "full_test_median",
                    "wall_time_mean_s"])
        for n in order:
            s = S[n]
            w.writerow([n, s["q"].max(), s["q"].mean(), np.median(s["q"]), s["q"].std(ddof=1),
                        s["q"].min(), np.median(s["qtr"]), np.median(s["c"]),
                        np.median(s["full"]), s["t"].mean()])

    with open(os.path.join(TAB, "macros.tex"), "w", encoding="utf-8") as fh:
        for k, v in M.items():
            if not k.isalpha() or v == "":
                continue
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("ok:", len(M), "макросов; среда для трассы", e)


if __name__ == "__main__":
    main()
