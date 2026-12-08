"""Единый стиль графиков. Если доступен tectonic, шрифты CMU (как в отчёте)
извлекаются в каталог .fonts; иначе используется DejaVu Serif."""
from __future__ import annotations

import os
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager                   # noqa: E402

_FONT_FILES = ["cmunrm.otf", "cmunti.otf", "cmunbx.otf"]


def _ensure_cmu(font_dir: str) -> bool:
    os.makedirs(font_dir, exist_ok=True)
    tectonic = shutil.which("tectonic")
    for name in _FONT_FILES:
        path = os.path.join(font_dir, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        if tectonic is None:
            return False
        with open(path, "wb") as fh:
            r = subprocess.run([tectonic, "-X", "bundle", "cat", name], stdout=fh,
                               stderr=subprocess.DEVNULL, check=False)
        if r.returncode != 0 or os.path.getsize(path) == 0:
            os.remove(path)
            return False
    for name in _FONT_FILES:
        font_manager.fontManager.addfont(os.path.join(font_dir, name))
    return True


def setup(lab_dir: str) -> None:
    family = "CMU Serif" if _ensure_cmu(os.path.join(lab_dir, ".fonts")) else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": family,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": family == "CMU Serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "lines.linewidth": 1.4,
    })


PALETTE = ["#1f4e79", "#c0504d", "#4f8f3a", "#8064a2", "#d08a2c", "#3a8f8f", "#7f7f7f"]
