"""Iyilestirme deneylerinin sekilleri (sonuclar/sekil12-14)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grafikler import INK2, SERIES, SONUC, VERI, plt, save  # noqa: E402

IY = json.load(open(os.path.join(SONUC, "iyilestirme.json"), encoding="utf-8"))
CFG_LABEL = {"A": "A: Makale (ayak, zemin)", "B": "B: gövde, zemin", "C": "C: gövde, 3B hacim",
             "D": "D: C + hafıza", "E": "E: ayak + 3B hacim", "F": "F: E + hafıza"}
CFG_COLOR = dict(zip("ABCDEF", SERIES))
E4DIR = os.path.join(SONUC, "e4")


def fig_volume():
    """Ayni test karesi icin A, B, E girdilerinin (tum dronelar toplami) karsilastirmasi."""
    sim = np.load(os.path.join(VERI, "karmasik_sim.npz"))
    gt = sim["peds"][450]
    xa = np.load(os.path.join(E4DIR, "karmasik_A_0_ornek.npz"))["X"].astype(np.float32)
    xb = np.load(os.path.join(E4DIR, "karmasik_B_0_ornek.npz"))["X"].astype(np.float32)
    xe = np.load(os.path.join(E4DIR, "karmasik_E_0_ornek.npz"))["X"].astype(np.float32)
    vol = xe[:40].reshape(8, 5, *xe.shape[1:]).sum(0)[1:]       # hibrit: duzlem 0 ayak, 1-4 govde (Z, G, G)
    panels = [("(a) A: ayak noktası, z = 0", xa[:8].sum(0)), ("(b) B: gövde, z = 0", xb[:8].sum(0)),
              ("(c) E: gövde, z = 1,2 m düzlemi", vol[2]), ("(d) E: 4 gövde düzleminin çarpımı",
                                                               np.prod(vol / (vol.max((1, 2), keepdims=True) + 1e-6), 0) ** 0.25)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, origin="lower", extent=(0, 30, 0, 30), cmap="magma")
        ax.scatter(gt[:, 0], gt[:, 1], s=28, facecolors="none", edgecolors="#00e0a0", linewidths=1.0)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_yticks([0, 10, 20, 30])
        ax.grid(False)
    axes[0].set_ylabel("y (m)")
    for ax in axes:
        ax.set_xlabel("x (m)")
    save(fig, "sekil12_hacim_girdileri.png")


def fig_ablation():
    d = IY["E4"]["karmasik"]
    keys = ["MODA", "MODP", "MOTA", "IDF1"]
    cfgs = [c for c in "ABCDEF" if c in d]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.8 / len(cfgs)
    x = np.arange(len(keys))
    for i, c in enumerate(cfgs):
        m = [d[c]["metrikler"][k]["ort"] for k in keys]
        s = [d[c]["metrikler"][k]["std"] for k in keys]
        ax.bar(x + (i - (len(cfgs) - 1) / 2) * w, m, w * 0.92, yerr=s, color=CFG_COLOR[c], label=CFG_LABEL[c],
               capsize=2, error_kw=dict(ecolor=INK2, lw=0.8))
    lo = min(d[c]["metrikler"][k]["ort"] for c in cfgs for k in keys)
    ax.set_ylim(max(0, lo - 10), 100)
    ax.set_xticks(x, keys)
    ax.set_ylabel("%")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    save(fig, "sekil13_ablasyon.png")


def fig_dropout():
    d = IY["E5"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, ["MODA", "MOTA"]):
        for c in "AEF":
            if c not in d:
                continue
            lv = sorted(d[c], key=float)
            ax.errorbar([100 * float(v) for v in lv], [d[c][v]["metrikler"][k] for v in lv],
                        yerr=[d[c][v]["std"][k] for v in lv], marker="o", ms=5, lw=2, capsize=3,
                        color=CFG_COLOR[c], label=CFG_LABEL[c])
        ax.set_xlabel("Devre dışı drone oranı (%)")
        ax.set_ylabel(f"{k} (%)")
        ax.set_xticks([0, 25, 50, 75])
        ax.set_title(f"({'ab'[['MODA', 'MOTA'].index(k)]}) {k}")
    axes[0].legend(loc="lower left")
    save(fig, "sekil14_iyilestirme_dusurme.png")


if __name__ == "__main__":
    fig_volume()
    fig_ablation()
    fig_dropout()
