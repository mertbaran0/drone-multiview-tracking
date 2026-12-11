"""Adim 3: Rapor sekilleri (sonuclar/*.png)."""
from __future__ import annotations

import json
import os
import pickle
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kalibrasyon import ransac_homography, sift_features, symmetric_ratio_match  # noqa: E402
from metrikler import _assign  # noqa: E402
from render import NSX, NSY, SQ  # noqa: E402
from sahne import drone_zone_centers, scene_configs  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI, SONUC = os.path.join(ROOT, "veri"), os.path.join(ROOT, "sonuclar")
HAM = os.path.join(SONUC, "ham")
R = json.load(open(os.path.join(SONUC, "sonuclar.json"), encoding="utf-8"))

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHODS = ["Statik", "PnP", "Onerilen", "Oracle"]
LABEL = {"Statik": "Statik kalibrasyon", "PnP": "Yalnız PnP", "Onerilen": "Önerilen (PnP + kayıt)",
         "Oracle": "Oracle (gerçek kalibrasyon)"}
COLOR = dict(zip(METHODS, SERIES))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.titlesize": 11, "axes.titleweight": "bold",
})


def save(fig, name):
    fig.savefig(os.path.join(SONUC, name), facecolor="white")
    plt.close(fig)
    print("kaydedildi", name)


# ------------------------------------------------------------------ Sekil 1: sahne yerlesimi
def fig_scene():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, name, title in zip(axes, ["basit", "karmasik"], ["(a) Basit: 15×15 m, 10 yaya", "(b) Karmaşık: 30×30 m, 40 yaya, kolon"]):
        cfg = scene_configs(500)[name]
        sim = np.load(os.path.join(VERI, f"{name}_sim.npz"))
        L = cfg.size
        ax.add_patch(Rectangle((0, 0), L, L, fill=False, ec=INK2, lw=1.2))
        for p in range(sim["peds"].shape[1]):
            ax.plot(sim["peds"][:120, p, 0], sim["peds"][:120, p, 1], color="#b8b8b8", lw=0.7)
        if cfg.column:
            x0, y0, x1, y1, _ = cfg.column
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3a3a3a"))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, "Kolon", color="white", ha="center", va="center", fontsize=8)
        for cx, cy, rot in cfg.boards:
            w, h = ((NSY, NSX) if rot else (NSX, NSY))
            ax.add_patch(Rectangle((cx - w * SQ / 2, cy - h * SQ / 2), w * SQ, h * SQ, fc="white", ec=INK, hatch="xxxx", lw=0.6))
        for s, zc in enumerate(drone_zone_centers(cfg)):
            hz = cfg.zone_half
            ax.add_patch(Rectangle((zc[0] - hz, zc[1] - hz), 2 * hz, 2 * hz, fill=False, ec=SERIES[0], ls="--", lw=0.9))
            ax.plot(sim["C"][:, s, 0], sim["C"][:, s, 1], color=SERIES[0], lw=0.6, alpha=0.8)
            ax.text(zc[0], zc[1] + hz + 0.4, f"D{s + 1}", ha="center", fontsize=8, color=INK)
        ax.set_aspect("equal")
        m = cfg.drone_offset + 2.5
        ax.set_xlim(-m, L + m)
        ax.set_ylim(-m, L + m)
        ax.set_title(title, loc="left")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.text(0.5, -0.02, "Kesikli kare: drone uçuş bölgesi (3 m × 3 m, z = 7–8 m); mavi çizgi: drone yolu; "
             "gri: yaya yörüngeleri (ilk 60 s); taralı: kalibrasyon satranç tahtaları", ha="center", color=INK2, fontsize=9)
    save(fig, "sekil1_sahne.png")


# ------------------------------------------------------------------ Sekil 2: 8 drone gorusu
def fig_views(name, tag):
    fig, axes = plt.subplots(2, 4, figsize=(13, 4.1))
    for s, ax in enumerate(axes.ravel()):
        img = cv2.imread(os.path.join(VERI, "ornek", f"{name}_d{s}_f300.png"), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Kamera {s + 1}", fontsize=9, fontweight="normal")
        ax.axis("off")
    fig.subplots_adjust(wspace=0.03, hspace=0.15)
    save(fig, tag)


# ------------------------------------------------------------------ Sekil 3: goruntu kaydi
def fig_registration():
    ref = cv2.imread(os.path.join(VERI, "ornek", "karmasik_d0_f0.png"), cv2.IMREAD_GRAYSCALE)
    cur = cv2.imread(os.path.join(VERI, "ornek", "karmasik_d0_f300.png"), cv2.IMREAD_GRAYSCALE)
    pr, dr = sift_features(ref)
    pc, dc = sift_features(cur)
    m = symmetric_ratio_match(dc, dr)
    G, inl, c = ransac_homography(pc[m[:, 0]], pr[m[:, 1]], seed=0)
    warped = cv2.warpPerspective(cur, G, (ref.shape[1], ref.shape[0]))
    fig, axes = plt.subplots(1, 4, figsize=(15, 2.6))
    diff_before = np.abs(ref.astype(int) - cur.astype(int))
    valid = cv2.warpPerspective(np.full_like(cur, 255), G, (ref.shape[1], ref.shape[0])) > 0
    diff_after = np.where(valid, np.abs(ref.astype(int) - warped.astype(int)), 0)
    for ax, im, t in zip(axes, [ref, cur, warped], ["(a) Referans kare (t = 0)", "(b) Güncel kare (t = 150 s)",
                                                       f"(c) Hizalanmış kare (c = {c:.2f})"]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.axis("off")
    axes[3].imshow(np.hstack([diff_before[:, ::2], diff_after[:, ::2]]), cmap="magma", vmin=0, vmax=120)
    axes[3].set_title("(d) |fark|: hizalama öncesi / sonrası", fontsize=9.5, loc="left")
    axes[3].axis("off")
    print(f"  kayit ornegi: {len(m)} esleme, {inl.sum()} inlier, c = {c:.3f}, "
          f"fark once {diff_before.mean():.1f}, sonra {diff_after[valid].mean():.1f}")
    save(fig, "sekil3_goruntu_kaydi.png")


# ------------------------------------------------------------------ Sekil 4: izdusum hatasi
def fig_projection_error():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, name, title in zip(axes, ["basit", "karmasik"], ["(a) Basit sahne", "(b) Karmaşık sahne"]):
        d = np.load(os.path.join(HAM, f"e0_{name}.npz"))
        t = np.arange(d["err_Statik"].shape[0]) * 0.5
        for m in ["Statik", "PnP", "Onerilen"]:
            e = d[f"err_{m}"].mean(1)
            ax.plot(t, e, color=COLOR[m], lw=1.6, label=LABEL[m])
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Zaman (s)")
        ax.set_xlim(0, t[-1])
    axes[0].set_ylabel("Ortalama BEV izdüşüm hatası (m, log)")
    axes[0].legend(loc="upper left", fontsize=9, ncol=3, bbox_to_anchor=(0, 1.18))
    save(fig, "sekil4_izdusum_hatasi.png")


# ------------------------------------------------------------------ Sekil 5: BEV isi haritasi + yorungeler
def fig_bev():
    from bev import gt_heatmap
    name = "karmasik"
    cfg = scene_configs(500)[name]
    sim = np.load(os.path.join(VERI, f"{name}_sim.npz"))
    d = np.load(os.path.join(HAM, f"e1_{name}_Onerilen.npz"))
    tr = pickle.load(open(os.path.join(HAM, f"e1_{name}_Onerilen_iz.pkl"), "rb"))
    f0 = 400
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    ext = [0, cfg.size, cfg.size, 0]
    axes[0].imshow(gt_heatmap(sim["peds"][f0], cfg.size), cmap="viridis", extent=ext)
    axes[0].set_title("(a) Gerçek konum ısı haritası", loc="left", fontsize=9.5)
    axes[1].imshow(d["heat"][0], cmap="viridis", extent=ext, vmin=0, vmax=0.5)
    axes[1].set_title("(b) Kestirilen ısı haritası", loc="left", fontsize=9.5)
    # 5 yaya: GT yorungeleri ve en cok eslesen iz
    peds = [0, 7, 14, 21, 28]
    frames = np.arange(400, 500)
    for k, p in enumerate(peds):
        axes[2].plot(sim["peds"][frames, p, 0], sim["peds"][frames, p, 1], color=SERIES[k], lw=2)
        votes = {}
        pts_by_id = {}
        for i, f in enumerate(frames):
            trk = tr["tracks"][i]
            if not trk:
                continue
            hyp = np.array([[t[1], t[2]] for t in trk])
            dd = np.linalg.norm(hyp - sim["peds"][f, p], axis=1)
            j = int(np.argmin(dd))
            if dd[j] <= 0.5:
                votes[trk[j][0]] = votes.get(trk[j][0], 0) + 1
            for t in trk:
                pts_by_id.setdefault(t[0], []).append((t[1], t[2]))
        if votes:
            best = max(votes, key=votes.get)
            pts = np.array(pts_by_id[best])
            axes[3].plot(pts[:, 0], pts[:, 1], color=SERIES[k], lw=2)
    axes[2].set_title("(c) Gerçek yörüngeler (5 yaya)", loc="left", fontsize=9.5)
    axes[3].set_title("(d) Kestirilen izler", loc="left", fontsize=9.5)
    for ax in axes:
        ax.set_xlim(0, cfg.size)
        ax.set_ylim(cfg.size, 0)
        ax.set_aspect("equal")
        ax.grid(False)
        x0, y0, x1, y1, _ = cfg.column
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=ax in axes[2:], color="#3a3a3a", ec="white", lw=0.8, alpha=0.9 if ax in axes[2:] else 0.6))
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    save(fig, "sekil5_bev_cikti.png")


# ------------------------------------------------------------------ Sekil 6-7: ana karsilastirma
def bars(ax, groups, data, methods, ylim=(0, 105)):
    n = len(methods)
    w = 0.8 / n
    x = np.arange(len(groups))
    for k, m in enumerate(methods):
        vals = [data[m]["metrikler"][g]["ort"] for g in groups]
        errs = [data[m]["metrikler"][g]["std"] for g in groups]
        pos = x - 0.4 + w * (k + 0.5)
        ax.bar(pos, vals, w * 0.88, color=COLOR[m], label=LABEL[m], yerr=errs if m == "Onerilen" else None,
               error_kw={"ecolor": INK, "capsize": 2, "lw": 0.8})
        for xx, v in zip(pos, vals):
            ax.text(xx, max(v, 0) + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(*ylim)
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)


def fig_main(name, fname, title):
    data = R["E1"][name]
    lo = min(0, min(data[m]["metrikler"][g]["ort"] for m in METHODS for g in ["MODA", "MOTA"]) - 8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    bars(axes[0], ["MODA", "MODP", "Precision", "Recall"], data, METHODS, (lo, 108))
    axes[0].set_title("(a) Tespit başarımı", loc="left")
    bars(axes[1], ["MOTA", "MOTP", "IDF1", "MT"], data, METHODS, (lo, 108))
    axes[1].set_title("(b) Takip başarımı", loc="left")
    for ax in axes:
        ax.axhline(0, color=AXIS, lw=0.8)
    axes[0].legend(loc="upper left", ncol=4, fontsize=9, bbox_to_anchor=(0, 1.2))
    save(fig, fname)


# ------------------------------------------------------------------ Sekil 8: transfer
def fig_transfer():
    d = R["E2"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
    groups = ["MODA", "MODP", "MOTA", "MOTP"]
    x = np.arange(4)
    for k, (mode, lab) in enumerate([("sifirdan", "Sıfırdan eğitim"), ("on_egitimli", "Ön-eğitimli (karmaşık sahne)")]):
        vals = [d[f"{mode}_50"][g]["ort"] for g in groups]
        errs = [d[f"{mode}_50"][g]["std"] for g in groups]
        pos = x - 0.2 + 0.4 * k
        axes[0].bar(pos, vals, 0.36, color=SERIES[5] if k == 0 else SERIES[0], label=lab, yerr=errs,
                    error_kw={"ecolor": INK, "capsize": 2, "lw": 0.8})
        for xx, v in zip(pos, vals):
            axes[0].text(xx, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, groups)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("%")
    axes[0].grid(axis="x", visible=False)
    axes[0].set_title("(a) Eğitim verisinin %50'si ile", loc="left")
    axes[0].legend(loc="upper left", ncol=2, fontsize=9, bbox_to_anchor=(0, 1.17))
    fr = [10, 25, 50, 100]
    for mode, lab, col in [("sifirdan", "Sıfırdan", SERIES[5]), ("on_egitimli", "Ön-eğitimli", SERIES[0])]:
        for met, ls in [("MODA", "-"), ("MOTA", "--")]:
            v = [d[f"{mode}_{f}"][met]["ort"] for f in fr]
            axes[1].plot(fr, v, ls, color=col, marker="o", ms=5, lw=2, label=f"{lab} – {met}")
    axes[1].axhline(d["dogrudan_aktarim"]["MODA"]["ort"], color=INK2, lw=1, ls=":")
    axes[1].text(10, d["dogrudan_aktarim"]["MODA"]["ort"] - 0.9, "ince ayarsız doğrudan aktarım (MODA)", ha="left", va="top", fontsize=8, color=INK2)
    axes[1].set_xscale("log")
    axes[1].set_xticks(fr, [f"%{f}" for f in fr])
    axes[1].minorticks_off()
    axes[1].set_xlabel("Kullanılan eğitim verisi oranı (360 karenin)")
    axes[1].set_ylabel("%")
    axes[1].set_title("(b) Veri miktarına göre başarım", loc="left")
    axes[1].legend(fontsize=8, ncol=2, loc="lower right")
    save(fig, "sekil8_transfer.png")


# ------------------------------------------------------------------ Sekil 9-10: kamera kaybi
def fig_dropout(metrics, fname, title):
    d = R["E3"]
    rates = ["0.0", "0.25", "0.5", "0.75"]
    xr = [0, 0.25, 0.5, 0.75]
    fig, ax = plt.subplots(figsize=(6.8, 4))
    k = 0
    for name, lab in [("basit", "Basit"), ("karmasik", "Karmaşık")]:
        for met, ls in zip(metrics, ["-", "--"]):
            v = np.array([d[name][r][met]["ort"] for r in rates])
            e = np.array([d[name][r][met]["std"] for r in rates])
            col = SERIES[0] if name == "basit" else SERIES[1]
            ax.errorbar(xr, v, yerr=e, fmt=ls, marker="o", ms=6, color=col, lw=2, capsize=3, label=f"{lab} – {met}")
    ax.set_xticks(xr, ["0\n(8 kamera)", "0.25\n(6)", "0.50\n(4)", "0.75\n(2)"])
    ax.set_xlabel("Kamera düşürme oranı")
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title(title, loc="left")
    save(fig, fname)


def fig_loss():
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for m in METHODS:
        d = np.load(os.path.join(HAM, f"e1_karmasik_{m}.npz"))
        ax.plot(np.arange(1, len(d["loss"]) + 1), d["loss"], color=COLOR[m], lw=2, label=LABEL[m])
    ax.set_xlabel("Epok")
    ax.set_ylabel("Odak kaybı (eğitim)")
    ax.set_title("Karmaşık sahnede eğitim kaybı", loc="left")
    ax.legend(fontsize=8)
    save(fig, "sekil11_egitim_kaybi.png")


if __name__ == "__main__":
    fig_scene()
    fig_views("basit", "sekil2a_gorunumler_basit.png")
    fig_views("karmasik", "sekil2b_gorunumler_karmasik.png")
    fig_registration()
    if "E0" in R:
        fig_projection_error()
    if "E1" in R:
        fig_bev()
        fig_main("basit", "sekil6_basit_sonuclar.png", "Basit sahne")
        fig_main("karmasik", "sekil7_karmasik_sonuclar.png", "Karmaşık sahne")
        fig_loss()
    if "E2" in R:
        fig_transfer()
    if "E3" in R:
        fig_dropout(["MODA", "MODP"], "sekil9_dropout_tespit.png", "Kamera kaybının tespite etkisi")
        fig_dropout(["MOTA", "MOTP"], "sekil10_dropout_takip.png", "Kamera kaybının takibe etkisi")
