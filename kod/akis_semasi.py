"""Yontemin akis semasi (sonuclar/sekil0_akis.png)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = "#191919", "#666666"
FILL = {"in": "#e6f0fc", "cal": "#fde8dc", "reg": "#d9f4ee", "net": "#fdf1d6", "out": "#efefef"}
EDGE = {"in": "#257de0", "cal": "#f47230", "reg": "#00a888", "net": "#d28e05", "out": "#999999"}

fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.2)
ax.axis("off")


def box(x, y, w, h, text, kind, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)
    return (x, y, w, h)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2))


b_in = box(0.1, 2.0, 1.7, 1.2, "8 drone\neş zamanlı\nkareler\n(1920×1080)", "in")
b_ref = box(2.3, 3.6, 2.2, 1.1, "Referans akışı\nkare 0 + PnP\nkalibrasyonu (H_ref)", "cal")
b_pnp = box(2.3, 0.5, 2.2, 1.1, "Dinamik PnP\n(satranç tahtaları)\nher karede", "cal")
b_reg = box(5.0, 2.0, 2.3, 1.2, "Görüntü kaydı\nSIFT + oran testi +\nsimetrik eşleme +\nRANSAC", "reg")
b_h = box(5.0, 0.3, 2.3, 1.1, "Güven < 0,5 ise\nPnP'ye geri dönüş", "reg")
b_det = box(2.3, 1.85, 2.2, 0.95, "Görüş başına\n2B ayak noktası\nöznitelik haritası", "in")
b_bev = box(7.8, 2.0, 2.0, 1.2, "Perspektif dönüşümü\nH_t = G⁻¹·H_ref\nkuş bakışına taşıma", "net")
b_cnn = box(10.2, 3.3, 2.6, 1.3, "Yığınla + birleştir\nS×Hg×Wg + kapsama +\nönceki kare (zamansal)\nGenişletilmiş CNN", "net")
b_out = box(10.2, 0.6, 2.6, 1.6, "Çıktılar\nBEV ısı haritası → tespit\nKalman + Macar\nalgoritması → izler", "out")

arrow((1.8, 2.35), (2.3, 2.35))
arrow((1.8, 3.05), (5.0, 3.05))
ax.text(3.4, 3.12, "güncel kare t", ha="center", va="bottom", fontsize=8, color=INK2)
arrow((1.8, 3.0), (2.3, 4.1))
arrow((1.8, 2.2), (2.3, 1.05))
arrow((4.5, 4.15), (5.6, 3.2))
arrow((4.5, 1.05), (5.0, 0.85))
arrow((6.15, 1.4), (6.15, 2.0))
arrow((7.3, 2.6), (7.8, 2.6))
ax.annotate("", xy=(7.8, 2.25), xytext=(4.5, 2.2), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, connectionstyle="arc3,rad=0.25"))
arrow((9.8, 2.9), (10.2, 3.7))
arrow((11.5, 3.3), (11.5, 2.2))
ax.text(6.4, 4.75, "İşlem hattı: her karede kalibrasyon + görüntü kaydı + kuş bakışı birleştirme",
        ha="center", fontsize=11, color=INK, fontweight="bold")
fig.savefig(os.path.join(ROOT, "sonuclar", "sekil0_akis.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("tamam")
