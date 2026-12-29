"""Tek komutla calisan demo: hareketli 8 drone ile cok-gorus yaya tespiti ve takibi.

Karmasik sahnenin test bolumunu (kare 400-499) cevrimici isler:
  1. Her drone icin dinamik kalibrasyon (PnP referansi + SIFT/RANSAC goruntu kaydi)
  2. Ayak noktasi (z = 0) + govde seridinin 4 yukseklik duzlemine izdusumu (3B hacim, Iyilestirme 1)
  3. BEV fuzyon agi
  4. Iki asamali takip (Iyilestirme 2, kod/iki_asamali.py)
Cikti: sonuclar/demo_<yontem>.mp4 (sol: iki drone goruntusu ve tespit kutulari, sag: kus bakisi
isi haritasi, gercek konumlar, izler ve kimlikler; turuncu halka: agin zayif gordugu ama takibin
surdurdugu kisi). Ayni goruntuler bir pencerede de oynatilir; isleme bitince pencere video dongu
halinde acik kalir (q / ESC: cikis).

Kullanim:
  py kod/demo.py                     # onerilen yontem (ayak + 3B govde hacmi + iki asamali takip)
  py kod/demo.py --yontem A          # makale yontemi (ayak noktasi, Kalman + Macar takibi)
  py kod/demo.py --yontem E          # yalnizca Iyilestirme 1 (3B govde hacmi, Kalman + Macar takibi)
  py kod/demo.py --yontem F          # E + aga verilen hafiza (denendi, onerilmiyor)
  py kod/demo.py --sessiz            # pencere acmadan yalnizca videoyu kaydet
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bev import CELL  # noqa: E402
from deneyler import TRK, load, registration_H  # noqa: E402
from deney_iyilestirme import CONFIGS, CONFIG_NAMES, OUT, TEST, VERI  # noqa: E402
from hacim import assemble_volume, build_volume  # noqa: E402
from hafiza import tracker_prior  # noqa: E402
from iki_asamali import Takip  # noqa: E402
from metrikler import _assign  # noqa: E402
from model import BEVFusionNet, decode, predict  # noqa: E402
from render import SCALE, make_texture, render_view  # noqa: E402
from takip import BEVTracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEV_PX = 720
VIDEO_BOYUT = (1156, 612)                                  # GitHub 10 MB'tan buyuk videoyu sayfada oynatmiyor
SHOW_DRONES = (0, 3)
ONERILEN = "onerilen"                                     # E agi + iki asamali takip
TURUNCU = (0, 140, 255)
ID_COLORS = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242), (172, 127, 238), (23, 138, 0),
             (226, 76, 106), (71, 70, 236)]


def find_model(cname):
    for tag in [f"karmasik_{cname}_{sd}" for sd in (0, 1, 2)]:
        w = os.path.join(VERI, "modeller", f"e4_{tag}.pt")
        j = os.path.join(OUT, f"{tag}.json")
        if os.path.exists(w) and os.path.exists(j):
            return w, json.load(open(j, encoding="utf-8"))["esik"]
    raise FileNotFoundError(f"{cname} icin egitilmis model bulunamadi. Once: py kod/deney_iyilestirme.py calistir")


def bev_panel(heat, gt, tracks, trails, size, zayif=()):
    s = BEV_PX / size
    img = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    img = cv2.resize(img, (BEV_PX, BEV_PX), interpolation=cv2.INTER_NEAREST)
    img = cv2.flip(img, 0)                                    # y yukari

    def px(x, y):
        return int(x * s), int(BEV_PX - y * s)

    for gx in range(0, int(size) + 1, 5):
        cv2.line(img, px(gx, 0), px(gx, size), (60, 60, 60), 1)
        cv2.line(img, px(0, gx), px(size, gx), (60, 60, 60), 1)
    x0, y0, x1, y1 = 12.5, 12.5, 17.5, 17.5
    cv2.rectangle(img, px(x0, y1), px(x1, y0), (200, 200, 200), 2)
    cv2.putText(img, "kolon", px(x0 + 0.6, y0 + 2.2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    for x, y in gt:
        cv2.circle(img, px(x, y), 9, (120, 255, 120), 1, cv2.LINE_AA)
    for tid, x, y in tracks:
        c = ID_COLORS[tid % len(ID_COLORS)]
        tr = trails.get(tid, [])
        for a, b in zip(tr[:-1], tr[1:]):
            cv2.line(img, px(*a), px(*b), c, 2, cv2.LINE_AA)
        cv2.circle(img, px(x, y), 5, c, -1, cv2.LINE_AA)
        if tid in zayif:
            cv2.circle(img, px(x, y), 14, TURUNCU, 2, cv2.LINE_AA)
        cv2.putText(img, str(tid), (px(x, y)[0] + 6, px(x, y)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1,
                    cv2.LINE_AA)
    return img


def drone_panel(tex, cfg, sim, f, s, boxes, rng):
    g = render_view(tex, cfg, sim["R"][f, s], sim["C"][f, s], sim["H"][f, s], sim["peds"][f], rng)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for u1, v1, u2, v2, sc in boxes:
        p1, p2 = (int(u1 * SCALE), int(v1 * SCALE)), (int(u2 * SCALE), int(v2 * SCALE))
        cv2.rectangle(img, p1, p2, (0, int(120 + 135 * sc), 255), 1, cv2.LINE_AA)
        cv2.circle(img, (int(0.5 * (u1 + u2) * SCALE), p2[1]), 2, (0, 0, 255), -1)
    cv2.putText(img, f"Drone {s + 1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


WIN = "Cok-drone yaya takibi (q / ESC: cikis)"


def pencere_acik(key):
    """q / ESC basildiysa ya da pencere kapatildiysa False."""
    if key & 0xFF in (ord("q"), 27):
        return False
    return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) >= 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yontem", default=ONERILEN, choices=[ONERILEN, *CONFIGS],
                    help="onerilen: govde hacmi + iki asamali takip; A-F: ag deneyleri, eski takiple")
    ap.add_argument("--kare", type=int, default=100, help="islenecek test karesi sayisi (en fazla 100)")
    ap.add_argument("--sessiz", action="store_true", help="pencere acma, yalnizca videoyu kaydet")
    ap.add_argument("--goster", action="store_true", help=argparse.SUPPRESS)  # eski surumle uyum
    args = ap.parse_args()
    torch.set_num_threads(4)
    iki = args.yontem == ONERILEN
    ag = "E" if iki else args.yontem
    baslik = "Onerilen: 3B govde + iki asamali takip" if iki else CONFIG_NAMES[ag]
    cc = CONFIGS[ag]
    name = "karmasik"
    print(f"Yontem {args.yontem}: {baslik}")
    cfg, sim, on, matches = load(name)
    with open(os.path.join(VERI, f"{name}_kutu.pkl"), "rb") as fh:
        kutu = pickle.load(fh)
    frames = TEST[:args.kare]
    fr = np.arange(frames[0] - 1, frames[-1] + 1)
    t0 = time.time()
    H = registration_H(on["H_pnp"], matches, fr, seed=0)
    views, covs = build_volume(kutu["dets"], H, cfg.size, fr, cc["feature"], cc["heights"])
    X = assemble_volume(views, covs, fr)[1:]
    print(f"Kalibrasyon + oznitelik hacmi: {time.time() - t0:.1f} s ({len(frames)} kare)")
    wpath, thr = find_model(ag)
    model = BEVFusionNet(X.shape[1] + int(cc["prior"]))
    model.load_state_dict(torch.load(wpath, map_location="cpu"))
    tex = make_texture(cfg)
    rng = np.random.default_rng(0)
    if iki:
        with open(os.path.join(ROOT, "sonuclar", "takip", "ayar.json"), encoding="utf-8") as fh:
            trk = Takip(**json.load(fh))
        thr = 0.05                                             # zayif tespitleri eleme isi takibe birakilir
    else:
        trk = BEVTracker(**TRK[name])
    out_path = os.path.join(ROOT, "sonuclar", f"demo_{args.yontem}.mp4")
    writer = None
    trails, tp, fp, fn = {}, 0, 0, 0
    show, kareler = not args.sessiz, []
    zayif_n, onizleme = 0, False
    if show:
        print("Pencere aciliyor. Cikmak icin pencere seciliyken q veya ESC tusuna basin.")
    for k, f in enumerate(frames):
        x = X[k].astype(np.float32)
        if cc["prior"]:
            x = np.concatenate([x, tracker_prior(trk, cfg.size)[None]], 0)
        heat = predict(model, x[None])[0]
        dets = decode(heat, thr)
        if iki:                                                # son karari takip verir: olcum takip ciktisindan
            tracks = trk.adim(dets)
            dets = np.array([[x, y] for _, x, y in tracks]).reshape(-1, 2)
        else:
            tracks = trk.step(dets[:, :2])
        for tid, tx, ty in tracks:
            trails.setdefault(tid, []).append((tx, ty))
            trails[tid] = trails[tid][-12:]
        gt = sim["peds"][f]
        m, _ = _assign(gt, dets[:, :2])
        tp, fp, fn = tp + len(m), fp + len(dets) - len(m), fn + len(gt) - len(m)
        left = np.vstack([drone_panel(tex, cfg, sim, f, s, kutu["dets"][f][s], rng) for s in SHOW_DRONES])
        zayif = trk.zayif if iki else ()
        right = bev_panel(heat, gt, tracks, trails, cfg.size, zayif)
        canvas = np.hstack([cv2.resize(left, (640, BEV_PX)), right])
        moda = 100 * (1 - (fp + fn) / max(1, tp + fn))
        txt = (f"{baslik} | kare {f} | tespit {len(dets)} / gercek {len(gt)} | "
               f"birikimli MODA %{moda:.1f}")
        if iki:
            txt += " | turuncu halka: zayif tespitten surdurulen kisi"
        cv2.rectangle(canvas, (0, BEV_PX - 30), (canvas.shape[1], BEV_PX), (0, 0, 0), -1)
        cv2.putText(canvas, txt, (10, BEV_PX - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            from gercek_video import VideoYazici
            writer = VideoYazici(os.path.dirname(out_path), os.path.splitext(os.path.basename(out_path))[0],
                                 4, VIDEO_BOYUT)
        writer.write(cv2.resize(canvas, VIDEO_BOYUT, interpolation=cv2.INTER_AREA))
        zayif_n += len(zayif)
        if iki and not onizleme and (k == len(frames) - 1 or (k >= 40 and zayif)):   # README'deki resim
            onizleme = True
            cv2.imencode(".png", canvas)[1].tofile(os.path.join(ROOT, "sonuclar", "demo_onizleme.png"))  # Turkce yol icin
        if show:
            kareler.append(cv2.imencode(".jpg", canvas)[1])
            if k == 0:
                cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WIN, canvas.shape[1], canvas.shape[0])
            cv2.imshow(WIN, canvas)
            if k == 0:
                cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)  # pencere arkada kalmasin
            if not pencere_acik(cv2.waitKey(1)):
                show = False
    writer.release()
    print(f"Test MODA: %{100 * (1 - (fp + fn) / max(1, tp + fn)):.1f} (TP {tp}, FP {fp}, FN {fn})")
    if iki:
        print(f"Zayif tespitle surdurulen kisi-kare sayisi: {zayif_n}")
    print("Video kaydedildi:", writer.yol)
    if show:
        print("Isleme bitti; pencere video dongu halinde oynuyor (q / ESC: cikis).")
        while show:
            for buf in kareler:
                cv2.imshow(WIN, cv2.imdecode(buf, cv2.IMREAD_COLOR))
                if not pencere_acik(cv2.waitKey(250)):
                    show = False
                    break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
