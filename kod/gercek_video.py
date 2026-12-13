"""Gercek drone videolari icin isleme hatti (uygulama.py tarafindan kullanilir).

Makaledeki yontemin gercek videoya uyarlanmis hali:
  1. Kalibrasyon: kullanici ilk karede zemindeki bilinen bir dikdortgenin 4 kosesini isaretler
     (satranc tahtasi yerine). Buradan goruntu -> zemin homografisi hesaplanir.
  2. Goruntu kaydi: her kare SIFT + oran testi + RANSAC ile ilk kareye hizalanir. Drone hareket
     etse de zemin homografisi her karede guncellenir (H_t = H_ref * G_t). Kisilerin uzerindeki
     noktalar eslemeden cikarilir.
  3. Tespit: YOLOv8 ile kisi kutulari; kutunun alt-ortasi zemine tasinir.
  4. Birlestirme: ayni anda birden cok videoda gorulen kisiler, zeminde birbirine yakin olan
     noktalar kumelenerek tek kisiye indirilir.
  5. Takip: Kalman + Macar algoritmasi (takip.py).
"""
from __future__ import annotations

import csv
import functools
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import takip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "veri", "modeller")
KAYIT_GENISLIK = 640          # goruntu kaydi bu genislige kucultulmus karelerde yapilir
@functools.lru_cache(maxsize=None)
def font(boyut):
    for yol in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(yol):
            return ImageFont.truetype(yol, boyut)
    try:
        return ImageFont.load_default(size=boyut)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- tespit
_YOLO = {}


def yolo_yukle(ad="yolov8n.pt"):
    if ad not in _YOLO:
        from ultralytics import YOLO
        os.makedirs(MODEL_DIR, exist_ok=True)
        yol = os.path.join(MODEL_DIR, ad)
        if not os.path.exists(yol):
            from ultralytics.utils.downloads import attempt_download_asset
            attempt_download_asset(yol)
        _YOLO[ad] = YOLO(yol)
    return _YOLO[ad]


def kisileri_bul(model, kare, guven, imgsz):
    """[N, 5] dizi: x1, y1, x2, y2, guven (yalnizca kisi sinifi)."""
    r = model.predict(kare, classes=[0], conf=guven, imgsz=imgsz, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 5))
    return np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]])


# ---------------------------------------------------------------- kalibrasyon ve kayit
def zemin_homografisi(noktalar, genislik_m, uzunluk_m):
    """Isaretlenen A, B, C, D koselerinden goruntu -> zemin (metre) homografisi.
    A = (0, 0), B = (genislik, 0), C = (genislik, uzunluk), D = (0, uzunluk)."""
    img = np.float32(noktalar)
    dunya = np.float32([[0, 0], [genislik_m, 0], [genislik_m, uzunluk_m], [0, uzunluk_m]])
    return cv2.getPerspectiveTransform(img, dunya)


def zemine_tasi(H, px):
    if len(px) == 0:
        return np.zeros((0, 2)), np.zeros(0, bool)
    p = np.hstack([px, np.ones((len(px), 1))]) @ H.T
    gecerli = p[:, 2] > 1e-9
    return p[:, :2] / np.where(np.abs(p[:, 2:]) < 1e-9, 1e-9, p[:, 2:]), gecerli


class GoruntuKaydi:
    """Guncel kareyi referans kareye hizalayan SIFT + RANSAC homografisi (tam cozunurlukte)."""

    def __init__(self, ref_kare, kutular):
        self.s = KAYIT_GENISLIK / max(KAYIT_GENISLIK, ref_kare.shape[1])
        self.S = np.diag([self.s, self.s, 1.0])
        self.sift = cv2.SIFT_create(nfeatures=1200)
        self.bf = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=40))
        self.ref = self._oznitelik(ref_kare, kutular)
        self.onceki, self.G_onceki = self.ref, np.eye(3)
        self.guven = 1.0

    def _oznitelik(self, kare, kutular):
        gri = cv2.cvtColor(cv2.resize(kare, None, fx=self.s, fy=self.s), cv2.COLOR_BGR2GRAY)
        maske = np.full(gri.shape, 255, np.uint8)
        for x1, y1, x2, y2, _ in kutular:           # yuruyen kisiler eslemeye girmesin
            cv2.rectangle(maske, (int(x1 * self.s), int(y1 * self.s)), (int(x2 * self.s), int(y2 * self.s)), 0, -1)
        return self.sift.detectAndCompute(gri, maske)

    def _eslestir(self, a, b):
        (kpa, da), (kpb, db) = a, b
        if da is None or db is None or len(kpa) < 8 or len(kpb) < 8:
            return None, 0.0
        iyi = [m for m, n in (p for p in self.bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.8 * n.distance]
        if len(iyi) < 12:
            return None, 0.0
        pa = np.float32([kpa[m.queryIdx].pt for m in iyi])
        pb = np.float32([kpb[m.trainIdx].pt for m in iyi])
        G, ic = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
        if G is None:
            return None, 0.0
        n_ic = int(ic.sum())
        return (G, n_ic / len(iyi)) if n_ic >= 20 else (None, 0.0)

    def hizala(self, kare, kutular):
        """Guncel kare -> referans kare homografisi (tam cozunurluk)."""
        oz = self._oznitelik(kare, kutular)
        G, c = self._eslestir(oz, self.ref)
        if G is None or c < 0.3:
            # referansla ortusme azaldiysa bir onceki kare uzerinden zincirle
            G2, c = self._eslestir(oz, self.onceki)
            G = self.G_onceki @ G2 if G2 is not None else self.G_onceki
        self.onceki, self.G_onceki, self.guven = oz, G, c
        return np.linalg.inv(self.S) @ G @ self.S


# ---------------------------------------------------------------- birlestirme
def birlestir(noktalar, kaynak, guven, yaricap):
    """Farkli videolardan gelen yakin zemin noktalarini tek kisiye indirir.
    Donus: [M, 2] konumlar ve her girdi noktasinin kume indisi."""
    sira = np.argsort(-guven)
    merkez, agirlik, kameralar, etiket = [], [], [], np.full(len(noktalar), -1)
    for i in sira:
        en_iyi, en_d = -1, yaricap
        for k, c in enumerate(merkez):
            d = np.linalg.norm(noktalar[i] - c)
            if d < en_d and kaynak[i] not in kameralar[k]:
                en_iyi, en_d = k, d
        if en_iyi < 0:
            merkez.append(noktalar[i].copy())
            agirlik.append(guven[i])
            kameralar.append({kaynak[i]})
            etiket[i] = len(merkez) - 1
        else:
            w = agirlik[en_iyi]
            merkez[en_iyi] = (merkez[en_iyi] * w + noktalar[i] * guven[i]) / (w + guven[i])
            agirlik[en_iyi] = w + guven[i]
            kameralar[en_iyi].add(kaynak[i])
            etiket[i] = en_iyi
    return np.array(merkez).reshape(-1, 2), etiket


# ---------------------------------------------------------------- cizim
# Koyu tema renkleri. Kisi renkleri dogrulanmis 8 renkli kategorik paletten (koyu yuzey #191919 icin,
# renk korlugu kontrolunden gecti); kimligi asil tasiyan sey yanindaki numaradir.
ZEMIN = (16, 17, 20)          # tuvalin arka plani
YUZEY = (25, 25, 25)          # harita yuzeyi
CIZGI = (44, 46, 50)          # izgara
METIN = (239, 239, 239)
METIN2 = (156, 156, 156)
VURGU = (51, 140, 237)        # alan ve grafik mavisi
ALAN_SARI = (255, 200, 60)
PALET = [(51, 140, 237), (231, 102, 36), (0, 168, 136), (210, 142, 5),
         (226, 77, 139), (10, 172, 35), (152, 135, 239), (235, 98, 99)]


def renk(tid):
    return PALET[tid % len(PALET)]


def _dolu(h, w, renk_bgr):
    """np.full'dan cok daha hizli tek renkli goruntu."""
    a = np.zeros((h, w, 3), np.uint8)           # calloc: neredeyse bedava
    cv2.rectangle(a, (0, 0), (w - 1, h - 1), tuple(int(c) for c in renk_bgr), -1)
    return a


def _karistir(c, a, zemin=YUZEY):
    """Saydam cizim yerine onceden karistirilmis duz renk (hizli)."""
    return tuple(int(round(a * x + (1 - a) * z)) for x, z in zip(c, zemin))


def _cip(d, xy, metin, f, renk_nokta=None, dolgu=(18, 18, 20)):
    """Koyu, yuvarlak koseli etiket; istenirse solunda renkli bir nokta."""
    x, y = xy
    b = d.textbbox((0, 0), metin, font=f)
    tw, th = b[2] - b[0], b[3] - b[1]
    pad = max(3, th // 3)
    nokta = th * 0.55 if renk_nokta else 0
    w = tw + 2 * pad + (nokta + pad if renk_nokta else 0)
    d.rounded_rectangle([x, y, x + w, y + th + 2 * pad], radius=(th + 2 * pad) // 2, fill=dolgu)
    tx = x + pad
    if renk_nokta:
        cy = y + pad + th / 2
        d.ellipse([tx, cy - nokta / 2, tx + nokta, cy + nokta / 2], fill=renk_nokta)
        tx += nokta + pad
    d.text((tx, y + pad - b[1]), metin, fill=METIN, font=f)
    return w


def video_paneli(kare, kutular, kimlikler, alan_px, baslik, w, h):
    """Kareyi panele sigdirir; alan, kutular ve numaralari cizer."""
    s = min(w / kare.shape[1], h / kare.shape[0])
    yeni = (int(kare.shape[1] * s), int(kare.shape[0] * s))
    kucuk = kare.copy() if yeni == (kare.shape[1], kare.shape[0]) else cv2.resize(kare, yeni, interpolation=cv2.INTER_AREA)
    ox, oy = (w - kucuk.shape[1]) // 2, (h - kucuk.shape[0]) // 2
    if kucuk.shape[:2] == (h, w):
        panel = kucuk
    else:
        panel = _dolu(h, w, ZEMIN[::-1])
        panel[oy:oy + kucuk.shape[0], ox:ox + kucuk.shape[1]] = kucuk
    if alan_px is not None:
        p = np.int32([[(ox + x * s) * 4, (oy + y * s) * 4] for x, y in alan_px])
        x0, y0 = np.clip(p.min(0) // 4 - 2, 0, [w, h])
        x1, y1 = np.clip(p.max(0) // 4 + 3, 0, [w, h])
        if x1 > x0 and y1 > y0:                 # yari saydam dolguyu yalniz alanin cevresinde karistir
            parca = panel[y0:y1, x0:x1]
            kat = parca.copy()
            cv2.fillPoly(kat, [p - [x0 * 4, y0 * 4]], ALAN_SARI[::-1], cv2.LINE_AA, shift=2)
            cv2.addWeighted(kat, 0.14, parca, 0.86, 0, parca)
        cv2.polylines(panel, [p], True, ALAN_SARI[::-1], 2, cv2.LINE_AA, shift=2)
    pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = font(max(11, h // 52))
    for (x1, y1, x2, y2, _), tid in zip(kutular, kimlikler):
        r = [ox + x1 * s, oy + y1 * s, ox + x2 * s, oy + y2 * s]
        if tid >= 0:
            c = renk(tid)
            d.rounded_rectangle(r, radius=4, outline=c, width=2)
            _cip(d, (r[0], r[1] - f.size - 9), str(tid), f, renk_nokta=c)
        else:
            d.rounded_rectangle(r, radius=4, outline=(150, 150, 150), width=1)
    _cip(d, (12, 12), baslik, font(max(13, h // 40)))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class Harita:
    """Koyu kus bakisi harita: ustte sayaclar, ortada alan ve kisiler, altta zamanla kisi sayisi."""

    S = 2                    # kenar yumusatma icin iki kat buyuk cizip kucultuyoruz

    def __init__(self, genislik_m, uzunluk_m, boyut=720, toplam_s=30.0):
        self.W, self.H = 640, boyut
        self.ust, self.alt = 118, 150          # sayaclar ve grafik icin ayrilan yukseklik
        pay = 0.2 * max(genislik_m, uzunluk_m)
        self.x0, self.x1 = -pay, genislik_m + pay
        self.y0, self.y1 = -pay, uzunluk_m + pay
        alan_w, alan_h = self.W - 70, self.H - self.ust - self.alt - 30
        self.olcek = min(alan_w / (self.x1 - self.x0), alan_h / (self.y1 - self.y0))
        self.ox = 44 + (alan_w - (self.x1 - self.x0) * self.olcek) / 2
        self.oy = self.ust + 6 + (alan_h - (self.y1 - self.y0) * self.olcek) / 2
        self.gm, self.um = genislik_m, uzunluk_m
        self.adim = next(a for a in (1, 2, 5, 10, 20, 50, 100) if max(genislik_m, uzunluk_m) / a <= 10)
        self.toplam_s = max(toplam_s, 1e-3)
        S = self.S
        self.gx0, self.gx1 = 44 * S, (self.W - 24) * S
        self.gy1 = (self.H - 30) * S
        self.gy0 = self.gy1 - (self.alt - 62) * S
        self._arka = {}

    def px(self, x, y):
        return ((self.ox + (x - self.x0) * self.olcek) * self.S, (self.oy + (y - self.y0) * self.olcek) * self.S)

    def icinde(self, xy):
        return (xy[:, 0] > self.x0) & (xy[:, 0] < self.x1) & (xy[:, 1] > self.y0) & (xy[:, 1] < self.y1)

    def _arka_plan(self, ymax):
        """Degismeyen kisimlar (izgara, alan, eksenler) bir kez cizilir."""
        if ymax in self._arka:
            return self._arka[ymax]
        S = self.S
        img = Image.new("RGB", (self.W * S, self.H * S), YUZEY)
        d = ImageDraw.Draw(img)
        f_eks = font(11 * S)
        for x, etiket in ((24, "ŞU AN ALANDA"), (200, "TOPLAM FARKLI KİŞİ"), (420, "ZAMAN")):
            d.text((x * S, 20 * S), etiket, fill=METIN2, font=font(12 * S))
        d.line([(24 * S, (self.ust - 18) * S), ((self.W - 24) * S, (self.ust - 18) * S)], fill=CIZGI, width=S)
        x = np.ceil(self.x0 / self.adim) * self.adim
        while x <= self.x1 + 1e-9:
            a, b = self.px(x, self.y0), self.px(x, self.y1)
            d.line([a, b], fill=CIZGI, width=1)
            d.text((a[0], b[1] + 4 * S), f"{x:g}", fill=METIN2, font=f_eks, anchor="mt")
            x += self.adim
        y = np.ceil(self.y0 / self.adim) * self.adim
        while y <= self.y1 + 1e-9:
            a, b = self.px(self.x0, y), self.px(self.x1, y)
            d.line([a, b], fill=CIZGI, width=1)
            d.text((a[0] - 6 * S, a[1]), f"{y:g}", fill=METIN2, font=f_eks, anchor="rm")
            y += self.adim
        bx, by = self.px(self.x1, self.y1)
        d.text((bx, by + 18 * S), "metre", fill=METIN2, font=f_eks, anchor="rt")
        d.rectangle([self.px(0, 0), self.px(self.gm, self.um)], fill=_karistir(VURGU, 0.11),
                    outline=VURGU, width=2 * S)
        for k, ad in zip([(0, 0), (self.gm, 0), (self.gm, self.um), (0, self.um)], "ABCD"):
            p = self.px(*k)
            d.text((p[0] + 5 * S, p[1] + 3 * S), ad, fill=METIN2, font=font(12 * S))
        d.text((24 * S, self.gy0 - 30 * S), "Alandaki kişi sayısı (zamana göre)", fill=METIN, font=font(13 * S))
        for v in (0, ymax // 2, ymax):
            yy = self.gy1 - (self.gy1 - self.gy0) * v / ymax
            d.line([(self.gx0, yy), (self.gx1, yy)], fill=CIZGI, width=1)
            d.text((self.gx0 - 6 * S, yy), str(v), fill=METIN2, font=f_eks, anchor="rm")
        for ts in np.linspace(0, self.toplam_s, 4):
            xx = self.gx0 + (self.gx1 - self.gx0) * ts / self.toplam_s
            d.text((xx, self.gy1 + 6 * S), f"{ts:.0f} s", fill=METIN2, font=f_eks, anchor="mt")
        self._arka[ymax] = img
        return img

    def ciz(self, izler, yollar, zaman, n_toplam, sayilar=()):
        S = self.S
        ymax = max(5, int(np.ceil(max(sayilar, default=0) / 5.0)) * 5)
        img = self._arka_plan(ymax).copy()
        d = ImageDraw.Draw(img)
        for x, deger in ((24, f"{len(izler)}"), (200, f"{n_toplam}"), (420, f"{zaman:4.1f} s")):
            d.text((x * S, 38 * S), deger, fill=METIN, font=font(34 * S))
        # yollar: eskiden yeniye dogru koyulasan cizgi
        for tid, yol in yollar.items():
            n = len(yol)
            for i in range(1, n):
                d.line([self.px(*yol[i - 1]), self.px(*yol[i])],
                       fill=_karistir(renk(tid), 0.2 + 0.7 * i / max(n - 1, 1)), width=2 * S)
        # kisiler: renkli nokta + yuzey rengi halka + numara (metin rengiyle)
        r = 7 * S
        f12 = font(12 * S)
        for tid, xx, yy in izler:
            p = self.px(xx, yy)
            d.ellipse([p[0] - r - 2 * S, p[1] - r - 2 * S, p[0] + r + 2 * S, p[1] + r + 2 * S], fill=YUZEY)
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=renk(tid))
            d.text((p[0] + r + 4 * S, p[1]), str(tid), fill=METIN, font=f12, anchor="lm")
        # alt grafik: tek seri, efsane yok (baslik ne oldugunu soyluyor)
        if len(sayilar):
            gx0, gx1, gy0, gy1 = self.gx0, self.gx1, self.gy0, self.gy1
            dt = zaman / (len(sayilar) - 1) if len(sayilar) > 1 else 0
            pts = [(gx0 + (gx1 - gx0) * min(i * dt, self.toplam_s) / self.toplam_s,
                    gy1 - (gy1 - gy0) * v / ymax) for i, v in enumerate(sayilar)]
            if len(pts) > 1:
                d.polygon(pts + [(pts[-1][0], gy1), (pts[0][0], gy1)], fill=_karistir(VURGU, 0.18))
                d.line(pts, fill=VURGU, width=2 * S, joint="curve")
            sx, sy = pts[-1]
            d.ellipse([sx - 4 * S, sy - 4 * S, sx + 4 * S, sy + 4 * S], fill=VURGU, outline=YUZEY, width=2 * S)
            d.text((sx + 7 * S, sy - 2 * S), str(sayilar[-1]), fill=METIN, font=f12, anchor="ls")
        return cv2.cvtColor(np.asarray(img.reduce(S)), cv2.COLOR_RGB2BGR)


class VideoYazici:
    """Tarayicida oynayan video yazar.

    Windows: H.264 kodlayicisi (MSMF) yolda Turkce karakter olunca acilmadigi icin dosya once ASCII bir
    gecici klasore yazilir, kapatilinca yerine tasinir.
    Linux/Colab: OpenCV'nin H.264 destegi genelde yoktur; ffmpeg varsa once mp4v yazilir, kapatilinca
    ffmpeg ile H.264'e cevrilir. ffmpeg de yoksa VP8 (webm) denenir.
    """

    def __init__(self, hedef_klasor, ad, fps, boyut):
        import shutil
        import tempfile
        self.gecici_klasor = tempfile.mkdtemp(prefix="drone_video_")
        self.cevir = False
        msmf = getattr(cv2, "CAP_MSMF", None) if os.name == "nt" else None
        denemeler = [(".mp4", "avc1", msmf, False)]
        if shutil.which("ffmpeg"):
            denemeler.append((".mp4", "mp4v", cv2.CAP_FFMPEG, True))
        denemeler += [(".mp4", "avc1", cv2.CAP_FFMPEG, False), (".webm", "VP80", cv2.CAP_FFMPEG, False),
                      (".mp4", "mp4v", cv2.CAP_FFMPEG, False)]
        for uzanti, kod, arka, cevir in denemeler:
            if arka is None:
                continue
            gecici = os.path.join(self.gecici_klasor, ad + ("_ham" if cevir else "") + uzanti)
            w = cv2.VideoWriter(gecici, arka, cv2.VideoWriter_fourcc(*kod), fps, boyut)
            if w.isOpened():
                self.w, self.gecici, self.cevir = w, gecici, cevir
                self.yol = os.path.join(hedef_klasor, ad + uzanti)
                return
            w.release()
        raise RuntimeError("Video yazici acilamadi")

    def write(self, kare):
        self.w.write(kare)

    def release(self):
        import shutil
        import subprocess
        self.w.release()
        if self.cevir:
            h264 = os.path.join(self.gecici_klasor, "h264.mp4")
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.gecici, "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                h264], capture_output=True)
            if r.returncode == 0:
                self.gecici = h264
        shutil.move(self.gecici, self.yol)
        shutil.rmtree(self.gecici_klasor, ignore_errors=True)


def video_yazici(klasor, fps, boyut, ad="sonuc"):
    y = VideoYazici(klasor, ad, fps, boyut)
    return y.yol, y


# ---------------------------------------------------------------- ana hat
@dataclass
class VideoGirdi:
    yol: str
    noktalar: list                       # ilk karede A, B, C, D (piksel)
    ad: str = ""
    cap: object = field(default=None, repr=False)


def _ara_kutu(onceki, sonraki, a):
    """Ayni takip numarali kutulari iki adim arasinda dogrusal kaydirir."""
    kut0, kim0 = onceki
    kut1, kim1 = sonraki
    yer = {int(t): k for k, t in enumerate(kim1) if t >= 0}
    out = kut0.copy()
    for k, t in enumerate(kim0):
        if t >= 0 and int(t) in yer:
            out[k, :4] = (1 - a) * kut0[k, :4] + a * kut1[yer[int(t)], :4]
    return out


def isle(videolar, genislik_m, uzunluk_m, cikti_klasoru, islem_fps=5.0, sure_s=30.0, guven=0.35,
         hassas=False, birlestirme_m=1.0, ilerleme=None):
    """Videolari isler; sonuc videosu, CSV ve ozet sozlugu dondurur.

    Kisi tespiti saniyede islem_fps karede yapilir. Sonuc videosu daha akici olsun diye iki islem adimi
    arasina gercek video kareleri konur; kutular ve haritadaki noktalar bu karelerde iki adim arasinda
    kaydirilir (ek tespit maliyeti yok).
    """
    t_bas = time.time()
    model = yolo_yukle()
    imgsz = 1280 if hassas else 640
    dt = 1.0 / islem_fps
    ara = max(1, int(round(15 / islem_fps)))          # cikti ~15 kare/sn
    takip.KalmanTrack._F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    trk = takip.BEVTracker(gate=1.5, max_age=int(round(1.5 * islem_fps)), min_hits=3, q_vel=0.5)
    H_ref = [zemin_homografisi(v.noktalar, genislik_m, uzunluk_m) for v in videolar]
    fps, n_kare = [], []
    for v in videolar:
        v.cap = cv2.VideoCapture(v.yol)
        fps.append(v.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_kare.append(int(v.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9)
    adim_sayisi = max(1, int(min(sure_s, min(n / f for n, f in zip(n_kare, fps))) * islem_fps))
    harita = Harita(genislik_m, uzunluk_m, toplam_s=(adim_sayisi - 1) * dt)
    kayitlar, son_kare, okunan = [None] * len(videolar), [None] * len(videolar), [0] * len(videolar)

    # cikti duzeni: solda videolar (1: tek, 2: alt alta, 3-4: 2x2), sagda harita
    hh = harita.H
    if len(videolar) == 1:
        pw, ph, kol = 1280, hh, 1
    elif len(videolar) == 2:
        pw, ph, kol = 640, hh // 2, 1
    else:
        pw, ph, kol = 640, hh // 2, 2
    sat = int(np.ceil(len(videolar) / kol))
    sol_w, sol_h = pw * kol, ph * sat
    W, Hc = sol_w + harita.W, max(sol_h, hh)
    W += W % 2
    Hc += Hc % 2
    os.makedirs(cikti_klasoru, exist_ok=True)
    video_yolu, yazici = video_yazici(cikti_klasoru, islem_fps * ara, (W, Hc))
    csv_yolu = os.path.join(cikti_klasoru, "izler.csv")
    satirlar, yollar, gorulen, kisi_sayilari = [], {}, set(), []
    alan_m = np.float32([[[0, 0], [genislik_m, 0], [genislik_m, uzunluk_m], [0, uzunluk_m]]])
    yaz_sayac = [0]

    def ciz_kare(adim, sonraki, a, kareler):
        """Bir cikti karesi: adim -> sonraki arasinda a orani kadar ilerlemis hal."""
        sol = _dolu(Hc, sol_w, ZEMIN[::-1])
        for i in range(len(videolar)):
            kut, kim, alan, n_tespit = adim["paneller"][i]
            if sonraki is not None and a > 0:
                kut = _ara_kutu((kut, kim), sonraki["paneller"][i][:2], a)
                alan = (1 - a) * alan + a * sonraki["paneller"][i][2]
            ad = videolar[i].ad or f"Video {i + 1}"
            panel = video_paneli(kareler[i], kut, kim, alan, f"{ad}  ·  {n_tespit} kişi", pw, ph)
            r, c = divmod(i, kol)
            sol[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = panel
        izler, yol = adim["izler"], adim["yollar"]
        if sonraki is not None and a > 0:
            yeni = {tid: (x, y) for tid, x, y in sonraki["izler"]}
            izler = [(tid, *(((1 - a) * np.array([x, y]) + a * np.array(yeni[tid])) if tid in yeni else (x, y)))
                     for tid, x, y in izler]
            yol = {tid: y + [p[1:] for p in izler if p[0] == tid] for tid, y in yol.items()}
        tuval = _dolu(Hc, W, ZEMIN[::-1])
        tuval[:, :sol_w] = sol
        hm = harita.ciz(izler, yol, adim["t"] + a * dt, adim["toplam"], adim["sayilar"])
        tuval[:hm.shape[0], sol_w:sol_w + hm.shape[1]] = hm
        yazici.write(tuval)
        if yaz_sayac[0] == (adim_sayisi * ara) // 2:
            cv2.imencode(".png", tuval)[1].tofile(os.path.join(cikti_klasoru, "onizleme.png"))
        yaz_sayac[0] += 1

    onceki = None
    for k in range(adim_sayisi):
        t = k * dt
        pts, kaynak, guvenler, sahip = [], [], [], []
        paneller, kareler, ara_kareler = [], [], []
        for i, v in enumerate(videolar):
            hedef = int(round(t * fps[i]))
            ara_hedef = [int(round((t - dt + s * dt / ara) * fps[i])) for s in range(1, ara)] if k else []
            topla = {}
            while okunan[i] <= hedef:                # senkron: ayni zamandaki kareye kadar ilerle
                ok, kare = v.cap.read()
                if not ok:
                    break
                if okunan[i] in ara_hedef:
                    topla[okunan[i]] = kare
                son_kare[i], okunan[i] = kare, okunan[i] + 1
            kare = son_kare[i]
            ara_kareler.append([topla.get(h, kare) for h in ara_hedef])
            kutular = kisileri_bul(model, kare, guven, imgsz)
            if kayitlar[i] is None:
                kayitlar[i] = GoruntuKaydi(kare, kutular)
                G = np.eye(3)
            else:
                G = kayitlar[i].hizala(kare, kutular)
            Ht = H_ref[i] @ G                        # guncel kare -> zemin
            ayak = np.c_[(kutular[:, 0] + kutular[:, 2]) / 2, kutular[:, 3]]
            xy, gecerli = zemine_tasi(Ht, ayak)
            gecerli &= harita.icinde(xy) if len(xy) else gecerli
            for j in np.where(gecerli)[0]:
                pts.append(xy[j])
                kaynak.append(i)
                guvenler.append(kutular[j, 4])
                sahip.append((i, j))
            alan = cv2.perspectiveTransform(alan_m, np.linalg.inv(Ht))[0]
            paneller.append([kutular, None, alan, len(kutular)])
            kareler.append(kare)
        pts = np.array(pts).reshape(-1, 2)
        merkez, etiket = birlestir(pts, np.array(kaynak), np.array(guvenler), birlestirme_m)
        izler = trk.step(merkez)
        # her kumeyi en yakin ize bagla (kutulari ayni renkte cizmek icin)
        kume_iz = np.full(len(merkez), -1)
        for tid, tx, ty in izler:
            if len(merkez):
                c = int(np.argmin(np.linalg.norm(merkez - [tx, ty], axis=1)))
                if np.linalg.norm(merkez[c] - [tx, ty]) < 1.5:
                    kume_iz[c] = tid
        for tid, tx, ty in izler:
            yollar.setdefault(tid, []).append((tx, ty))
            yollar[tid] = yollar[tid][-int(3 * islem_fps):]
            gorulen.add(tid)
            satirlar.append([f"{t:.2f}", tid, f"{tx:.2f}", f"{ty:.2f}"])
        aktif = {tid for tid, _, _ in izler}
        yollar = {tid: y for tid, y in yollar.items() if tid in aktif}
        kisi_sayilari.append(len(izler))
        for i, p in enumerate(paneller):
            kim = np.full(len(p[0]), -1)
            for (vi, j), e in zip(sahip, etiket):
                if vi == i:
                    kim[j] = kume_iz[e]
            p[1] = kim
        simdiki = {"t": t, "paneller": paneller, "kareler": kareler, "ara": ara_kareler,
                   "izler": list(izler), "yollar": {tid: list(y) for tid, y in yollar.items()},
                   "toplam": len(gorulen), "sayilar": list(kisi_sayilari)}
        # bir onceki adimi, bu adimla arasindaki ara karelerle birlikte yaz
        if onceki is not None:
            ciz_kare(onceki, simdiki, 0.0, onceki["kareler"])
            for s in range(1, ara):
                ciz_kare(onceki, simdiki, s / ara, [simdiki["ara"][i][s - 1] for i in range(len(videolar))])
        onceki = simdiki
        if ilerleme:
            ilerleme((k + 1) / adim_sayisi, f"Kare {k + 1}/{adim_sayisi} işlendi")
    ciz_kare(onceki, None, 0.0, onceki["kareler"])
    yazici.release()
    for v in videolar:
        v.cap.release()
    with open(csv_yolu, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["zaman_s", "kisi_no", "x_m", "y_m"])
        w.writerows(satirlar)
    return video_yolu, csv_yolu, {
        "kare": adim_sayisi, "sure_s": time.time() - t_bas, "toplam_kisi": len(gorulen),
        "ort_kisi": float(np.mean(kisi_sayilari)) if kisi_sayilari else 0.0,
        "en_cok_kisi": int(max(kisi_sayilari)) if kisi_sayilari else 0,
        "zaman": [round(i * dt, 2) for i in range(len(kisi_sayilari))], "sayilar": kisi_sayilari,
    }


# ---------------------------------------------------------------- komut satiri
def _ilk_kare_izgara(video, cikti):
    """Kose koordinatlarini okuyabilmek icin ilk kareyi piksel izgarasiyla kaydeder."""
    cap = cv2.VideoCapture(video)
    ok, kare = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Video okunamadi: {video}")
    h, w = kare.shape[:2]
    adim = 50 if w <= 1400 else 100
    img = kare.copy()
    for x in range(0, w, adim):
        cv2.line(img, (x, 0), (x, h), (255, 255, 255) if x % (adim * 2) == 0 else (160, 160, 160), 1)
    for y in range(0, h, adim):
        cv2.line(img, (0, y), (w, y), (255, 255, 255) if y % (adim * 2) == 0 else (160, 160, 160), 1)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = font(max(12, w // 90))
    for x in range(0, w, adim * 2):
        d.text((x + 3, 3), str(x), fill=(255, 230, 0), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    for y in range(adim * 2, h, adim * 2):
        d.text((3, y + 2), str(y), fill=(255, 230, 0), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    pil.save(cikti)
    print(f"Ilk kare kaydedildi: {cikti}  ({w}x{h} piksel, izgara {adim} px)")


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Drone videolarinda kisi tespiti, kus bakisi harita ve takip (arayuzsuz).",
        epilog='Ornek: python kod/gercek_video.py --video a.mp4 --noktalar "432,125 885,121 1000,310 310,312" '
               "--gen 10 --uzun 5")
    ap.add_argument("--video", action="append", required=True, help="video dosyasi (birden cok kez verilebilir)")
    ap.add_argument("--noktalar", action="append",
                    help='her video icin A B C D koseleri, piksel: "x,y x,y x,y x,y" (videolarla ayni sirada)')
    ap.add_argument("--gen", type=float, default=10, help="A->B kenari, metre")
    ap.add_argument("--uzun", type=float, default=10, help="B->C kenari, metre")
    ap.add_argument("--fps", type=float, default=5, help="saniyede islenecek kare")
    ap.add_argument("--sure", type=float, default=20, help="en fazla kac saniye islensin")
    ap.add_argument("--guven", type=float, default=0.35, help="tespit guven esigi")
    ap.add_argument("--hassas", action="store_true", help="kucuk gorunen kisiler icin hassas tespit")
    ap.add_argument("--cikti", default=os.path.join(ROOT, "sonuclar", "komut_" + time.strftime("%Y%m%d_%H%M%S")))
    ap.add_argument("--ilk-kare", metavar="PNG", help="yalnizca ilk kareyi piksel izgarasiyla kaydet ve cik")
    a = ap.parse_args()
    if a.ilk_kare:
        _ilk_kare_izgara(a.video[0], a.ilk_kare)
        return
    if not a.noktalar or len(a.noktalar) != len(a.video):
        raise SystemExit("Her video icin bir --noktalar verilmeli (once --ilk-kare ile koordinatlara bak).")
    girdiler = []
    for i, (v, n) in enumerate(zip(a.video, a.noktalar)):
        p = [[float(t) for t in parca.split(",")] for parca in n.replace(";", " ").split()]
        if len(p) != 4:
            raise SystemExit(f"{v}: 4 kose gerekli, {len(p)} verildi")
        girdiler.append(VideoGirdi(v, p, ad=f"Video {i + 1}"))

    def yaz(oran, mesaj):
        print(f"\r[{'#' * int(oran * 30):<30}] %{oran * 100:5.1f}  {mesaj}", end="", flush=True)

    video, csv_yol, oz = isle(girdiler, a.gen, a.uzun, a.cikti, islem_fps=a.fps, sure_s=a.sure, guven=a.guven,
                              hassas=a.hassas, ilerleme=yaz)
    print(f"\n\nBitti ({oz['sure_s']:.0f} s). {oz['toplam_kisi']} farkli kisi, ayni anda en cok "
          f"{oz['en_cok_kisi']}, ortalama {oz['ort_kisi']:.1f}.")
    print("Video :", video)
    print("CSV   :", csv_yol)


if __name__ == "__main__":
    main()
