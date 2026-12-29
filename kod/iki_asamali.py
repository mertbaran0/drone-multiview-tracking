"""Iki asamali, donusleri hesaba katan cevrimici takip (Iyilestirme 2).

Gecmis bilgisi agin girdisine degil takibe konur; tahmin aga geri beslenmedigi icin hata kendini
buyutemez (kod/hafiza.py'deki denemenin az drone'da coktugu durum).
  1. Zayif tespitler (dusuk < skor <= yuksek) yalnizca onaylanmis bir izi surdurebilir, iz baslatamaz.
     Fikir: ByteTrack (Zhang ve ark., ECCV 2022).
  2. Eslesme maliyeti iki hareket modelinin karisimidir: duz yuruyus (Kalman) ve ani donus
     (yalnizca hiz siniri bilinir). Donus modeli kazanirsa izin hizi yeniden ogrenilir.
     Fikir: etkilesimli coklu model (Blom ve Bar-Shalom, 1988); burada sadelestirilmis hali var.
  3. Iz yalnizca gercek bir tespitle eslestigi karede cikti verir, gorulmeyen kisi icin konum uydurulmaz.
P matrisi x ve y icin ayni oldugundan iz basina 2x2 (konum, hiz) tutulur.

Kullanim: calistir(tespitler, **ayar)   # tespitler: kare basina [x, y, skor] dizisi
Secilen ayar: sonuclar/takip/ayar.json (kod/deney_takip.py)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from sahne import DT
except ImportError:          # bagimsiz kullanim: 2 FPS
    DT = 0.5

VARSAYILAN = dict(yuksek=.4, dusuk=.1, q=.1, r=.006, v0=1.0, donus=.1, hiz=1.6, yas=4, min_hits=2, kacirma=6.0, skor_w=1.0,
                  ikinci=True, donus_modeli=True)


class Takip:
    def __init__(self, **kw):
        self.p = {**VARSAYILAN, **kw}
        self.x = np.zeros((0, 2)); self.v = np.zeros((0, 2)); self.P = np.zeros((0, 2, 2))
        self.no = np.zeros(0, int); self.hits = np.zeros(0, int); self.miss = np.zeros(0, int)
        self.sayac = self.kare = 0
        self.zayif = set()                 # bu karede zayif tespitle surdurulen izler (yalnizca gosterim icin)

    def adim(self, tesp):
        p = self.p; t = np.asarray(tesp, float).reshape(-1, 3)
        t = t[t[:, 2] > (p["dusuk"] if p["ikinci"] else p["yuksek"])]
        z, guclu, n = t[:, :2], t[:, 2] > p["yuksek"], len(self.no)
        F = np.array([[1, DT], [0, 1]]); Q = p["q"] * np.array([[DT**4 / 4, DT**3 / 2], [DT**3 / 2, DT**2]]) + np.diag([1e-3, 0])
        eski = self.x.copy()
        self.x = self.x + DT * self.v; self.P = F @ self.P @ F.T + Q
        cikti, alinan, bagli = [], set(), np.zeros(n, bool)
        self.zayif = set()
        if n and len(z):
            S = self.P[:, 0, 0] + p["r"]
            d2 = ((z[None] - self.x[:, None]) ** 2).sum(2)
            duz = np.exp(-d2 / (2 * S[:, None])) / (2 * np.pi * S[:, None])
            Rm = p["hiz"] * DT * (self.miss + 1) + .15             # donen kisinin ulasabilecegi yaricap
            u2 = ((z[None] - eski[:, None]) ** 2).sum(2)
            don = (u2 <= Rm[:, None] ** 2) / (np.pi * Rm[:, None] ** 2)
            pd = p["donus"] if p["donus_modeli"] else 0.0
            L = (1 - pd) * duz + pd * don
            C = -np.log(L + 1e-12) - p["skor_w"] * np.log(t[None, :, 2])
            yasak = (~guclu)[None] & (self.hits < p["min_hits"])[:, None]
            C[yasak] = 1e6
            # her iz icin "eslesmedi" secenegi: gecersiz eslesmeyi zorlamaz
            B = np.hstack([C, np.where(np.eye(n) > 0, p["kacirma"], 1e6)])
            r, c = linear_sum_assignment(B)
            for i, j in zip(r, c):
                if j >= len(z) or C[i, j] >= p["kacirma"]:
                    continue
                if pd * don[i, j] > (1 - pd) * duz[i, j]:          # donus: hiz yeniden ogrenilir
                    self.v[i] = (z[j] - eski[i]) / (DT * (self.miss[i] + 1)); self.x[i] = z[j]
                    self.P[i] = [[p["r"], p["r"] / DT], [p["r"] / DT, 2 * p["r"] / DT**2 + .05]]
                else:
                    K = self.P[i][:, 0] / S[i]; e = z[j] - self.x[i]
                    self.x[i] = self.x[i] + K[0] * e; self.v[i] = self.v[i] + K[1] * e
                    self.P[i] = self.P[i] - np.outer(K, self.P[i][0])
                self.hits[i] += 1; self.miss[i] = 0; bagli[i] = True; alinan.add(j)
                if not guclu[j]:
                    self.zayif.add(int(self.no[i]))
                if self.hits[i] >= p["min_hits"] or self.kare < p["min_hits"]:
                    cikti.append((int(self.no[i]), *self.x[i]))
        self.miss[~bagli] += 1
        k = self.miss <= np.where(self.hits >= p["min_hits"], p["yas"], 0)
        yeni = [j for j in range(len(z)) if guclu[j] and j not in alinan]
        ids = np.arange(self.sayac, self.sayac + len(yeni)); self.sayac += len(yeni)
        if self.kare < p["min_hits"]:
            cikti += [(int(i), *z[j]) for i, j in zip(ids, yeni)]
        self.x = np.vstack([self.x[k], z[yeni]]); self.v = np.vstack([self.v[k], np.zeros((len(yeni), 2))])
        self.P = np.concatenate([self.P[k], np.tile(np.diag([p["r"], p["v0"]]), (len(yeni), 1, 1))])
        self.no = np.r_[self.no[k], ids].astype(int); self.hits = np.r_[self.hits[k], np.ones(len(yeni), int)]
        self.miss = np.r_[self.miss[k], np.zeros(len(yeni), int)]
        self.kare += 1
        return cikti


def calistir(tespitler, **kw):
    t = Takip(**kw)
    return [t.adim(d) for d in tespitler]
