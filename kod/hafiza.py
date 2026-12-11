"""Iyilestirme 2: Kus bakisinda hareket telafili zamansal hafiza (iz onseli).

Makaledeki zamansal fuzyon, onceki karenin BEV haritasini oldugu gibi ekler;
kisilerin aradaki hareketini hesaba katmaz. Burada takipcinin Kalman durumundan
(konum + hiz) her izin BU KAREDEKI beklenen konumu ongorulur ve bu konumlara
Gauss lekeleri yerlestirilerek bir "onsel harita" uretilir:

    x_hat_t = x_{t-1} + v_{t-1} * dt,   A_i = a0 * gamma^(kacirilan kare sayisi)

Ag bu haritayi ek bir girdi kanali olarak alir. Bir kisi o an hicbir dronece
gorulmuyorsa (kolon arkasi, drone kaybi) ag onseli kullanarak tespiti
surdurebilir; gorulen bolgelerde guncel gozlem baskindir. Ongoru piksel
uretmez, yalnizca BEV'de "kisi buralarda olmali" bilgisini tasir; bu yuzden
uretici modellerdeki gibi hayali icerik uretme riski tasimaz.

Egitimde onsel, CenterTrack'teki gibi gercek konumlardan gurultu, eksik iz ve
sahte iz eklenerek uretilir; testte takipci ile kare kare (cevrimici) uretilir.
"""
from __future__ import annotations

import numpy as np

from bev import CELL, grid_size
from model import decode, predict
from sahne import DT
from takip import BEVTracker

SIGMA_PRIOR = 1.5          # BEV hucresi
GAMMA = 0.7                # kacirilan kare basina genlik sonumu


def render_prior(points, amps, size, sigma=SIGMA_PRIOR):
    G = grid_size(size)
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))
    hm = np.zeros((G, G), np.float32)
    for (x, y), a in zip(points, amps):
        cj, ci = x / CELL - 0.5, y / CELL - 0.5
        if not (-3 <= cj < G + 3 and -3 <= ci < G + 3):
            continue
        hm = np.maximum(hm, a * np.exp(-((jj - cj) ** 2 + (ii - ci) ** 2) / (2 * sigma ** 2)))
    return hm


def gt_priors(peds, frames, size, seed=0, pos_noise=0.15, p_drop=0.15, fp_rate=1.0):
    """Egitim onselleri: f-1 ve f-2 gercek konumlarindan sabit hizla ongoru + gurultu."""
    rng = np.random.default_rng(seed)
    out = {}
    for f in frames:
        if f < 2:
            out[f] = np.zeros((grid_size(size),) * 2, np.float32)
            continue
        p1, p2 = peds[f - 1], peds[f - 2]
        pred = p1 + (p1 - p2) + rng.normal(0, pos_noise, p1.shape)
        keep = rng.random(len(pred)) > p_drop
        amps = rng.uniform(0.5, 1.0, len(pred))
        lost = rng.random(len(pred)) < 0.1
        amps[lost] *= GAMMA ** rng.integers(1, 4, lost.sum())
        pts, a = list(pred[keep]), list(amps[keep])
        for _ in range(rng.poisson(fp_rate)):
            pts.append(rng.uniform(0, size, 2))
            a.append(rng.uniform(0.3, 0.7))
        out[f] = render_prior(pts, a, size)
    return out


def tracker_prior(trk, size):
    """Takipcinin mevcut izlerinden bir sonraki kare icin onsel harita (dogrulanmis izler)."""
    pts, amps = [], []
    for t in trk.tracks:
        if t.hits < trk.min_hits:
            continue
        pts.append(t.x[:2] + DT * t.x[2:])
        amps.append(0.9 * GAMMA ** t.misses)
    return render_prior(pts, amps, size)


def run_online(model, X_noprior, thr, size, trk_kw):
    """Cevrimici cikarim: her karede onsel takipciden uretilir, ag calisir, takipci guncellenir.

    X_noprior: (F, C-1, G, G) onsel kanali haric girdi. Doner: heat, dets, tracks."""
    trk = BEVTracker(**trk_kw)
    heat, dets, tracks = [], [], []
    for x in X_noprior:
        prior = tracker_prior(trk, size)
        xin = np.concatenate([x.astype(np.float32), prior[None]], 0)[None]
        h = predict(model, xin)[0]
        d = decode(h, thr)
        heat.append(h)
        dets.append(d)
        tracks.append(trk.step(d[:, :2]))
    return np.stack(heat), dets, tracks
