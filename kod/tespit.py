"""Gorus basina 2B yaya tespiti ve gorus hatti (LoS) dogrulamasi.

Makaledeki goruntu kodlayicisinin (CNN) agir egitimi CPU'da mumkun olmadigindan,
her drone icin 2B detektor ciktisi istatistiksel bir modelle uretilir:
  * LoS (Denklem 5-6): kamera -> yaya isini kolonu keserse yaya gorunmez.
  * Yaya-yaya ortusmesi: isini baska bir yaya keserse tespit olasiligi dusurulur.
  * Ayak noktasi gurultusu, kisinin goruntudeki boyuyla orantili.
  * Yanlis pozitifler: her gorus/karede Poisson dagilimli rastgele tespitler.
"""
from __future__ import annotations

import numpy as np

from sahne import IMG_H, IMG_W, PED_H, column_aabb, project, projection, ray_blocked_by_peds, seg_hits_aabb

P_DET_CLEAR = 0.93      # engelsiz gorunen yaya icin tespit olasiligi
P_DET_OCCL = 0.55       # baska yaya tarafindan kismen ortulen yaya
FP_RATE = 0.4           # gorus/kare basina ortalama yanlis pozitif
NOISE_FRAC = 0.04       # ayak noktasi gurultusu = 0.04 * kisi boyu (px)


def simulate_detections(cfg, sim, seed=0):
    """Doner: dets[f][s] -> (n,3) dizisi [u, v, skor] (tam cozunurluk pikseli),
    vis (F,S,P): 0 = gorunmez, 1 = kismen ortulu, 2 = acik gorunur."""
    rng = np.random.default_rng(seed)
    F, S = sim["H"].shape[:2]
    Pn = sim["peds"].shape[1]
    aabb = column_aabb(cfg)
    dets = [[None] * S for _ in range(F)]
    vis = np.zeros((F, S, Pn), np.int8)
    for f in range(F):
        peds = sim["peds"][f]
        for s in range(S):
            C, R = sim["C"][f, s], sim["R"][f, s]
            P = projection(R, C)
            feet = np.hstack([peds, np.zeros((Pn, 1))])
            heads = np.hstack([peds, np.full((Pn, 1), PED_H)])
            uvf, zf = project(P, feet)
            uvh, zh = project(P, heads)
            out = []
            for p in range(Pn):
                if zf[p] < 0.5 or zh[p] < 0.5:
                    continue
                u, v = uvf[p]
                if not (0 <= u < IMG_W and 0 <= v < IMG_H):
                    continue
                mid = np.array([peds[p, 0], peds[p, 1], 0.9])
                if aabb is not None and seg_hits_aabb(C, mid, *aabb):
                    continue  # kolon arkasinda: LoS yok (v = 0)
                occl = ray_blocked_by_peds(C, mid, peds, skip=p)
                vis[f, s, p] = 1 if occl else 2
                if rng.random() > (P_DET_OCCL if occl else P_DET_CLEAR):
                    continue
                h_px = max(4.0, uvf[p, 1] - uvh[p, 1])
                sig = NOISE_FRAC * h_px + 1.0
                uu, vv = u + rng.normal(0, sig), v + rng.normal(0, sig)
                score = rng.uniform(0.4, 0.8) if occl else rng.uniform(0.6, 1.0)
                out.append((uu, vv, score))
            # yanlis pozitifler (goruntunun zemin bolgesinde)
            for _ in range(rng.poisson(FP_RATE)):
                out.append((rng.uniform(0, IMG_W), rng.uniform(0.4 * IMG_H, IMG_H), rng.uniform(0.3, 0.7)))
            dets[f][s] = np.array(out, np.float32).reshape(-1, 3)
    return dets, vis
