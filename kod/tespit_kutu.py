"""Gorunur-parca farkindalikli 2B kutu tespiti simulasyonu (iyilestirme deneyleri icin).

Gercek detektorler (YOLO vb.) kisinin yalnizca GORUNEN kismini kutular: bacaklar
baska bir yayanin, kolonun arkasinda ya da goruntu sinirinin disinda kaldiginda
kutunun alt kenari ayakta degil, kapanmanin bittigi yerdedir. Bu durumda kutu
alt-merkezinin zemine izdusumu (makaledeki ayak-noktasi temsili) kisinin
gercek konumundan kameraya gore daha uzaga duser.

Model: her yaya govdesi boyunca BODY_Z yuksekliklerinde ornek noktalar alinir;
her nokta icin (i) goruntu icinde mi, (ii) kamera->nokta isini kolonu kesiyor mu
(slab yontemi), (iii) baska bir yaya silindiri kesiyor mu kontrol edilir.
  * Gorunur oran < MIN_FRAC ise kisi tespit edilmez.
  * Tespit olasiligi gorunur oranla artar: p = P_FULL (oran >= 0.8), aksi halde
    P0 + P1 * oran.
  * Kutu dikeyde en alt ve en ust gorunur ornek arasinda, yatayda kisinin
    genisligi kadardir; kenarlara kisinin piksel boyuyla orantili gurultu eklenir.
  * Yanlis pozitifler: gorus/kare basina Poisson(FP_RATE) rastgele kutu.
"""
from __future__ import annotations

import numpy as np

from sahne import IMG_H, IMG_W, PED_H, PED_R, column_aabb, project, projection, ray_blocked_by_peds, seg_hits_aabb

BODY_Z = np.array([0.05, 0.35, 0.70, 1.05, 1.40, 1.70])
HALF_STEP = 0.175
MIN_FRAC = 0.3
P_FULL, P0, P1 = 0.93, 0.35, 0.6
FP_RATE = 0.4
NOISE_FRAC = 0.03


def simulate_box_detections(cfg, sim, seed=0):
    """Doner: dets[f][s] -> (n,5) [u1, v1, u2, v2, skor];
    footvis (F,S,P) bool: ayak noktasi bu goruste gorunur mu;
    bodyvis (F,S,P) float: gorunur govde orani."""
    rng = np.random.default_rng(seed)
    F, S = sim["H"].shape[:2]
    Pn = sim["peds"].shape[1]
    aabb = column_aabb(cfg)
    nz = len(BODY_Z)
    dets = [[None] * S for _ in range(F)]
    footvis = np.zeros((F, S, Pn), bool)
    bodyvis = np.zeros((F, S, Pn), np.float32)
    for f in range(F):
        peds = sim["peds"][f]
        for s in range(S):
            C = sim["C"][f, s]
            P = projection(sim["R"][f, s], C)
            pts = np.concatenate([np.hstack([peds, np.full((Pn, 1), z)]) for z in BODY_Z])   # (nz*Pn, 3)
            uv, dep = project(P, pts)
            uv, dep = uv.reshape(nz, Pn, 2), dep.reshape(nz, Pn)
            out = []
            for p in range(Pn):
                vis = np.zeros(nz, bool)
                for k in range(nz):
                    if dep[k, p] < 0.5:
                        continue
                    u, v = uv[k, p]
                    if not (0 <= u < IMG_W and 0 <= v < IMG_H):
                        continue
                    T = pts[k * Pn + p]
                    if aabb is not None and seg_hits_aabb(C, T, *aabb):
                        continue
                    if ray_blocked_by_peds(C, T, peds, skip=p):
                        continue
                    vis[k] = True
                frac = vis.mean()
                footvis[f, s, p] = vis[0]
                bodyvis[f, s, p] = frac
                if frac < MIN_FRAC:
                    continue
                if rng.random() > (P_FULL if frac >= 0.8 else P0 + P1 * frac):
                    continue
                ks = np.nonzero(vis)[0]
                z_lo = 0.0 if ks[0] == 0 else BODY_Z[ks[0]] - HALF_STEP
                z_hi = PED_H if ks[-1] == nz - 1 else BODY_Z[ks[-1]] + HALF_STEP
                (ul, vl), (uh, vh) = project(P, np.array([[*peds[p], z_lo], [*peds[p], z_hi]]))[0]
                h_full = max(4.0, uv[0, p, 1] - uv[-1, p, 1]) if dep[0, p] > 0.5 else max(4.0, vl - vh)
                half_w = PED_R * 1.1 * h_full / PED_H
                uc = 0.5 * (ul + uh)
                sig = NOISE_FRAC * h_full + 1.0
                u1, u2 = uc - half_w + rng.normal(0, sig), uc + half_w + rng.normal(0, sig)
                v1, v2 = vh + rng.normal(0, sig), vl + rng.normal(0, sig)
                u1, u2 = np.clip(sorted((u1, u2)), 0, IMG_W - 1)
                v1, v2 = np.clip(sorted((v1, v2)), 0, IMG_H - 1)
                score = float(np.clip(rng.uniform(0.55, 1.0) * (0.5 + 0.5 * frac), 0.05, 1.0))
                out.append((u1, v1, u2, v2, score))
            for _ in range(rng.poisson(FP_RATE)):
                hh = rng.uniform(60, 300)
                uc, vb = rng.uniform(0, IMG_W), rng.uniform(0.35 * IMG_H, IMG_H)
                out.append((uc - 0.15 * hh, vb - hh, uc + 0.15 * hh, vb, rng.uniform(0.3, 0.7)))
            dets[f][s] = np.array(out, np.float32).reshape(-1, 5)
    return dets, footvis, bodyvis
