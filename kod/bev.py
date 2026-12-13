"""Perspektif donusumu ile kus bakisi (BEV) oznitelik haritalari (Bolum IV-C, IV-E).

Her drone icin goruntu duzleminde ayak noktalarina Gauss lekeleri yerlestirilmis
bir oznitelik haritasi (1/8 cozunurluk) olusturulur ve kestirilen zemin
homografisi H_t^(s) ile Hg x Wg boyutlu BEV izgarasina bukulur (MVDet tarzi
oznitelik izdusumu). Tum gorusler kanal ekseninde yigilir (S x Hg x Wg);
ek olarak gorus kapsama haritasi ve onceki karenin ortalama BEV haritasi
(zamansal fuzyon) eklenir.
"""
from __future__ import annotations

import cv2
import numpy as np

from sahne import IMG_H, IMG_W

CELL = 0.25                    # BEV hucre boyu (m)
FS = 1.0 / 8.0                 # goruntu oznitelik haritasi olcegi
FW, FH = int(IMG_W * FS), int(IMG_H * FS)
S_FEAT = np.diag([FS, FS, 1.0])
BLOB_SIGMA = 1.0               # oznitelik haritasi piksellerinde


def grid_size(size):
    return int(round(size / CELL))


def bev_to_world(size):
    return np.array([[CELL, 0, CELL / 2], [0, CELL, CELL / 2], [0, 0, 1.0]])


def image_feature_map(det):
    m = np.zeros((FH, FW), np.float32)
    r = 3
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for u, v, sc in det:
        cu, cv_ = u * FS, v * FS
        iu, iv = int(round(cu)), int(round(cv_))
        g = sc * np.exp(-((xx + iu - cu) ** 2 + (yy + iv - cv_) ** 2) / (2 * BLOB_SIGMA ** 2))
        x0, x1, y0, y1 = iu - r, iu + r + 1, iv - r, iv + r + 1
        gx0, gy0 = max(0, -x0), max(0, -y0)
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(FW, x1), min(FH, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        m[y0c:y1c, x0c:x1c] = np.maximum(m[y0c:y1c, x0c:x1c],
                                         g[gy0:gy0 + (y1c - y0c), gx0:gx0 + (x1c - x0c)])
    return m


def warp_to_bev(feat, H_ground, size):
    """Goruntu oznitelik haritasini BEV izgarasina buker. Doner: (bev, kapsama)."""
    G = grid_size(size)
    M = S_FEAT @ H_ground @ bev_to_world(size)          # BEV pikseli -> oznitelik pikseli
    bev = cv2.warpPerspective(feat, M, (G, G), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))
    p = np.stack([jj.ravel(), ii.ravel(), np.ones(G * G)]) .T @ M.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = p[:, 0] / w, p[:, 1] / w
    cov = ((w > 0) & (u >= 0) & (u < FW) & (v >= 0) & (v < FH)).reshape(G, G).astype(np.float32)
    return bev * cov, cov


def build_inputs(dets, H_est, size, frames=None):
    """Kare basina ag girdisi: [S gorus haritasi, kapsama orani, onceki kare ortalamasi].

    dets[f][s]: tespitler, H_est (F,S,3,3): kestirilen zemin homografileri.
    Doner: X (F, S+2, G, G) float32.
    """
    F, S = H_est.shape[:2]
    frames = range(F) if frames is None else frames
    G = grid_size(size)
    views = {}
    covs = {}
    for f in frames:
        vf, cf = np.zeros((S, G, G), np.float32), np.zeros((S, G, G), np.float32)
        for s in range(S):
            vf[s], cf[s] = warp_to_bev(image_feature_map(dets[f][s]), H_est[f, s], size)
        views[f], covs[f] = vf, cf
    return views, covs


def assemble(views, covs, frames, view_mask=None):
    """Gorus haritalarini ag girdisine donusturur. view_mask: (S,) bool, False = drone devre disi."""
    frames = list(frames)
    S = views[frames[0]].shape[0]
    m = np.ones(S, np.float32) if view_mask is None else np.asarray(view_mask, np.float32)
    n_on = max(1.0, float(m.sum()))
    out, prev = [], None
    for f in frames:
        v = views[f] * m[:, None, None]
        cov = (covs[f] * m[:, None, None]).sum(0) / n_on      # aktif dronelar arasinda kapsama orani
        cur = v.sum(0) / n_on
        out.append(np.concatenate([v, cov[None], (cur if prev is None else prev)[None]], 0))
        prev = cur
    return np.stack(out).astype(np.float32)


def gt_heatmap(peds_xy, size, sigma=1.0):
    G = grid_size(size)
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))
    hm = np.zeros((G, G), np.float32)
    for x, y in peds_xy:
        cj, ci = x / CELL - 0.5, y / CELL - 0.5
        hm = np.maximum(hm, np.exp(-((jj - cj) ** 2 + (ii - ci) ** 2) / (2 * sigma ** 2)))
    return hm
