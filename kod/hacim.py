"""Iyilestirme 1: Cok yukseklikli (3B hacimsel) kus bakisi oznitelik izdusumu.

Makalede (Denklem 9) her gorus yalnizca z = 0 zemin duzlemine izdusurulur:
H = P[:, [0, 1, 3]]. Bu, kisinin ayak noktasinin gorunmesini varsayar; ayaklar
kapandiginda (baska yaya / kolon / goruntu siniri) kutu alt-merkezi yanlis
zemin noktasina duser. Burada goruntu oznitelikleri z = h_k (k = 1..Z) yatay
duzlemlerine ayri ayri izdusurulur:

    H_h = P[:, [0, 1, 3]] + h * P[:, 2] e_3^T                     (z = h duzlemi)

Hareketli dronede P bilinmez; goruntu kaydi yalnizca zemin homografisi H_t'yi
verir. Bilinen K ile H_t'den tam poz geri kazanilir (Zhang ayristirmasi):

    A = K^-1 H_t = s [r1 r2 t],  s = sign * sqrt(|a1| |a2|),
    r3 = r1 x r2  =>  P[:, 2] (H olceginde) = s K r3 = K (a1 x a2) / s

Isaret, gorunen bir zemin noktasinin derinligi pozitif olacak sekilde secilir.
Boylece her yukseklik duzlemi icin homografi, ek sensor gerekmeden kestirilen
H_t'den hesaplanir.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import expit

from bev import CELL, FH, FS, FW, S_FEAT, bev_to_world, grid_size
from sahne import IMG_H, IMG_W, K

HEIGHTS = (0.0, 0.6, 1.2, 1.7)      # izdusum duzlemleri (m)
K_INV = np.linalg.inv(K)


def vertical_column(H):
    """Zemin homografisinden P'nin 3. sutununu (H ile ayni olcekte) geri kazanir."""
    A = K_INV @ H
    a1, a2 = A[:, 0], A[:, 1]
    s = np.sqrt(np.linalg.norm(a1) * np.linalg.norm(a2))
    # goruntu merkezine dusen zemin noktasinin derinligi pozitif olmali
    g = np.linalg.solve(H, np.array([IMG_W / 2, IMG_H / 2, 1.0]))
    depth_sign = np.sign((H @ (g / g[2]))[2]) if abs(g[2]) > 1e-12 else 1.0
    s = s * (depth_sign if depth_sign != 0 else 1.0)
    return K @ np.cross(a1, a2) / s


def plane_homography(H, h, p3=None):
    """z = h yatay duzlemi icin dunya (x, y, 1) -> piksel homografisi."""
    if h == 0.0:
        return H
    p3 = vertical_column(H) if p3 is None else p3
    Hh = H.copy()
    Hh[:, 2] = Hh[:, 2] + h * p3
    return Hh


# ---------------------------------------------------------------- goruntu oznitelikleri
def foot_feature_map(boxes):
    """Makaledeki temsil: kutu alt-merkezine (ayak noktasi) Gauss lekesi."""
    m = np.zeros((FH, FW), np.float32)
    r, sig = 3, 1.0
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for u1, v1, u2, v2, sc in boxes:
        cu, cv_ = 0.5 * (u1 + u2) * FS, v2 * FS
        iu, iv = int(round(cu)), int(round(cv_))
        g = sc * np.exp(-((xx + iu - cu) ** 2 + (yy + iv - cv_) ** 2) / (2 * sig ** 2))
        x0, y0 = iu - r, iv - r
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(FW, iu + r + 1), min(FH, iv + r + 1)
        if x1c <= x0c or y1c <= y0c:
            continue
        m[y0c:y1c, x0c:x1c] = np.maximum(m[y0c:y1c, x0c:x1c], g[y0c - y0:y1c - y0, x0c - x0:x1c - x0])
    return m


def box_feature_map(boxes):
    """Govde temsili: kutunun dikey ekseni boyunca yatayda Gauss profilli serit.

    Kisinin gorunen her parcasi (bacak, govde, bas) kendi yuksekligindeki
    duzleme izdusuruldugunde ayni (x, y) konumunda ust uste biner."""
    m = np.zeros((FH, FW), np.float32)
    cols = np.arange(FW, dtype=np.float32)
    rows = np.arange(FH, dtype=np.float32)
    for u1, v1, u2, v2, sc in boxes:
        cu = 0.5 * (u1 + u2) * FS
        su = max(0.6, 0.25 * (u2 - u1) * FS)
        top, bot = v1 * FS, v2 * FS
        prof_u = np.exp(-(cols - cu) ** 2 / (2 * su ** 2))
        prof_v = expit((rows - top) / 0.5) * expit((bot - rows) / 0.5)
        m = np.maximum(m, sc * np.outer(prof_v, prof_u).astype(np.float32))
    return m


def warp_plane(feat, Hh, size):
    G = grid_size(size)
    M = S_FEAT @ Hh @ bev_to_world(size)
    bev = cv2.warpPerspective(feat, M, (G, G), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))
    p = np.stack([jj.ravel(), ii.ravel(), np.ones(G * G)]).T @ M.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = p[:, 0] / w, p[:, 1] / w
    cov = ((w > 0) & (u >= 0) & (u < FW) & (v >= 0) & (v < FH)).reshape(G, G).astype(np.float32)
    return bev * cov, cov


def build_volume(dets, H_est, size, frames, feature="box", heights=HEIGHTS):
    """Kare basina gorus x yukseklik hacmi.

    dets[f][s]: (n,5) [u1, v1, u2, v2, skor]; H_est (F,S,3,3).
    feature: "foot" (ayak noktasi), "box" (govde seridi) veya "hybrid" (z = 0'da ayak noktasi
    + her yukseklikte govde seridi; makalenin temsilini korur, 3B hacmi ona ekler).
    Doner: views[f] (S, Z', G, G) float16, covs[f] (S, G, G) float16 (zemin kapsama)."""
    S = H_est.shape[1]
    G = grid_size(size)
    if feature == "hybrid":
        planes = [("foot", 0.0)] + [("box", h) for h in heights]
    else:
        planes = [(feature, h) for h in heights]
    views, covs = {}, {}
    for f in frames:
        vf = np.zeros((S, len(planes), G, G), np.float16)
        cf = np.zeros((S, G, G), np.float16)
        for s in range(S):
            maps = {kind: (box_feature_map if kind == "box" else foot_feature_map)(dets[f][s])
                    for kind in {k for k, _ in planes}}
            H = H_est[f, s]
            p3 = vertical_column(H) if any(h > 0 for _, h in planes) else None
            for k, (kind, h) in enumerate(planes):
                b, c = warp_plane(maps[kind], plane_homography(H, h, p3), size)
                vf[s, k] = b
                if k == 0:
                    cf[s] = c
        views[f], covs[f] = vf, cf
    return views, covs


def assemble_volume(views, covs, frames, view_mask=None, priors=None):
    """Ag girdisi: [S*Z gorus-yukseklik kanali, kapsama orani, onceki kare ortalamasi, (iz onseli)].

    priors: {f: (G,G)} hareket telafili hafiza haritasi (Iyilestirme 2); None ise kanal eklenmez."""
    frames = list(frames)
    S, Z = views[frames[0]].shape[:2]
    m = np.ones(S, np.float32) if view_mask is None else np.asarray(view_mask, np.float32)
    n_on = max(1.0, float(m.sum()))
    out, prev = [], None
    for f in frames:
        v = views[f].astype(np.float32) * m[:, None, None, None]
        cov = (covs[f].astype(np.float32) * m[:, None, None]).sum(0) / n_on
        cur = v.sum((0, 1)) / (n_on * Z)
        ch = [v.reshape(S * Z, *v.shape[2:]), cov[None], (cur if prev is None else prev)[None]]
        if priors is not None:
            ch.append(priors[f][None])
        out.append(np.concatenate(ch, 0).astype(np.float16))
        prev = cur
    return np.stack(out)
