"""Dinamik kamera kalibrasyonu (Bolum IV-A) ve goruntu kaydi (Bolum IV-D).

* PnP: Sahnedeki satranc tahtasi koseleri (bilinen 3B dunya noktalari) ile
  goruntudeki 2B koseler eslestirilerek her karede [R|t] yeniden kestirilir
  (Denklem 3 ve 7).
* Goruntu kaydi: Guncel kare referans kareye oznitelik eslemesiyle hizalanir:
  SIFT anahtar noktalari ve tanimlayicilari (Denklem 10-11), Lowe oran testi
  (tau = 0.8) + simetrik (karsilikli) en yakin komsu eslemesi (Denklem 12),
  RANSAC ile homografi kestirimi (Denklem 13) ve guven skoru c = |inlier|/|M|
  (Denklem 14).
"""
from __future__ import annotations

import cv2
import numpy as np

from sahne import IMG_H, IMG_W, K, PED_H, PED_R, column_aabb, ground_homography, project, projection, seg_hits_aabb
from render import S_REN

RATIO_TAU = 0.8
MIN_VISIBLE = 0.5   # kismi tespit (ChArUco benzeri): koselerin en az %50si gorunmeli


# ================================================================= PnP kalibrasyonu
def detect_board_corners(cfg, corners_list, R, C, peds_xy, rng, sigma):
    """Bir drone goruntusunde tespit edilen tahta koseleri.

    Bir tahta, tum koseleri goruntu icindeyse, goruntudeki kare boyu yeterince
    buyukse (>= 10 px) ve koselerin en az %50'si engelsiz (kolon/yaya) ise
    'tespit edilir'; yalnizca engelsiz koseler kullanilir (ChArUco benzeri).
    Kose konumlarina sigma piksellik Gauss gurultusu eklenir (kose bulma hatasi).
    """
    P = projection(R, C)
    aabb = column_aabb(cfg)
    obj, img = [], []
    for B in corners_list:
        uv, z = project(P, B)
        if (z < 0.5).any():
            continue
        if (uv[:, 0] < 5).any() or (uv[:, 0] > IMG_W - 5).any() or (uv[:, 1] < 5).any() or (uv[:, 1] > IMG_H - 5).any():
            continue
        # goruntudeki kare boyu (7 sutunluk izgarada komsu koseler)
        ncol = 7 if np.ptp(B[:7, 0]) > 1e-6 and np.allclose(B[:7, 1], B[0, 1]) else 5
        d = np.linalg.norm(uv[1:] - uv[:-1], axis=1)
        d = d[np.arange(len(d)) % ncol != ncol - 1]
        if np.median(d) < 10:
            continue
        vis = np.ones(len(B), bool)
        for k, X in enumerate(B):
            if aabb is not None and seg_hits_aabb(C, X, *aabb):
                vis[k] = False
                continue
            # yaya kosenin uzerinde ya da gorus isininda mi
            if np.min(np.linalg.norm(peds_xy - X[:2], axis=1)) < PED_R + 0.1:
                vis[k] = False
                continue
            v = X[:2] - C[:2]
            w = peds_xy - C[:2]
            t = np.clip((w @ v) / (v @ v), 0, 1)
            dist = np.linalg.norm(peds_xy - (C[:2] + t[:, None] * v), axis=1)
            zt = C[2] + t * (X[2] - C[2])
            if ((dist < PED_R) & (zt < PED_H) & (t < 0.999)).any():
                vis[k] = False
        if vis.mean() < MIN_VISIBLE:
            continue
        obj.append(B[vis])
        img.append(uv[vis] + rng.normal(0, sigma, (int(vis.sum()), 2)))
    if not obj:
        return None, None, 0
    return np.vstack(obj), np.vstack(img), len(obj)


def pnp_pose(obj, img):
    """Duzlemsel hedef (z=0) icin IPPE + Levenberg-Marquardt inceltmesi."""
    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj.astype(np.float64), img.astype(np.float64), K, None, rvec, tvec)
    Rm, _ = cv2.Rodrigues(rvec)
    return Rm, tvec.ravel()


def pnp_track(cfg, sim, corners_list, sigma=0.8, seed=0):
    """Tum kareler/dronelar icin PnP tabanli zemin homografisi kestirimi.

    Tahta goremeyen karede bir onceki kestirim korunur (bayat kalibrasyon).
    """
    rng = np.random.default_rng(seed)
    F, S = sim["H"].shape[:2]
    H = np.zeros((F, S, 3, 3))
    nboards = np.zeros((F, S), int)
    for s in range(S):
        prev, first = None, None
        for f in range(F):
            obj, img, nb = detect_board_corners(cfg, corners_list, sim["R"][f, s], sim["C"][f, s],
                                                sim["peds"][f], rng, sigma)
            nboards[f, s] = nb
            pose = pnp_pose(obj, img) if nb > 0 and len(obj) >= 6 else None
            if pose is not None:
                Rm, t = pose
                prev = ground_homography(K @ np.hstack([Rm, t[:, None]]))
                if first is None:
                    first = f
            H[f, s] = prev if prev is not None else np.eye(3)
        if first is None:
            raise RuntimeError(f"drone {s} hic kalibre edilemedi")
        H[:first, s] = H[first, s]   # ilk basarili kalibrasyondan onceki kareler
    return H, nboards


# ================================================================= goruntu kaydi
_sift = None


def sift_features(img):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)
    kp, desc = _sift.detectAndCompute(img, None)
    pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    return pts, desc


_bf = cv2.BFMatcher(cv2.NORM_L2)


def symmetric_ratio_match(desc_cur, desc_ref, tau=RATIO_TAU):
    """Lowe oran testi (Denklem 12) + karsilikli en iyi esleme dogrulamasi."""
    if desc_cur is None or desc_ref is None or len(desc_cur) < 2 or len(desc_ref) < 2:
        return np.zeros((0, 2), int)
    fwd = _bf.knnMatch(desc_cur, desc_ref, k=2)
    bwd = _bf.match(desc_ref, desc_cur)
    best_back = {m.queryIdx: m.trainIdx for m in bwd}
    out = []
    for pair in fwd:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < tau * n.distance and best_back.get(m.trainIdx, -1) == m.queryIdx:
            out.append((m.queryIdx, m.trainIdx))
    return np.array(out, int).reshape(-1, 2)


def ransac_homography(src, dst, seed, thresh=2.0, max_iter=2000, conf=0.999):
    """Tohumlanabilir RANSAC (Denklem 13). Rastgele 4'lu orneklerden DLT,
    en cok inlier'a sahip model, ardindan inlier'larla en kucuk kareler inceltmesi.
    Doner: H (src->dst), inlier maskesi, guven skoru c (Denklem 14).
    """
    n = len(src)
    if n < 8:
        return None, np.zeros(n, bool), 0.0
    rng = np.random.default_rng(seed)
    srch = np.hstack([src, np.ones((n, 1))])
    best_inl, best_cnt = None, -1
    it, needed = 0, max_iter
    while it < min(needed, max_iter):
        it += 1
        idx = rng.choice(n, 4, replace=False)
        try:
            Hc = cv2.getPerspectiveTransform(src[idx].astype(np.float32), dst[idx].astype(np.float32))
        except cv2.error:
            continue
        p = srch @ Hc.T
        with np.errstate(divide="ignore", invalid="ignore"):
            proj = p[:, :2] / p[:, 2:3]
        err = np.linalg.norm(proj - dst, axis=1)
        inl = err < thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
            w = cnt / n
            if w > 0:
                needed = int(np.ceil(np.log(1 - conf) / np.log(max(1e-12, 1 - w ** 4))))
    if best_cnt < 4:
        return None, np.zeros(n, bool), 0.0
    H, _ = cv2.findHomography(src[best_inl], dst[best_inl], 0)
    if H is None:
        return None, best_inl, 0.0
    # inceltilmis modelle inlier kumesini guncelle
    p = srch @ H.T
    inl = np.linalg.norm(p[:, :2] / p[:, 2:3] - dst, axis=1) < thresh
    return H / H[2, 2], inl, float(inl.sum()) / n


def registration_homography(H_ref_ground, pts_cur, pts_ref, seed):
    """Guncel karenin zemin homografisi: H_t = G^-1 * H_ref, G: guncel -> referans
    (render olceginde kestirilir, tam cozunurluge tasinir)."""
    G_small, inl, c = ransac_homography(pts_cur, pts_ref, seed)
    if G_small is None:
        return None, 0, c
    G = np.linalg.inv(S_REN) @ G_small @ S_REN
    H = np.linalg.inv(G) @ H_ref_ground
    return H / H[2, 2], int(inl.sum()), c


# ================================================================= degerlendirme
def bev_projection_error(H_true, H_est, size, step=1.0):
    """Gercek ve kestirilen homografinin zemin uzerindeki konum hatasi (m).

    Alan icindeki, kamerada gorunen izgara noktalari gercek H ile goruntuye
    izdusurulur, kestirilen H^-1 ile zemine geri tasinir; ortalama Oklid hatasi.
    """
    g = np.arange(step / 2, size, step)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1)
    uvw = pts @ H_true.T
    ok = uvw[:, 2] > 0
    uv = uvw[:, :2] / uvw[:, 2:3]
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMG_H)
    if ok.sum() == 0:
        return np.nan
    back = np.hstack([uv[ok], np.ones((ok.sum(), 1))]) @ np.linalg.inv(H_est).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = back[:, :2] / back[:, 2:3]
    err = np.linalg.norm(xy - pts[ok, :2], axis=1)
    err = np.where(back[:, 2] * uvw[ok, 2] > 0, err, 50.0)   # ufkun arkasina dusen -> buyuk hata
    return float(np.mean(np.minimum(err, 50.0)))
