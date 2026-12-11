"""Drone kamera goruntulerinin sentezi (Unreal Engine render'inin hafif karsiligi).

Zemin, prosedurel bir dokuyla (cimento veya parke tasi) ve uzerine boyanmis
satranc tahtasi kalibrasyon desenleriyle modellenir. Her drone goruntusu,
gercek zemin homografisiyle dokunun perspektif bukulmesi, gokyuzu maskesi,
kolon ve yayalarin (ressam algoritmasiyla) cizimi ve sensor gurultusuyle uretilir.
Goruntuler 1920x1080'in 1/3'u olan 640x360 cozunurlukte uretilir.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sahne import FX, IMG_H, IMG_W, K, PED_H, SceneConfig, project, projection

TEX_RES = 0.04         # doku cozunurlugu (m/piksel)
MARGIN = 25.0          # alan disindaki zemin payi (m)
SCALE = 1.0 / 3.0      # render olcegi
RW, RH = int(IMG_W * SCALE), int(IMG_H * SCALE)
S_REN = np.diag([SCALE, SCALE, 1.0])

SQ = 0.3               # satranc karesi kenari (m)
NSX, NSY = 8, 6        # kare sayisi -> 7x5 ic kose


def _noise(rng, n, scale, amp):
    small = rng.normal(size=(max(2, n // scale), max(2, n // scale))).astype(np.float32)
    return cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC) * amp


def board_corners(cfg: SceneConfig) -> list[np.ndarray]:
    """Her tahtanin 3B ic kose koordinatlari (35x3, z=0)."""
    out = []
    for cx, cy, rot in cfg.boards:
        nx, ny = (NSY, NSX) if rot else (NSX, NSY)
        x0, y0 = cx - nx * SQ / 2, cy - ny * SQ / 2
        pts = [(x0 + i * SQ, y0 + j * SQ, 0.0) for j in range(1, ny) for i in range(1, nx)]
        out.append(np.array(pts))
    return out


def make_texture(cfg: SceneConfig) -> dict:
    rng = np.random.default_rng(cfg.seed + 1000)
    L = cfg.size
    n = int(round((L + 2 * MARGIN) / TEX_RES))
    origin = -MARGIN
    coords = origin + np.arange(n) * TEX_RES
    X, Y = np.meshgrid(coords, coords)
    inside = (X >= 0) & (X <= L) & (Y >= 0) & (Y <= L)

    if cfg.texture == "cement":
        tex = 128 + _noise(rng, n, 4, 5) + _noise(rng, n, 16, 9) + _noise(rng, n, 64, 14)
        # 1 m'lik karo derzleri
        seam = ((np.abs(((X + 0.5) % 1.0) - 0.5) < 0.025) | (np.abs(((Y + 0.5) % 1.0) - 0.5) < 0.025))
        tex = np.where(seam & inside, tex - 22, tex)
    else:  # parke tasi: Voronoi hucreleri
        seeds = rng.uniform(origin, origin + n * TEX_RES, size=(int((n * TEX_RES / 0.28) ** 2), 2))
        tree = cKDTree(seeds)
        pts = np.stack([X.ravel(), Y.ravel()], 1)
        dd, ii = tree.query(pts, k=2, workers=-1)
        cell = rng.normal(115, 22, len(seeds))[ii[:, 0]].reshape(n, n)
        border = ((dd[:, 1] - dd[:, 0]) < 0.035).reshape(n, n)
        tex = np.where(border, 55.0, cell) + _noise(rng, n, 4, 6)
    tex = tex.astype(np.float32)

    # alan disi: koyu, puruzlu zemin
    outside_tex = 92 + _noise(rng, n, 3, 10) + _noise(rng, n, 40, 12)
    tex = np.where(inside, tex, outside_tex)

    # rastgele lekeler (SIFT icin ayirt edici yerel desenler)
    tex = tex.copy()
    for _ in range(int(9000 * (L + 2 * MARGIN) ** 2 / 80 ** 2)):
        c = (int(rng.integers(0, n)), int(rng.integers(0, n)))
        r = int(rng.integers(2, 9))
        cv2.circle(tex, c, r, float(rng.choice([45, 205]) + rng.normal(0, 15)), -1, lineType=cv2.LINE_AA)

    # alan siniri (beyaz cizgi)
    a, b = int((0 - origin) / TEX_RES), int((L - origin) / TEX_RES)
    cv2.rectangle(tex, (a, a), (b, b), 225.0, 3)

    # satranc tahtalari
    for cx, cy, rot in cfg.boards:
        nx, ny = (NSY, NSX) if rot else (NSX, NSY)
        x0, y0 = cx - nx * SQ / 2, cy - ny * SQ / 2
        for i in range(nx):
            for j in range(ny):
                c0 = int(round((x0 + i * SQ - origin) / TEX_RES))
                r0 = int(round((y0 + j * SQ - origin) / TEX_RES))
                c1 = int(round((x0 + (i + 1) * SQ - origin) / TEX_RES))
                r1 = int(round((y0 + (j + 1) * SQ - origin) / TEX_RES))
                tex[r0:r1, c0:c1] = 18.0 if (i + j) % 2 == 0 else 238.0

    tex = np.clip(tex, 0, 255).astype(np.uint8)
    T = np.array([[TEX_RES, 0, origin], [0, TEX_RES, origin], [0, 0, 1.0]])  # doku pikseli -> dunya
    return {"tex": tex, "T": T, "corners": board_corners(cfg)}


# render pikselleri icin K^-1 isinlari (bir kez hesaplanir)
_uu, _vv = np.meshgrid((np.arange(RW) + 0.5) / SCALE, (np.arange(RH) + 0.5) / SCALE)
_RAYS = np.linalg.inv(K) @ np.stack([_uu.ravel(), _vv.ravel(), np.ones(_uu.size)])


def render_view(texinfo: dict, cfg: SceneConfig, R: np.ndarray, C: np.ndarray, H: np.ndarray,
                peds_xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    M = S_REN @ H @ texinfo["T"]
    img = cv2.warpPerspective(texinfo["tex"], M, (RW, RH), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    # gokyuzu maskesi: zemine ulasmayan isinlar
    d = R.T @ _RAYS
    with np.errstate(divide="ignore"):
        tground = np.where(d[2] < -1e-4, -C[2] / d[2], np.inf)
    sky = (tground > 140.0).reshape(RH, RW)
    sky_val = np.linspace(205, 175, RH, dtype=np.float32)[:, None] * np.ones((1, RW), np.float32)
    img = np.where(sky, sky_val, img)

    P = projection(R, C)
    objs = []  # (uzaklik, tur, veri)
    if cfg.column is not None:
        x0, y0, x1, y1, h = cfg.column
        corners = np.array([[x, y, z] for z in (0, h) for x in (x0, x1) for y in (y0, y1)])
        objs.append((np.linalg.norm(corners.mean(0) - C), "col", corners))
    for i, (x, y) in enumerate(peds_xy):
        objs.append((np.linalg.norm(np.array([x, y, 0.9]) - C), "ped", (i, x, y)))
    objs.sort(key=lambda o: -o[0])

    for dist, kind, data in objs:
        if kind == "col":
            uv, z = project(P, data)
            if (z < 0.2).any():
                continue
            hull = cv2.convexHull((uv * SCALE).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, float(cfg.column_shade), lineType=cv2.LINE_AA)
            edges = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
            for a, b in edges:
                pa, pb = (uv[a] * SCALE).astype(int), (uv[b] * SCALE).astype(int)
                cv2.line(img, tuple(pa), tuple(pb), float(cfg.column_shade + 35), 1, cv2.LINE_AA)
        else:
            i, x, y = data
            uv, z = project(P, np.array([[x, y, 0.0], [x, y, PED_H]]))
            if (z < 0.5).any():
                continue
            w = 0.5 * FX * SCALE / z[0]
            (uf, vf), (uh, vh) = uv[0] * SCALE, uv[1] * SCALE
            shade = float(40 + (i * 53) % 170)
            pts = np.array([[uh - w / 2, vh + w * 0.6], [uh + w / 2, vh + w * 0.6],
                            [uf + w / 2, vf], [uf - w / 2, vf]], np.int32)
            cv2.fillConvexPoly(img, pts, shade, lineType=cv2.LINE_AA)
            cv2.circle(img, (int(uh), int(vh + w * 0.3)), max(1, int(w * 0.3)), shade * 0.6 + 40, -1, cv2.LINE_AA)

    img += rng.normal(0, 2.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)
