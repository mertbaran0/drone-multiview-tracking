"""Iyilestirmelerin gercek veride sinanmasi (WILDTRACK, Colab) - bagimsiz modul.

Simulasyondaki E4 ablasyonunun (A: ayak noktasi/zemin, B: govde/zemin,
C: govde/3B hacim, D: C + hareket telafili hafiza) gercek kamera goruntuleri ve
gercek YOLO kutulariyla tekrari. Yalnizca numpy, opencv, torch, scipy ile
metrikler.py ve takip.py dosyalarina bagimlidir; kalibrasyon kare basina
verilebildigi icin hem sabit (WILDTRACK) hem hareketli (simulasyon) kameralarla
calisir.

Girdi bicimleri:
  boxes[f][c]  : (n,5) [u1, v1, u2, v2, skor]  (piksel)
  cams[f][c]   : (K, R, t, W, H)  dunya birimi metre, P = K [R | t]
  gt[f]        : (ids (n,), xy (n,2))  metre
  grid         : Grid(x0, y0, x1, y1, hucre)
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from scipy.special import expit

from metrikler import detection_metrics, tracking_metrics
from takip import DT, BEVTracker

HEIGHTS = (0.0, 0.6, 1.2, 1.7)
FS = 1.0 / 8.0
CONFIGS = {
    "A": dict(feature="foot", heights=(0.0,), prior=False),
    "B": dict(feature="box", heights=(0.0,), prior=False),
    "C": dict(feature="box", heights=HEIGHTS, prior=False),
    "D": dict(feature="box", heights=HEIGHTS, prior=True),
    "E": dict(feature="hybrid", heights=HEIGHTS, prior=False),     # ayak (z=0) + 3B govde hacmi
    "F": dict(feature="hybrid", heights=HEIGHTS, prior=True),      # E + hareket telafili hafiza
}


class Grid:
    def __init__(self, x0, y0, x1, y1, cell=0.25):
        self.x0, self.y0, self.cell = x0, y0, cell
        self.Gx, self.Gy = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))

    def bev_to_world(self):
        c = self.cell
        return np.array([[c, 0, self.x0 + c / 2], [0, c, self.y0 + c / 2], [0, 0, 1.0]])


# ------------------------------------------------------------------ geometri
def plane_homography(K, R, t, z):
    """z yuksekligindeki yatay duzlem icin dunya (x, y, 1) -> piksel homografisi."""
    return K @ np.column_stack([R[:, 0], R[:, 1], R[:, 2] * z + np.ravel(t)])


def up_sign(R, t):
    """Dunya z ekseni yukari mi asagi mi (kamera merkezi zeminin ustunde olmali)."""
    C = -R.T @ np.ravel(t)
    return 1.0 if C[2] > 0 else -1.0


# ------------------------------------------------------------------ goruntu oznitelikleri
def foot_map(boxes, W, H):
    fw, fh = int(W * FS), int(H * FS)
    m = np.zeros((fh, fw), np.float32)
    cols, rows = np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32)
    for u1, v1, u2, v2, sc in boxes:
        cu, cv_ = 0.5 * (u1 + u2) * FS, v2 * FS
        g = np.outer(np.exp(-(rows - cv_) ** 2 / 2), np.exp(-(cols - cu) ** 2 / 2))
        m = np.maximum(m, sc * g.astype(np.float32))
    return m


def box_map(boxes, W, H):
    fw, fh = int(W * FS), int(H * FS)
    m = np.zeros((fh, fw), np.float32)
    cols, rows = np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32)
    for u1, v1, u2, v2, sc in boxes:
        cu = 0.5 * (u1 + u2) * FS
        su = max(0.6, 0.25 * (u2 - u1) * FS)
        prof_u = np.exp(-(cols - cu) ** 2 / (2 * su ** 2))
        prof_v = expit((rows - v1 * FS) / 0.5) * expit((v2 * FS - rows) / 0.5)
        m = np.maximum(m, sc * np.outer(prof_v, prof_u).astype(np.float32))
    return m


def _warp(feat, Hh, grid, with_cov):
    M = np.diag([FS, FS, 1.0]) @ Hh @ grid.bev_to_world()
    bev = cv2.warpPerspective(feat, M, (grid.Gx, grid.Gy), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if not with_cov:
        return bev, None
    jj, ii = np.meshgrid(np.arange(grid.Gx), np.arange(grid.Gy))
    p = np.stack([jj.ravel(), ii.ravel(), np.ones(jj.size)]).T @ M.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = p[:, 0] / w, p[:, 1] / w
    fh, fw = feat.shape
    cov = ((w > 0) & (u >= 0) & (u < fw) & (v >= 0) & (v < fh)).reshape(grid.Gy, grid.Gx).astype(np.float32)
    return bev * cov, cov


def build_views(boxes, cams, grid, heights, feature):
    """Doner: views (F, C, Z', Gy, Gx) float16, covs (F, C, Gy, Gx) float16.

    feature "hybrid": z = 0'da ayak noktasi + her yukseklikte govde seridi."""
    F, Cn = len(boxes), len(boxes[0])
    planes = ([("foot", 0.0)] + [("box", h) for h in heights]) if feature == "hybrid" else \
        [(feature, h) for h in heights]
    views = np.zeros((F, Cn, len(planes), grid.Gy, grid.Gx), np.float16)
    covs = np.zeros((F, Cn, grid.Gy, grid.Gx), np.float16)
    cov_cache = {}
    for f in range(F):
        for c in range(Cn):
            K, R, t, W, H = cams[f][c]
            maps = {kind: (box_map if kind == "box" else foot_map)(boxes[f][c], W, H) for kind in {k for k, _ in planes}}
            sgn = up_sign(R, t)
            key = (c, np.asarray(R).tobytes(), np.asarray(t).tobytes())
            for k, (kind, h) in enumerate(planes):
                need_cov = k == 0 and key not in cov_cache
                b, cov = _warp(maps[kind], plane_homography(K, R, t, sgn * h), grid, need_cov)
                if need_cov:
                    cov_cache[key] = cov
                views[f, c, k] = b * cov_cache[key]      # kamera arkasina dusen noktalari maskele
            covs[f, c] = cov_cache[key]
    return views, covs


def assemble(views, covs, idx, priors=None, view_mask=None):
    """[C*Z gorus-yukseklik, kapsama orani, onceki kare ortalamasi, (iz onseli)] kanallari."""
    F, Cn, Z = views.shape[:3]
    m = np.ones(Cn, np.float32) if view_mask is None else np.asarray(view_mask, np.float32)
    n_on = max(1.0, float(m.sum()))
    out, prev = [], None
    for f in idx:
        v = views[f].astype(np.float32) * m[:, None, None, None]
        cov = (covs[f].astype(np.float32) * m[:, None, None]).sum(0) / n_on
        cur = v.sum((0, 1)) / (n_on * Z)
        if prev is None:
            pf = f - 1 if f > 0 else f
            pv = views[pf].astype(np.float32) * m[:, None, None, None]
            prev = pv.sum((0, 1)) / (n_on * Z)
        ch = [v.reshape(Cn * Z, *v.shape[2:]), cov[None], prev[None]]
        if priors is not None:
            ch.append(priors[f][None])
        out.append(np.concatenate(ch, 0).astype(np.float16))
        prev = cur
    return np.stack(out)


# ------------------------------------------------------------------ ag
class Net(nn.Module):
    def __init__(self, in_ch, ch=32):
        super().__init__()

        def blk(i, o, d):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.ReLU(inplace=True))

        self.compress = nn.Sequential(nn.Conv2d(in_ch, ch, 1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(blk(ch, ch, 1), blk(ch, ch, 2), blk(ch, ch, 4), blk(ch, ch, 1))
        self.head = nn.Conv2d(ch, 1, 1)
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x):
        return self.head(self.body(self.compress(x)))


def focal_loss(logits, gt, alpha=2, beta=4):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    pos_l = -torch.log(p) * (1 - p) ** alpha * pos
    neg_l = -torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * (1 - pos)
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1)


def gt_heat(xy, grid, sigma=1.0):
    jj, ii = np.meshgrid(np.arange(grid.Gx), np.arange(grid.Gy))
    hm = np.zeros((grid.Gy, grid.Gx), np.float32)
    for x, y in xy:
        cj, ci = (x - grid.x0) / grid.cell - 0.5, (y - grid.y0) / grid.cell - 0.5
        hm = np.maximum(hm, np.exp(-((jj - cj) ** 2 + (ii - ci) ** 2) / (2 * sigma ** 2)))
    return hm


def train(X, Y, epochs, seed, device, bs=8, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(X.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)[:, None]
    hist = []
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb, yb = Xt[idx].float(), Yt[idx].float()
            if rng.random() < 0.5:
                xb, yb = torch.flip(xb, (3,)), torch.flip(yb, (3,))
            if rng.random() < 0.5:
                xb, yb = torch.flip(xb, (2,)), torch.flip(yb, (2,))
            loss = focal_loss(model(xb.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(X))
    return model, hist


@torch.no_grad()
def predict(model, X, device, bs=16):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).float().to(device))).cpu().numpy()[:, 0])
    return np.concatenate(out)


def decode(heat, thr, grid):
    h = torch.from_numpy(np.ascontiguousarray(heat))[None, None]
    peaks = ((h == Fnn.max_pool2d(h, 3, 1, 1)) & (h > thr))[0, 0].numpy()
    out = []
    for i, j in zip(*np.nonzero(peaks)):
        i0, i1, j0, j1 = max(0, i - 1), min(grid.Gy, i + 2), max(0, j - 1), min(grid.Gx, j + 2)
        w = heat[i0:i1, j0:j1]
        gi, gj = np.mgrid[i0:i1, j0:j1]
        ci, cj = (w * gi).sum() / w.sum(), (w * gj).sum() / w.sum()
        out.append((grid.x0 + (cj + 0.5) * grid.cell, grid.y0 + (ci + 0.5) * grid.cell, heat[i, j]))
    return np.array(out, np.float32).reshape(-1, 3)


# ------------------------------------------------------------------ hafiza (iz onseli)
def render_prior(points, amps, grid, sigma=1.5):
    jj, ii = np.meshgrid(np.arange(grid.Gx), np.arange(grid.Gy))
    hm = np.zeros((grid.Gy, grid.Gx), np.float32)
    for (x, y), a in zip(points, amps):
        cj, ci = (x - grid.x0) / grid.cell - 0.5, (y - grid.y0) / grid.cell - 0.5
        hm = np.maximum(hm, a * np.exp(-((jj - cj) ** 2 + (ii - ci) ** 2) / (2 * sigma ** 2)))
    return hm


def gt_priors(gt, idx, grid, seed=0, pos_noise=0.15, p_drop=0.15, fp_rate=1.0):
    """Egitim onseli: kimlik bazinda f-1, f-2 konumlarindan sabit hiz ongorusu + gurultu."""
    rng = np.random.default_rng(seed)
    out = {}
    for f in idx:
        pts, amps = [], []
        if f >= 1:
            prev1 = dict(zip(gt[f - 1][0].tolist(), gt[f - 1][1]))
            prev2 = dict(zip(gt[f - 2][0].tolist(), gt[f - 2][1])) if f >= 2 else {}
            for pid, p1 in prev1.items():
                if rng.random() < p_drop:
                    continue
                pred = p1 + (p1 - prev2[pid] if pid in prev2 else 0.0) + rng.normal(0, pos_noise, 2)
                a = rng.uniform(0.5, 1.0) * (0.7 ** rng.integers(1, 4) if rng.random() < 0.1 else 1.0)
                pts.append(pred)
                amps.append(a)
        for _ in range(rng.poisson(fp_rate)):
            pts.append([rng.uniform(grid.x0, grid.x0 + grid.Gx * grid.cell),
                        rng.uniform(grid.y0, grid.y0 + grid.Gy * grid.cell)])
            amps.append(rng.uniform(0.3, 0.7))
        out[f] = render_prior(pts, amps, grid)
    return out


def tracker_prior(trk, grid):
    pts, amps = [], []
    for t in trk.tracks:
        if t.hits >= trk.min_hits:
            pts.append(t.x[:2] + DT * t.x[2:])
            amps.append(0.9 * 0.7 ** t.misses)
    return render_prior(pts, amps, grid)


def run_online(model, Xn, thr, grid, trk_kw, device):
    trk = BEVTracker(**trk_kw)
    dets, tracks = [], []
    for x in Xn:
        xin = np.concatenate([x.astype(np.float32), tracker_prior(trk, grid)[None]], 0)[None]
        d = decode(predict(model, xin, device)[0], thr, grid)
        dets.append(d)
        tracks.append(trk.step(d[:, :2]))
    return dets, tracks


# ------------------------------------------------------------------ deney
def _evaluate(dets, tracks, gt, idx):
    gts = [gt[f][1] for f in idx]
    res = detection_metrics(gts, [d[:, :2] for d in dets])
    res.update(tracking_metrics(gts, [gt[f][0] for f in idx], tracks))
    return res


THRS = np.arange(0.15, 0.86, 0.05)


def run_config(cname, boxes, cams, grid, gt, splits, seed, epochs, device, trk_kw, views=None, log=print):
    cc = CONFIGS[cname]
    tr, va, te = splits
    if views is None:
        views = build_views(boxes, cams, grid, cc["heights"], cc["feature"])
    V, Cv = views
    allf = np.arange(0, max(tr.max(), va.max()) + 1)
    pri = gt_priors(gt, allf, grid, seed) if cc["prior"] else None
    X = assemble(V, Cv, allf, priors=pri)
    Y = np.stack([gt_heat(gt[f][1], grid) for f in allf]).astype(np.float16)
    t0 = time.time()
    model, hist = train(X[tr], Y[tr], epochs, seed, device)
    best = (-1e9, 0.5)
    Xv = assemble(V, Cv, va)
    if cc["prior"]:
        for thr in THRS:
            d, tk = run_online(model, Xv, thr, grid, trk_kw, device)
            best = max(best, (_evaluate(d, tk, gt, va)["MODA"], float(thr)))
    else:
        hv = predict(model, Xv, device)
        for thr in THRS:
            d = [decode(h, thr, grid) for h in hv]
            best = max(best, (detection_metrics([gt[f][1] for f in va], [x[:, :2] for x in d])["MODA"], float(thr)))
    thr = best[1]
    Xt = assemble(V, Cv, te)
    if cc["prior"]:
        dets, tracks = run_online(model, Xt, thr, grid, trk_kw, device)
    else:
        dets = [decode(h, thr, grid) for h in predict(model, Xt, device)]
        trk = BEVTracker(**trk_kw)
        tracks = [trk.step(d[:, :2]) for d in dets]
    res = _evaluate(dets, tracks, gt, te)
    log(f"  {cname} tohum {seed}: {time.time() - t0:.0f}s esik {thr:.2f} MODA {res['MODA']:.1f} MODP {res['MODP']:.1f} "
        f"P {res['Precision']:.1f} R {res['Recall']:.1f} MOTA {res['MOTA']:.1f} IDF1 {res['IDF1']:.1f}")
    return {"esik": thr, "metrikler": res, "kayip": hist}


def run_all(boxes, cams, grid, gt, splits, seeds=(0, 1, 2), epochs=30, device="cpu",
            trk_kw=None, configs="ABCDEF", log=print):
    trk_kw = trk_kw or dict(gate=1.5, max_age=3, min_hits=2, q_vel=0.15)
    out = {}
    cache = {}
    for cname in configs:
        cc = CONFIGS[cname]
        key = (cc["feature"], cc["heights"])
        if key not in cache:
            cache.clear()
            t0 = time.time()
            cache[key] = build_views(boxes, cams, grid, cc["heights"], cc["feature"])
            log(f"{cname}: oznitelik hacmi {time.time() - t0:.0f}s, boyut {cache[key][0].shape}")
        runs = [run_config(cname, boxes, cams, grid, gt, splits, sd, epochs, device, trk_kw, cache[key], log)
                for sd in seeds]
        keys = runs[0]["metrikler"].keys()
        out[cname] = {"metrikler": {k: {"ort": float(np.mean([r["metrikler"][k] for r in runs])),
                                        "std": float(np.std([r["metrikler"][k] for r in runs]))} for k in keys},
                      "esikler": [r["esik"] for r in runs], "n_tohum": len(runs)}
        m = out[cname]["metrikler"]
        log(f"{cname} ozet: MODA {m['MODA']['ort']:.1f}+-{m['MODA']['std']:.1f} MOTA {m['MOTA']['ort']:.1f} "
            f"IDF1 {m['IDF1']['ort']:.1f}")
    return out
