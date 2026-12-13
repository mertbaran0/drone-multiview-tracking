"""BEV uzayinda cok-gorus + zamansal oznitelik fuzyon agi (Bolum IV-E, IV-F).

Girdi: S gorusun BEV oznitelik haritalari + kapsama orani + onceki karenin
BEV haritasi (zamansal fuzyon). Ag, genisletilmis (dilated) evrisimlerle buyuk
alici alan elde eder (MVDet'te oldugu gibi) ve bir merkez isi haritasi uretir.
Kayip: CenterNet tarzi odak (focal) kaybi. Kod cozme: 3x3 maks-havuzlama NMS +
esik, alt-hucre hassasiyeti icin 3x3 agirlikli merkez.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from bev import CELL

torch.set_num_threads(4)


class BEVFusionNet(nn.Module):
    def __init__(self, in_ch: int = 10, ch: int = 32):
        super().__init__()

        def blk(i, o, d):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.ReLU(inplace=True))

        # 1) gorus yigini sikistirma (1x1), 2) uzamsal baglam (genisletilmis evrisimler)
        self.compress = nn.Sequential(nn.Conv2d(in_ch, ch, 1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(blk(ch, ch, 1), blk(ch, ch, 2), blk(ch, ch, 4), blk(ch, ch, 1))
        self.head = nn.Conv2d(ch, 1, 1)
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x):
        return self.head(self.body(self.compress(x)))


def focal_loss(logits, gt, alpha=2, beta=4):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    neg = 1 - pos
    pos_l = -torch.log(p) * (1 - p) ** alpha * pos
    neg_l = -torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * neg
    n = pos.sum().clamp(min=1)
    return (pos_l.sum() + neg_l.sum()) / n


def _augment(x, y, rng):
    k = int(rng.integers(0, 4))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if rng.random() < 0.5:
        x, y = torch.flip(x, (3,)), torch.flip(y, (3,))
    return x, y


def _view_dropout(x, rng, n_views=8, Z=1):
    """Rastgele dronelari kapatir (kamera kaybi dayanikliligi icin egitim artirmasi).

    Kanal duzeni: [drone0 (Z yukseklik), drone1, ..., kapsama, onceki kare, (iz onseli)]."""
    x = x.clone()
    base = n_views * Z
    for b in range(x.shape[0]):
        if rng.random() < 0.6:
            k = int(rng.integers(1, n_views - 1))
            off = rng.choice(n_views, k, replace=False)
            on = np.setdiff1d(np.arange(n_views), off)
            for s in off:
                x[b, s * Z:(s + 1) * Z] = 0
            # kapsama ve onceki-kare kanallarini aktif dronelara gore olcekle (iz onseli olceklenmez)
            x[b, base] *= n_views / len(on)
            x[b, base + 1] *= n_views / len(on)
    return x


def train_model(X, Y, epochs=25, bs=8, lr=1e-3, init=None, seed=0, view_dropout=False, log=None, Z=1):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BEVFusionNet(X.shape[1])
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(X) / bs)))
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)[:, None]
    hist = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb, yb = _augment(Xt[idx].float(), Yt[idx].float(), rng)
            if view_dropout:
                xb = _view_dropout(xb, rng, Z=Z)
            loss = focal_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(X))
        if log:
            log(f"    epoch {ep + 1}/{epochs} kayip {hist[-1]:.4f}")
    return model, hist


@torch.no_grad()
def predict(model, X, bs=16):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).float())).numpy()[:, 0])
    return np.concatenate(out)


def decode(heat, thr):
    """Isi haritasindan dunya koordinatlarinda tespitler: (n,3) [x, y, skor]."""
    h = torch.from_numpy(heat)[None, None]
    mx = Fnn.max_pool2d(h, 3, 1, 1)
    peaks = ((h == mx) & (h > thr))[0, 0].numpy()
    ii, jj = np.nonzero(peaks)
    out = []
    G = heat.shape[0]
    for i, j in zip(ii, jj):
        i0, i1, j0, j1 = max(0, i - 1), min(G, i + 2), max(0, j - 1), min(G, j + 2)
        w = heat[i0:i1, j0:j1]
        gi, gj = np.mgrid[i0:i1, j0:j1]
        ci, cj = (w * gi).sum() / w.sum(), (w * gj).sum() / w.sum()
        out.append(((cj + 0.5) * CELL, (ci + 0.5) * CELL, heat[i, j]))
    return np.array(out, np.float32).reshape(-1, 3)
