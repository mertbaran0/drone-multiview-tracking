"""Tespit ve takip metrikleri (Bolum V-A).

Eslestirme BEV duzleminde Oklid mesafesiyle, r = 0.5 m esikle yapilir
(WILDTRACK/MultiviewX degerlendirme protokolu).
  MODA = 1 - (FP + FN) / GT
  MODP = sum(1 - d/r) / TP              (konumsal hassasiyet)
  MOTA = 1 - (FP + FN + IDSW) / GT
  MOTP = 1 - ortalama(d)/r              (yuzde olarak raporlanir)
  IDF1 = 2 IDTP / (GT tespit sayisi + hipotez sayisi)
  MT   = iz omrunun >= %80'inde eslesen GT yorungelerinin orani
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

R_MATCH = 0.5


def _assign(gt, hyp, r=R_MATCH):
    if len(gt) == 0 or len(hyp) == 0:
        return [], np.zeros((len(gt), len(hyp)))
    d = np.linalg.norm(gt[:, None, :2] - hyp[None, :, :2], axis=2)
    cost = np.where(d <= r, d, 1e6)
    ri, ci = linear_sum_assignment(cost)
    return [(i, j, d[i, j]) for i, j in zip(ri, ci) if d[i, j] <= r], d


def detection_metrics(gt_frames, det_frames, r=R_MATCH):
    TP = FP = FN = 0
    sim = 0.0
    for gt, det in zip(gt_frames, det_frames):
        m, _ = _assign(np.asarray(gt), np.asarray(det), r)
        TP += len(m)
        FP += len(det) - len(m)
        FN += len(gt) - len(m)
        sim += sum(1 - d / r for _, _, d in m)
    GT = TP + FN
    return {
        "MODA": 100 * (1 - (FP + FN) / max(1, GT)),
        "MODP": 100 * sim / max(1, TP),
        "Precision": 100 * TP / max(1, TP + FP),
        "Recall": 100 * TP / max(1, GT),
    }


def tracking_metrics(gt_frames, gt_ids, trk_frames, r=R_MATCH):
    """gt_frames[f]: (n,2), gt_ids[f]: (n,), trk_frames[f]: [(id, x, y)]."""
    FP = FN = IDSW = 0
    n_gt = n_hyp = 0
    dists = []
    last_match = {}                          # gt_id -> hyp_id (CLEAR-MOT)
    gt_len, gt_hit = {}, {}
    pair_count = {}                          # (gt_id, hyp_id) -> esles sayisi (IDF1)
    hyp_ids_all = set()
    for gt, gid, trk in zip(gt_frames, gt_ids, trk_frames):
        gt = np.asarray(gt)
        hid = np.array([t[0] for t in trk], int)
        hyp = np.array([[t[1], t[2]] for t in trk]).reshape(-1, 2)
        n_gt += len(gt)
        n_hyp += len(hyp)
        hyp_ids_all.update(hid.tolist())
        for g in gid:
            gt_len[g] = gt_len.get(g, 0) + 1
        # --- CLEAR-MOT: once onceki eslesmeleri koru, sonra Macar algoritmasi
        d = np.linalg.norm(gt[:, None] - hyp[None], axis=2) if len(gt) and len(hyp) else np.zeros((len(gt), len(hyp)))
        used_g, used_h, matches = set(), set(), []
        hidx = {h: k for k, h in enumerate(hid)}
        for i, g in enumerate(gid):
            h = last_match.get(g)
            if h is not None and h in hidx and d[i, hidx[h]] <= r and hidx[h] not in used_h:
                matches.append((i, hidx[h]))
                used_g.add(i)
                used_h.add(hidx[h])
        rest_g = [i for i in range(len(gt)) if i not in used_g]
        rest_h = [j for j in range(len(hyp)) if j not in used_h]
        if rest_g and rest_h:
            sub = d[np.ix_(rest_g, rest_h)]
            ri, ci = linear_sum_assignment(np.where(sub <= r, sub, 1e6))
            for a, b in zip(ri, ci):
                if sub[a, b] <= r:
                    matches.append((rest_g[a], rest_h[b]))
        for i, j in matches:
            g, h = gid[i], hid[j]
            if g in last_match and last_match[g] != h:
                IDSW += 1
            last_match[g] = h
            dists.append(d[i, j])
            gt_hit[g] = gt_hit.get(g, 0) + 1
        FP += len(hyp) - len(matches)
        FN += len(gt) - len(matches)
        # --- IDF1 icin tum olasi (gt, hyp) cakismalarini say
        for i in range(len(gt)):
            for j in range(len(hyp)):
                if d[i, j] <= r:
                    key = (gid[i], hid[j])
                    pair_count[key] = pair_count.get(key, 0) + 1
    # --- IDF1: GT ve hipotez yorungeleri arasinda global iki parcali eslestirme
    g_list = sorted(gt_len)
    h_list = sorted(hyp_ids_all)
    if g_list and h_list:
        gi = {g: k for k, g in enumerate(g_list)}
        hi = {h: k for k, h in enumerate(h_list)}
        W = np.zeros((len(g_list), len(h_list)))
        for (g, h), c in pair_count.items():
            W[gi[g], hi[h]] = c
        ri, ci = linear_sum_assignment(-W)
        idtp = W[ri, ci].sum()
    else:
        idtp = 0.0
    mt = np.mean([gt_hit.get(g, 0) / gt_len[g] >= 0.8 for g in g_list]) if g_list else 0.0
    motp = 100 * (1 - np.mean(dists) / r) if dists else 0.0
    return {
        "MOTA": 100 * (1 - (FP + FN + IDSW) / max(1, n_gt)),
        "MOTP": motp,
        "IDF1": 100 * 2 * idtp / max(1, n_gt + n_hyp),
        "MT": 100 * mt,
        "IDSW": IDSW,
    }
