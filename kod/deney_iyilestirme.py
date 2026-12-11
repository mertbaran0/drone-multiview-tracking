"""Adim 5: Iyilestirme deneyleri (E4 ablasyon, E5 drone kaybi).

Konfigurasyonlar (hepsi ayni kutu tespitleri ve ayni dinamik kalibrasyon = Onerilen
yontem, yani PnP + goruntu kaydi ile):
  A  Makale        : ayak-noktasi oznitelikleri, yalnizca zemin duzlemi (Z = 1)
  B  + govde       : kutu (govde) oznitelikleri, yalnizca zemin duzlemi
  C  + 3B hacim    : kutu oznitelikleri, 4 yukseklik duzlemi (Iyilestirme 1)
  D  + hafiza      : C + hareket telafili iz onseli (Iyilestirme 2)

Kullanim:
  py deney_iyilestirme.py hazirla     # kutu tespitlerini uretir (veri/*_kutu.pkl)
  py deney_iyilestirme.py calistir    # tum isleri paralel calistirir (sonuclar/e4/*.json)
  py deney_iyilestirme.py ozet        # sonuclar/iyilestirme.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(ROOT, "veri")
SONUC = os.path.join(ROOT, "sonuclar")
OUT = os.path.join(SONUC, "e4")
os.makedirs(OUT, exist_ok=True)

N_FRAMES = 500
TRAIN = np.arange(0, 360)
VAL = np.arange(360, 400)
TEST = np.arange(400, 500)
EPOCHS = 15
SCENES = ["karmasik", "degistirilmis"]
CONFIGS = {
    "A": dict(feature="foot", heights=(0.0,), prior=False),
    "B": dict(feature="box", heights=(0.0,), prior=False),
    "C": dict(feature="box", heights=(0.0, 0.6, 1.2, 1.7), prior=False),
    "D": dict(feature="box", heights=(0.0, 0.6, 1.2, 1.7), prior=True),
    "E": dict(feature="hybrid", heights=(0.0, 0.6, 1.2, 1.7), prior=False),
    "F": dict(feature="hybrid", heights=(0.0, 0.6, 1.2, 1.7), prior=True),
}
CONFIG_NAMES = {"A": "Makale (ayak noktasi, zemin)", "B": "Govde seridi, zemin", "C": "Govde seridi, 3B hacim",
                "D": "C + hafiza", "E": "Ayak + 3B govde hacmi (Iyilestirme 1)",
                "F": "E + hareket telafili hafiza (Iyilestirme 1+2)"}
# B, C, D ara ablasyon adimlaridir (tek tohum); A, E, F ana karsilastirmadir (3 tohum)
JOBS = ([("karmasik", c, sd, False) for sd in range(3) for c in "AEF"]
        + [("karmasik", c, 0, False) for c in "BCD"]
        + [("degistirilmis", c, 0, False) for c in "AEF"]
        + [("karmasik", c, 0, True) for c in "AEF"])
ALL_CFG = "ABCDEF"
DROP_LEVELS = [0, 2, 4, 6]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(SONUC, "iyilestirme_gunlugu.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ------------------------------------------------------------------ hazirlik
def _prep(name):
    from sahne import scene_configs
    from tespit_kutu import simulate_box_detections
    cfg = scene_configs(N_FRAMES)[name]
    sim = dict(np.load(os.path.join(VERI, f"{name}_sim.npz")))
    t0 = time.time()
    dets, footvis, bodyvis = simulate_box_detections(cfg, sim, seed=cfg.seed + 100)
    with open(os.path.join(VERI, f"{name}_kutu.pkl"), "wb") as fh:
        pickle.dump({"dets": dets, "footvis": footvis, "bodyvis": bodyvis}, fh)
    det_vis = bodyvis >= 0.3
    return (f"{name}: {time.time() - t0:.0f}s, kutu/gorus {np.mean([len(x) for r in dets for x in r]):.1f}, "
            f"ayagi kapali gorunur kisi-gorus orani {((~footvis) & det_vis).sum() / det_vis.sum():.3f}")


def hazirla():
    with Pool(len(SCENES)) as pool:
        for msg in pool.imap_unordered(_prep, SCENES):
            log("hazirla " + msg)


# ------------------------------------------------------------------ is
def _hard_recall(gt_frames, det_frames, nfoot):
    """Ayak noktasini goren drone sayisina gore recall (0-1 / 2-3 / 4+)."""
    from metrikler import _assign
    bins = {"0-1": [0, 0], "2-3": [0, 0], "4+": [0, 0]}
    for gt, det, nf in zip(gt_frames, det_frames, nfoot):
        m, _ = _assign(np.asarray(gt), np.asarray(det))
        hit = np.zeros(len(gt), bool)
        for i, _, _ in m:
            hit[i] = True
        for i in range(len(gt)):
            k = "0-1" if nf[i] <= 1 else ("2-3" if nf[i] <= 3 else "4+")
            bins[k][0] += int(hit[i])
            bins[k][1] += 1
    return {k: {"recall": 100 * a / max(1, n), "n": n} for k, (a, n) in bins.items()}


def run_job(job):
    name, cname, seed, dropout = job
    tag = f"{name}_{cname}_{seed}" + ("_dusurme" if dropout else "")
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        return f"{tag} zaten var"
    import torch
    torch.set_num_threads(2)
    from bev import gt_heatmap
    from deneyler import TRK, load, registration_H
    from hacim import assemble_volume, build_volume
    from hafiza import gt_priors, run_online
    from metrikler import detection_metrics, tracking_metrics
    from model import decode, predict, train_model
    from takip import run_tracker

    cc = CONFIGS[cname]
    cfg, sim, on, matches = load(name)
    with open(os.path.join(VERI, f"{name}_kutu.pkl"), "rb") as fh:
        kutu = pickle.load(fh)
    t0 = time.time()
    H = registration_H(on["H_pnp"], matches, range(N_FRAMES), seed=0)
    tb = time.perf_counter()
    views, covs = build_volume(kutu["dets"], H, cfg.size, range(N_FRAMES), cc["feature"], cc["heights"])
    t_feat = (time.perf_counter() - tb) / N_FRAMES
    Z = views[0].shape[1]
    allf = np.arange(0, VAL[-1] + 1)
    priors = gt_priors(sim["peds"], allf, cfg.size, seed=seed) if cc["prior"] else None
    X = assemble_volume(views, covs, allf, priors=priors)
    Y = np.stack([gt_heatmap(sim["peds"][f], cfg.size) for f in allf]).astype(np.float16)
    model, hist = train_model(X[TRAIN], Y[TRAIN], epochs=EPOCHS, seed=seed, view_dropout=dropout, Z=Z)
    os.makedirs(os.path.join(VERI, "modeller"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(VERI, "modeller", f"e4_{tag}.pt"))
    trk_kw = TRK[name]
    gts_val = [sim["peds"][f] for f in VAL]

    # esik secimi (dogrulama kareleri)
    best = (-1e9, 0.5)
    if cc["prior"]:
        Xv = assemble_volume(views, covs, np.arange(VAL[0] - 1, VAL[-1] + 1))[1:]
        for thr in np.arange(0.15, 0.86, 0.05):
            _, dets, _ = run_online(model, Xv, thr, cfg.size, trk_kw)
            best = max(best, (detection_metrics(gts_val, [d[:, :2] for d in dets])["MODA"], float(thr)))
    else:
        heat = predict(model, X[VAL])
        for thr in np.arange(0.15, 0.86, 0.05):
            dets = [decode(h, thr)[:, :2] for h in heat]
            best = max(best, (detection_metrics(gts_val, dets)["MODA"], float(thr)))
    thr, val_moda = best[1], best[0]

    def evaluate(view_mask):
        fr = np.arange(TEST[0] - 1, TEST[-1] + 1)
        Xt = assemble_volume(views, covs, fr, view_mask=view_mask)[1:]
        tc = time.perf_counter()
        if cc["prior"]:
            heat, dets, trk = run_online(model, Xt, thr, cfg.size, trk_kw)
        else:
            heat = predict(model, Xt)
            dets = [decode(h, thr) for h in heat]
            trk = run_tracker(dets, **trk_kw)
        t_cnn = (time.perf_counter() - tc) / len(Xt)
        gts = [sim["peds"][f] for f in TEST]
        gids = [np.arange(sim["peds"].shape[1]) for _ in TEST]
        res = {**detection_metrics(gts, [d[:, :2] for d in dets]), **tracking_metrics(gts, gids, trk)}
        vm = np.ones(8, bool) if view_mask is None else np.asarray(view_mask, bool)
        nfoot = [kutu["footvis"][f][vm].sum(0) for f in TEST]
        return res, _hard_recall(gts, [d[:, :2] for d in dets], nfoot), heat, t_cnn

    out = {"sahne": name, "konfig": cname, "tohum": seed, "dusurme_egitimi": dropout, "esik": thr,
           "dogrulama_MODA": val_moda,
           "kayip": [float(h) for h in hist], "oznitelik_ms_kare": 1000 * t_feat, "kanal": int(X.shape[1])}
    if not dropout:
        res, hard, heat, t_cnn = evaluate(None)
        out.update(metrikler=res, zor_recall=hard, cnn_ms_kare=1000 * t_cnn)
        if seed == 0:
            np.savez_compressed(os.path.join(OUT, tag + "_ornek.npz"), heat=heat[[0, 50]].astype(np.float16),
                                X=assemble_volume(views, covs, [TEST[50] - 1, TEST[50]])[1].astype(np.float16))
    else:
        rng = np.random.default_rng(123)
        out["dusurme"] = {}
        for k_off in DROP_LEVELS:
            masks = [np.ones(8, bool)] if k_off == 0 else []
            while len(masks) < (1 if k_off == 0 else 5):
                mk = np.ones(8, bool)
                mk[rng.choice(8, k_off, replace=False)] = False
                masks.append(mk)
            runs = [evaluate(mk) for mk in masks]
            out["dusurme"][str(k_off / 8)] = {
                "metrikler": {k: float(np.mean([r[0][k] for r in runs])) for k in runs[0][0]},
                "std": {k: float(np.std([r[0][k] for r in runs])) for k in runs[0][0]}}
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    m = out.get("metrikler") or out["dusurme"]["0.0"]["metrikler"]
    return (f"{tag}: {(time.time() - t0) / 60:.1f} dk, esik {thr:.2f}, MODA {m['MODA']:.1f}, MODP {m['MODP']:.1f}, "
            f"MOTA {m['MOTA']:.1f}, IDF1 {m['IDF1']:.1f}")


def calistir(n_proc=4):
    jobs = [j for j in JOBS if len(sys.argv) < 3 or j[0] == sys.argv[2]]
    log(f"calistir: {len(jobs)} is, {n_proc} paralel surec")
    with Pool(n_proc, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run_job, jobs):
            log(msg)


# ------------------------------------------------------------------ ozet
def ozet():
    res = {"konfig_adlari": CONFIG_NAMES, "E4": {}, "E5": {}}
    for name in SCENES:
        res["E4"][name] = {}
        for c in ALL_CFG:
            runs = [json.load(open(os.path.join(OUT, fn), encoding="utf-8"))
                    for fn in sorted(os.listdir(OUT)) if fn.startswith(f"{name}_{c}_") and fn.endswith(".json")
                    and "dusurme" not in fn]
            if not runs:
                continue
            keys = runs[0]["metrikler"].keys()
            res["E4"][name][c] = {
                "n_tohum": len(runs),
                "metrikler": {k: {"ort": float(np.mean([r["metrikler"][k] for r in runs])),
                                  "std": float(np.std([r["metrikler"][k] for r in runs]))} for k in keys},
                "zor_recall": {b: {"recall": float(np.mean([r["zor_recall"][b]["recall"] for r in runs])),
                                   "n": runs[0]["zor_recall"][b]["n"]} for b in runs[0]["zor_recall"]},
                "oznitelik_ms_kare": float(np.mean([r["oznitelik_ms_kare"] for r in runs])),
                "cnn_ms_kare": float(np.mean([r["cnn_ms_kare"] for r in runs])),
                "kanal": runs[0]["kanal"], "kayip": runs[0]["kayip"]}
    for c in ALL_CFG:
        fn = os.path.join(OUT, f"karmasik_{c}_0_dusurme.json")
        if os.path.exists(fn):
            res["E5"][c] = json.load(open(fn, encoding="utf-8"))["dusurme"]
    json.dump(res, open(os.path.join(SONUC, "iyilestirme.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for name, d in res["E4"].items():
        for c, v in d.items():
            m = v["metrikler"]
            log(f"ozet {name} {c}: MODA {m['MODA']['ort']:.1f}+-{m['MODA']['std']:.1f} MODP {m['MODP']['ort']:.1f} "
                f"MOTA {m['MOTA']['ort']:.1f} IDF1 {m['IDF1']['ort']:.1f} IDSW {m['IDSW']['ort']:.0f} | "
                + " ".join(f"{b}:{h['recall']:.1f}(n={h['n']})" for b, h in v["zor_recall"].items()))


if __name__ == "__main__":
    {"hazirla": hazirla, "calistir": calistir, "ozet": ozet}[sys.argv[1]]()
