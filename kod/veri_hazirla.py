"""Adim 1: MATRIX benzeri veri setinin uretimi ve on isleme.

Her senaryo (basit, karmasik, degistirilmis) icin:
  1. Drone/yaya simulasyonu (gercek pozlar, homografiler, yaya konumlari)
  2. PnP ile her karede dinamik kalibrasyon
  3. 8 drone x N kare goruntu sentezi + SIFT + referans kareyle simetrik esleme
  4. Gorus basina 2B tespit simulasyonu
Sonuclar ../veri/ altina kaydedilir. Kullanim:  py -I veri_hazirla.py [kare_sayisi]
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kalibrasyon import pnp_track, sift_features, symmetric_ratio_match  # noqa: E402
from render import make_texture, render_view  # noqa: E402
from sahne import scene_configs, simulate  # noqa: E402
from tespit import simulate_detections  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(ROOT, "veri")
N_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SAMPLE_FRAME = 300


def _worker(args):
    name, s, n_frames = args
    cfg = scene_configs(n_frames)[name]
    sim = dict(np.load(os.path.join(VERI, f"{name}_sim.npz")))
    tex = make_texture(cfg)
    rng = np.random.default_rng(1000 * cfg.seed + s)
    t0 = time.time()
    ref = render_view(tex, cfg, sim["R"][0, s], sim["C"][0, s], sim["H"][0, s], sim["peds"][0], rng)
    pr, dr = sift_features(ref)
    matches = []
    os.makedirs(os.path.join(VERI, "ornek"), exist_ok=True)
    cv2.imwrite(os.path.join(VERI, "ornek", f"{name}_d{s}_f0.png"), ref)
    for f in range(n_frames):
        img = ref if f == 0 else render_view(tex, cfg, sim["R"][f, s], sim["C"][f, s], sim["H"][f, s], sim["peds"][f], rng)
        if f == SAMPLE_FRAME:
            cv2.imwrite(os.path.join(VERI, "ornek", f"{name}_d{s}_f{f}.png"), img)
        pc, dc = (pr, dr) if f == 0 else sift_features(img)
        m = symmetric_ratio_match(dc, dr)
        matches.append((pc[m[:, 0]].astype(np.float32), pr[m[:, 1]].astype(np.float32)))
    return name, s, matches, time.time() - t0


def main():
    os.makedirs(VERI, exist_ok=True)
    cfgs = scene_configs(N_FRAMES)
    for name, cfg in cfgs.items():
        t = time.time()
        sim = simulate(cfg)
        np.savez_compressed(os.path.join(VERI, f"{name}_sim.npz"), **sim)
        tex = make_texture(cfg)
        H_pnp, nboards = pnp_track(cfg, sim, tex["corners"], sigma=0.8, seed=cfg.seed)
        dets, vis = simulate_detections(cfg, sim, seed=cfg.seed)
        with open(os.path.join(VERI, f"{name}_on.pkl"), "wb") as fh:
            pickle.dump({"H_pnp": H_pnp, "nboards": nboards, "dets": dets, "vis": vis}, fh)
        print(f"[{name}] simulasyon+PnP+tespit {time.time() - t:.1f}s, gorus basina tahta {nboards.mean():.2f}", flush=True)

    tasks = [(name, s, N_FRAMES) for name in cfgs for s in range(8)]
    results = {name: [None] * 8 for name in cfgs}
    with Pool(4) as pool:
        for name, s, matches, dt in pool.imap_unordered(_worker, tasks):
            results[name][s] = matches
            print(f"[{name}] drone {s + 1}: {N_FRAMES} kare render+SIFT+esleme {dt:.0f}s", flush=True)
    for name in cfgs:
        with open(os.path.join(VERI, f"{name}_eslesmeler.pkl"), "wb") as fh:
            pickle.dump(results[name], fh)
    print("tamam")


if __name__ == "__main__":
    main()
