"""Adim 2: Tum deneyler (Bolum V'in karsiligi).

  E0  Kalibrasyon / kayit dogrulugu: BEV izdusum hatasi, guven skoru, PnP gurultu duyarliligi
  E1  Ana karsilastirma (basit + karmasik): Statik, PnP, Onerilen (PnP + kayit), Oracle
      Onerilen yontem icin 10 farkli RANSAC tohumuyla ortalama +- std
  E2  Transfer ogrenme (degistirilmis sahne): sifirdan vs. on-egitimli, veri orani egrisi
  E3  Kamera kaybi (dropout): 0, %25, %50, %75 drone devre disi
Kullanim:  py deneyler.py      (once veri_hazirla.py calistirilmalidir)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bev import assemble, build_inputs, gt_heatmap  # noqa: E402
from kalibrasyon import bev_projection_error, pnp_track, registration_homography  # noqa: E402
from metrikler import detection_metrics, tracking_metrics  # noqa: E402
from model import decode, predict, train_model  # noqa: E402
from render import make_texture  # noqa: E402
from sahne import scene_configs  # noqa: E402
from takip import run_tracker  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(ROOT, "veri")
SONUC = os.path.join(ROOT, "sonuclar")
HAM = os.path.join(SONUC, "ham")
os.makedirs(HAM, exist_ok=True)
os.makedirs(os.path.join(VERI, "modeller"), exist_ok=True)

N_FRAMES = 500
TRAIN = np.arange(0, 360)
VAL = np.arange(360, 400)
TEST = np.arange(400, 500)
EPOCHS = 15
# Takipci parametreleri: egitim kareleri (280-399) uzerinde Oracle tespitleriyle izgara aramasiyla secildi
TRK = {"basit": dict(gate=2.0, max_age=10, min_hits=2, q_vel=0.5),
       "karmasik": dict(gate=1.5, max_age=3, min_hits=2, q_vel=0.15),
       "degistirilmis": dict(gate=1.5, max_age=3, min_hits=2, q_vel=0.15)}
N_SEEDS = 10
CONF_MIN, INL_MIN = 0.5, 20          # kayit guveni bu esiklerin altindaysa PnP'ye geri donulur
METHODS = ["Statik", "PnP", "Onerilen", "Oracle"]

LOG = open(os.path.join(SONUC, "deney_gunlugu.txt"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ------------------------------------------------------------------ veri
def load(name):
    cfg = scene_configs(N_FRAMES)[name]
    sim = dict(np.load(os.path.join(VERI, f"{name}_sim.npz")))
    with open(os.path.join(VERI, f"{name}_on.pkl"), "rb") as fh:
        on = pickle.load(fh)
    with open(os.path.join(VERI, f"{name}_eslesmeler.pkl"), "rb") as fh:
        matches = pickle.load(fh)
    return cfg, sim, on, matches


def registration_H(H_pnp, matches, frames, seed, stats=None):
    """Onerilen yontem: referans (kare 0, PnP ile kalibre) + goruntu kaydi; dusuk guvende PnP."""
    S = H_pnp.shape[1]
    H = H_pnp.copy()
    for s in range(S):
        for f in frames:
            if f == 0:
                continue
            pc, pr = matches[s][f]
            t0 = time.perf_counter()
            Hr, ninl, c = registration_homography(H_pnp[0, s], pc, pr, seed=seed * 1000 + s * 7 + f)
            dt = time.perf_counter() - t0
            fallback = Hr is None or c < CONF_MIN or ninl < INL_MIN
            if not fallback:
                H[f, s] = Hr
            if stats is not None:
                stats.append((f, s, len(pc), ninl, c, int(fallback), dt))
    return H


def method_H(method, sim, on, matches, seed=0, stats=None):
    if method == "Oracle":
        return sim["H"]
    if method == "PnP":
        return on["H_pnp"]
    if method == "Statik":
        return np.repeat(on["H_pnp"][:1], len(sim["H"]), axis=0)
    return registration_H(on["H_pnp"], matches, range(len(sim["H"])), seed, stats)


def gt_lists(sim, frames):
    return [sim["peds"][f] for f in frames], [np.arange(sim["peds"].shape[1]) for _ in frames]


# ------------------------------------------------------------------ degerlendirme
def evaluate(heat, thr, sim, frames, trk_kw):
    dets = [decode(h, thr) for h in heat]
    gts, gids = gt_lists(sim, frames)
    dm = detection_metrics(gts, [d[:, :2] for d in dets])
    trk = run_tracker(dets, **trk_kw)
    tm = tracking_metrics(gts, gids, trk)
    return {**dm, **tm}, dets, trk


def choose_thr(model, Xv, sim):
    heat = predict(model, Xv)
    best = (-1e9, 0.5)
    for thr in np.arange(0.15, 0.86, 0.05):
        dets = [decode(h, thr)[:, :2] for h in heat]
        moda = detection_metrics([sim["peds"][f] for f in VAL], dets)["MODA"]
        best = max(best, (moda, float(thr)))
    return best[1]


def summarize(runs):
    keys = runs[0].keys()
    return {k: {"ort": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))} for k in keys}


def test_inputs(method, cfg, sim, on, matches, seed, view_mask=None):
    """Test kareleri (oncesindeki 1 kare zamansal kanal icin) icin ag girdisi."""
    fr = np.arange(TEST[0] - 1, TEST[-1] + 1)
    if method == "Onerilen":
        H = registration_H(on["H_pnp"], matches, fr, seed)
    else:
        H = method_H(method, sim, on, matches)
    views, covs = build_inputs(on["dets"], H, cfg.size, frames=fr)
    return assemble(views, covs, fr, view_mask)[1:]


_TRAIN_CACHE = {}


def train_data(method, cfg, sim, on, matches):
    """Egitim+dogrulama kareleri icin (X, Y); son kullanilan senaryo/yontem bellekte tutulur."""
    key = (cfg.name, method)
    if key not in _TRAIN_CACHE:
        _TRAIN_CACHE.clear()
        allf = np.arange(0, VAL[-1] + 1)
        H = method_H(method, sim, on, matches, seed=0) if method != "Onerilen" else             registration_H(on["H_pnp"], matches, allf, 0)
        views, covs = build_inputs(on["dets"], H, cfg.size, frames=allf)
        X = assemble(views, covs, allf)
        Y = np.stack([gt_heatmap(sim["peds"][f], cfg.size) for f in allf])
        _TRAIN_CACHE[key] = (X, Y)
    return _TRAIN_CACHE[key]


def train_for(method, cfg, sim, on, matches, tag, frames_train=TRAIN, init=None, view_dropout=False, epochs=EPOCHS):
    X, Y = train_data(method, cfg, sim, on, matches)
    t0 = time.time()
    model, hist = train_model(X[frames_train], Y[frames_train], epochs=epochs, init=init, view_dropout=view_dropout)
    thr = choose_thr(model, X[VAL], sim)
    torch.save(model.state_dict(), os.path.join(VERI, "modeller", f"{tag}.pt"))
    log(f"  egitim [{tag}] {time.time() - t0:.0f}s, son kayip {hist[-1]:.4f}, esik {thr:.2f}")
    return model, thr, hist


# ------------------------------------------------------------------ E0
def e0_calibration(results):
    out = {}
    for name in ["basit", "karmasik", "degistirilmis"]:
        cfg, sim, on, matches = load(name)
        F, S = sim["H"].shape[:2]
        stats = []
        Hs = {m: method_H(m, sim, on, matches, seed=0, stats=stats if m == "Onerilen" else None)
              for m in ["Statik", "PnP", "Onerilen"]}
        err = {m: np.array([[bev_projection_error(sim["H"][f, s], Hs[m][f, s], cfg.size) for s in range(S)]
                            for f in range(F)]) for m in Hs}
        st = np.array(stats)
        np.savez_compressed(os.path.join(HAM, f"e0_{name}.npz"), **{f"err_{m}": e for m, e in err.items()},
                            stats=st, nboards=on["nboards"])
        out[name] = {
            "izdusum_hatasi_m": {m: {"ort": float(np.nanmean(e)), "medyan": float(np.nanmedian(e)),
                                     "p95": float(np.nanpercentile(e, 95)), "maks": float(np.nanmax(e))}
                                 for m, e in err.items()},
            "eslesme_ort": float(st[:, 2].mean()), "inlier_ort": float(st[:, 3].mean()),
            "guven_ort": float(st[:, 4].mean()), "guven_min": float(st[:, 4].min()),
            "geri_donus_orani": float(st[:, 5].mean()), "ransac_ms": float(1000 * st[:, 6].mean()),
            "tahta_gorus_ort": float(on["nboards"].mean()), "tahtasiz_oran": float((on["nboards"] == 0).mean()),
        }
        log(f"E0 {name}: " + ", ".join(f"{m} {v['ort']:.3f} m" for m, v in out[name]["izdusum_hatasi_m"].items())
            + f" | c={out[name]['guven_ort']:.3f}, geri donus {100 * out[name]['geri_donus_orani']:.2f}%")
    # PnP kose gurultusu duyarliligi (karmasik sahne, kayit referansi ayni sigma ile)
    cfg, sim, on, matches = load("karmasik")
    corners = make_texture(cfg)["corners"]
    sens = {}
    frames = np.arange(0, N_FRAMES, 5)
    for sigma in [0.5, 1.0, 2.0, 4.0]:
        Hp, _ = pnp_track(cfg, sim, corners, sigma=sigma, seed=cfg.seed + 7)
        Hr = registration_H(Hp, matches, frames, seed=0)
        e_p = [bev_projection_error(sim["H"][f, s], Hp[f, s], cfg.size) for f in frames for s in range(8)]
        e_r = [bev_projection_error(sim["H"][f, s], Hr[f, s], cfg.size) for f in frames for s in range(8)]
        sens[str(sigma)] = {"PnP": float(np.mean(e_p)), "Onerilen": float(np.mean(e_r))}
        log(f"E0 duyarlilik sigma={sigma}px: PnP {sens[str(sigma)]['PnP']:.3f} m, Onerilen {sens[str(sigma)]['Onerilen']:.3f} m")
    out["duyarlilik_karmasik"] = sens
    results["E0"] = out


# ------------------------------------------------------------------ E1
def e1_main(results):
    out = {}
    for name in ["basit", "karmasik"]:
        cfg, sim, on, matches = load(name)
        out[name] = {}
        for method in METHODS:
            log(f"E1 {name} / {method}")
            model, thr, hist = train_for(method, cfg, sim, on, matches, f"{name}_{method}")
            seeds = range(N_SEEDS) if method == "Onerilen" else [0]
            runs = []
            for sd in seeds:
                X = test_inputs(method, cfg, sim, on, matches, sd)
                t0 = time.perf_counter()
                heat = predict(model, X)
                t_inf = (time.perf_counter() - t0) / len(X)
                res, dets, trk = evaluate(heat, thr, sim, TEST, TRK[cfg.name])
                runs.append(res)
                if sd == 0:
                    np.savez_compressed(os.path.join(HAM, f"e1_{name}_{method}.npz"), heat=heat[[0, 50]],
                                        X=X[[0, 50]], loss=np.array(hist))
                    with open(os.path.join(HAM, f"e1_{name}_{method}_iz.pkl"), "wb") as fh:
                        pickle.dump({"tracks": trk, "dets": dets}, fh)
            out[name][method] = {"metrikler": summarize(runs), "esik": thr, "cnn_ms_kare": 1000 * t_inf}
            m = out[name][method]["metrikler"]
            log(f"  -> MODA {m['MODA']['ort']:.1f}+-{m['MODA']['std']:.1f}, MOTA {m['MOTA']['ort']:.1f}"
                f"+-{m['MOTA']['std']:.1f}, IDF1 {m['IDF1']['ort']:.1f}, MT {m['MT']['ort']:.1f}")
    results["E1"] = out


# ------------------------------------------------------------------ E2
def e2_transfer(results):
    cfg, sim, on, matches = load("degistirilmis")
    pre = torch.load(os.path.join(VERI, "modeller", "karmasik_Onerilen.pt"))
    out = {}
    # dogrudan aktarim (ince ayarsiz)
    from model import BEVFusionNet
    m0 = BEVFusionNet(10)
    m0.load_state_dict(pre)
    thr0 = choose_thr(m0, test_inputs_val(cfg, sim, on, matches), sim)
    runs = [evaluate(predict(m0, test_inputs("Onerilen", cfg, sim, on, matches, sd)), thr0, sim, TEST, TRK[cfg.name])[0] for sd in range(5)]
    out["dogrudan_aktarim"] = summarize(runs)
    log(f"E2 dogrudan aktarim: MODA {out['dogrudan_aktarim']['MODA']['ort']:.1f}")
    for frac in [0.1, 0.25, 0.5, 1.0]:
        idx = TRAIN[np.linspace(0, len(TRAIN) - 1, int(round(frac * len(TRAIN)))).astype(int)]
        for mode, init in [("sifirdan", None), ("on_egitimli", pre)]:
            tag = f"degistirilmis_{mode}_{int(frac * 100)}"
            log(f"E2 {tag} ({len(idx)} kare)")
            model, thr, _ = train_for("Onerilen", cfg, sim, on, matches, tag, frames_train=idx, init=init)
            runs = [evaluate(predict(model, test_inputs("Onerilen", cfg, sim, on, matches, sd)), thr, sim, TEST, TRK[cfg.name])[0]
                    for sd in range(5)]
            out[f"{mode}_{int(frac * 100)}"] = summarize(runs)
            m = out[f"{mode}_{int(frac * 100)}"]
            log(f"  -> MODA {m['MODA']['ort']:.1f}, MODP {m['MODP']['ort']:.1f}, MOTA {m['MOTA']['ort']:.1f}, MOTP {m['MOTP']['ort']:.1f}")
    results["E2"] = out


def test_inputs_val(cfg, sim, on, matches):
    X, _ = train_data("Onerilen", cfg, sim, on, matches)
    return X[VAL]


# ------------------------------------------------------------------ E3
def e3_dropout(results):
    out = {}
    rng = np.random.default_rng(123)
    for name in ["basit", "karmasik"]:
        cfg, sim, on, matches = load(name)
        log(f"E3 {name}: gorus-dusurme artirmali egitim")
        model, thr, _ = train_for("Onerilen", cfg, sim, on, matches, f"{name}_dropout", view_dropout=True)
        out[name] = {}
        for k_off in [0, 2, 4, 6]:
            runs = []
            subsets = [np.ones(8, bool)] if k_off == 0 else []
            while len(subsets) < (1 if k_off == 0 else 5):
                mask = np.ones(8, bool)
                mask[rng.choice(8, k_off, replace=False)] = False
                subsets.append(mask)
            for i, mask in enumerate(subsets):
                X = test_inputs("Onerilen", cfg, sim, on, matches, seed=i, view_mask=mask)
                runs.append(evaluate(predict(model, X), thr, sim, TEST, TRK[cfg.name])[0])
            out[name][str(k_off / 8)] = summarize(runs)
            m = out[name][str(k_off / 8)]
            log(f"  dusurme {k_off / 8:.2f}: MODA {m['MODA']['ort']:.1f}+-{m['MODA']['std']:.1f}, MOTA {m['MOTA']['ort']:.1f}")
    results["E3"] = out


def main():
    path = os.path.join(SONUC, "sonuclar.json")
    results = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    steps = sys.argv[1:] or ["E0", "E1", "E2", "E3"]
    fns = {"E0": e0_calibration, "E1": e1_main, "E2": e2_transfer, "E3": e3_dropout}
    for st in steps:
        t0 = time.time()
        fns[st](results)
        json.dump(to_py(results), open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        log(f"{st} tamamlandi ({(time.time() - t0) / 60:.1f} dk)")


if __name__ == "__main__":
    main()
