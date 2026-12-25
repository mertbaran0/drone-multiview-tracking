"""Adim 6: Iki asamali takip deneyleri (kod/iki_asamali.py).

Ayarlar yalnizca dogrulama karelerinde (360-399) secilir, sonuclar test karelerinde (400-499) olculur.
"eski" = kod/takip.py (Kalman + Macar), "yeni" = iki asamali takip.
Ag konfigurasyonlari deney_iyilestirme.py ile aynidir: A = makale (ayak noktasi), E = ayak + 3B govde.

Kullanim (sirayla):
  py kod/deney_takip.py isi       # isi haritalari -> veri/isi/ (~280 MB, depoda tutulmaz)
  py kod/deney_takip.py ayar      # ayar aramasi  -> sonuclar/takip/ayar.json, ayar_drone_sayisi.json, ayar_eski.json
  py kod/deney_takip.py test      # sekiz_drone.json, kapanma.json, drone_kaybi.json, ikinci_sahne.json
"isi" ve ikinci sahne icin once: py kod/veri_hazirla.py 500 ve py kod/deney_iyilestirme.py hazirla
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iki_asamali  # noqa: E402
from deney_iyilestirme import CONFIGS, DROP_LEVELS, SONUC, TEST, VAL, VERI, _hard_recall  # noqa: E402
from deneyler import TRK  # noqa: E402
from metrikler import detection_metrics, tracking_metrics  # noqa: E402
from model import decode  # noqa: E402
from takip import run_tracker  # noqa: E402

ISI = os.path.join(VERI, "isi")
OUT = os.path.join(SONUC, "takip")
ESKI = TRK["karmasik"]
# eski takibin tespit esikleri: deney_iyilestirme.py'nin dogrulamada sectigi degerler (sonuclar/e4/*.json, "esik")
ESIK = {"A_0": .2, "A_1": .2, "A_2": .25, "E_0": .25, "E_1": .2, "E_2": .2, "A_0_dusurme": .2, "E_0_dusurme": .2}
KEY = ("MODA", "MODP", "Precision", "Recall", "MOTA", "IDF1", "IDSW", "MT")


def oku(ad):
    with open(os.path.join(OUT, ad), encoding="utf-8") as fh:
        return json.load(fh)


def yaz(ad, veri):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, ad), "w", encoding="utf-8") as fh:
        json.dump(veri, fh, indent=1)


def kisiler(sahne="karmasik"):
    with np.load(os.path.join(VERI, f"{sahne}_sim.npz")) as z:
        return z["peds"]


def isi_oku(ad, anahtar, esik):
    with np.load(os.path.join(ISI, ad + ".npz")) as z:
        return [decode(h, esik) for h in z[anahtar]]


def kes(D, esik):
    return [d[d[:, 2] > esik] for d in D]


def olc(iz, peds, kareler):
    """Tespit olcutleri de takip ciktisindan hesaplanir: son karari takip verir."""
    G = [peds[f] for f in kareler]
    kimlik = [np.arange(peds.shape[1])] * len(G)
    konum = [np.array([[x, y] for _, x, y in t]).reshape(-1, 2) for t in iz]
    m = {**detection_metrics(G, konum), **tracking_metrics(G, kimlik, iz)}
    return np.array([m[k] for k in KEY])


def puan(iz, peds):
    """Ayar secim olcutu: dogrulama karelerinde MOTA + IDF1."""
    m = tracking_metrics([peds[f] for f in VAL], [np.arange(peds.shape[1])] * len(VAL), iz)
    return m["MOTA"] + m["IDF1"]


def ozetle(r):
    r = np.asarray(r)
    return dict(zip(KEY, zip(r.mean(0).tolist(), r.std(0).tolist())))


def bas(ad, o):
    print(f"{ad:24s}", *(f"{k} {o[k][0]:.1f}+-{o[k][1]:.1f}" for k in ("MODA", "MODP", "MOTA", "IDF1", "IDSW")), flush=True)


# ------------------------------------------------------------------ isi haritalari
def maskeler(tohum):
    """Calisan drone maskeleri. Tohum 123 deney_iyilestirme.py'deki test secimlerinin aynisidir."""
    rng = np.random.default_rng(tohum)
    out = {}
    for k in DROP_LEVELS:
        ms = [np.ones(8, bool)] if k == 0 else []
        while len(ms) < (1 if k == 0 else 5):
            m = np.ones(8, bool)
            m[rng.choice(8, k, replace=False)] = False
            ms.append(m)
        out[k] = ms
    return out


def isi():
    import torch
    from deneyler import load, registration_H
    from hacim import assemble_volume, build_volume
    from model import BEVFusionNet, predict
    os.makedirs(ISI, exist_ok=True)

    def ag(c, etiket, kanal):
        m = BEVFusionNet(kanal)
        m.load_state_dict(torch.load(os.path.join(VERI, "modeller", f"e4_karmasik_{c}_{etiket}.pt")))
        return m

    for sahne, bas_kare in (("karmasik", VAL[0] - 1), ("degistirilmis", TEST[0] - 1)):
        if not os.path.exists(os.path.join(VERI, f"{sahne}_kutu.pkl")):
            print(sahne, "verisi yok, atlandi")
            continue
        cfg, _, on, matches = load(sahne)
        with open(os.path.join(VERI, f"{sahne}_kutu.pkl"), "rb") as fh:
            kutu = pickle.load(fh)
        fr = list(range(bas_kare, TEST[-1] + 1))      # ilk kare yalnizca "onceki kare" kanali icin
        H = registration_H(on["H_pnp"], matches, fr, seed=0)
        for c in "AE":
            views, covs = build_volume(kutu["dets"], H, cfg.size, fr, CONFIGS[c]["feature"], CONFIGS[c]["heights"])
            if sahne == "degistirilmis":
                X = assemble_volume(views, covs, fr)[1:]
                for i in range(3):
                    np.savez_compressed(os.path.join(ISI, f"s2_{c}_{i}.npz"), test=predict(ag(c, i, X.shape[1]), X))
                    print("ikinci sahne", c, i, flush=True)
                continue
            for e in ("0", "1", "2", "0_dusurme"):
                out = {}
                for ad, tohum, sec in (("val", 777, slice(1, 41)), ("test", 123, slice(41, 141))):
                    ms = maskeler(tohum) if "dusurme" in e else {0: [np.ones(8, bool)]}
                    for k, i, mk in ((k, i, mk) for k in ms for i, mk in enumerate(ms[k])):
                        X = assemble_volume(views, covs, fr, view_mask=mk)[sec]
                        out[f"{ad}_{k}_{i}"] = predict(ag(c, e, X.shape[1]), X).astype(np.float32)
                np.savez_compressed(os.path.join(ISI, f"{c}_{e}.npz"), **out)
                print(c, e, flush=True)


# ------------------------------------------------------------------ ayar (yalnizca dogrulama kareleri)
UZAY = dict(yuksek=[.25, .3, .4, .5], dusuk=[.05, .1, .15], q=[.02, .05, .1, .2, .4], r=[.003, .006, .01],
            donus=[.03, .1, .2], hiz=[1.4, 1.6, 2.0], yas=[2, 3, 4, 6], kacirma=[4., 5., 6., 7., 8.], skor_w=[0., .5, 1.])


def ayar(deneme=115):
    peds = kisiler()
    D = {e: isi_oku(e, "val_0_0", .05) for e in ("E_0", "E_1", "E_2")}
    # 1) takip parametreleri: rastgele arama, en iyi %5'in ortancasi (tek en iyiye guvenmemek icin)
    rng = np.random.default_rng(1)
    S = []
    for _ in range(deneme):
        p = {k: rng.choice(v).item() for k, v in UZAY.items()}
        S.append((np.mean([puan(iki_asamali.calistir(v, **p), peds) for v in D.values()]), p))
    S.sort(key=lambda s: -s[0])
    ust = [p for _, p in S[:max(5, deneme // 20)]]
    P = {k: float(np.median([p[k] for p in ust])) for k in UZAY}
    P["yas"] = int(P["yas"])
    yaz("ayar.json", P)
    print("ayar:", P, flush=True)
    # 2) calisan drone sayisina gore esikler
    esikler = {}
    for c, k in itertools.product("AE", (2, 4, 6)):
        V = [isi_oku(f"{c}_0_dusurme", f"val_{k}_{i}", .03) for i in range(5)]
        en = max(((np.mean([puan(iki_asamali.calistir(d, **{**P, "yuksek": y, "dusuk": z}), peds) for d in V]), y, z)
                  for y in (.15, .2, .25, .3, .35, .4) for z in (.05, .08, .1, .15) if z < y), key=lambda s: s[0])
        esikler[f"{c}|{8 - k}"] = dict(yuksek=en[1], dusuk=en[2])
        print(c, 8 - k, "drone:", esikler[f"{c}|{8 - k}"], flush=True)
    yaz("ayar_drone_sayisi.json", esikler)
    # 3) adil karsilastirma icin eski takip de ayni karelerde ayarlanir
    kw = [dict(gate=g, max_age=a, min_hits=2, q_vel=q)
          for g, a, q in itertools.product((1., 1.25, 1.5, 2.), (2, 3, 5, 8), (.05, .15, .5, 1.))]
    en = max(kw, key=lambda w: np.mean([puan(run_tracker(kes(v, ESIK[e]), **w), peds) for e, v in D.items()]))
    yaz("ayar_eski.json", en)
    print("eski takip:", en, flush=True)


# ------------------------------------------------------------------ test
def test():
    P, PD, PE = oku("ayar.json"), oku("ayar_drone_sayisi.json"), oku("ayar_eski.json")
    peds = kisiler()
    yontem = {"eski": lambda D, e: run_tracker(kes(D, ESIK[e]), **ESKI),
              "eski, ayarli": lambda D, e: run_tracker(kes(D, ESIK[e]), **PE),
              "yeni": lambda D, e: iki_asamali.calistir(D, **P),
              "yeni, zayif tespitsiz": lambda D, e: iki_asamali.calistir(D, **{**P, "ikinci": False}),
              "yeni, donus modelsiz": lambda D, e: iki_asamali.calistir(D, **{**P, "donus_modeli": False})}

    # sekiz drone, uc egitim tohumu
    out = {}
    D = {f"{c}_{i}": isi_oku(f"{c}_{i}", "test_0_0", .05) for c in "AE" for i in range(3)}
    for c, (ad, f) in itertools.product("AE", yontem.items()):
        out[f"{c}|{ad}"] = ozetle([olc(f(D[f"{c}_{i}"], f"{c}_{i}"), peds, TEST) for i in range(3)])
        bas(f"{c} {ad}", out[f"{c}|{ad}"])
    yaz("sekiz_drone.json", out)

    # ayagini az drone'un gordugu kisilerin bulunma orani
    with open(os.path.join(VERI, "karmasik_kutu.pkl"), "rb") as fh:
        fv = pickle.load(fh)["footvis"]
    nf, G, zor = [fv[f].sum(0) for f in TEST], [peds[f] for f in TEST], {}
    for c, ad in (("A", "eski"), ("E", "eski"), ("E", "yeni")):
        R = [_hard_recall(G, [np.array([[x, y] for _, x, y in t]) for t in yontem[ad](D[f"{c}_{i}"], f"{c}_{i}")], nf)
             for i in range(3)]
        zor[f"{c}|{ad}"] = {k: float(np.mean([r[k]["recall"] for r in R])) for k in R[0]}
    yaz("kapanma.json", zor)

    # drone kaybi: her sayida bes farkli drone secimi
    out = {}
    for c, k in itertools.product("AE", DROP_LEVELS):
        e, n = f"{c}_0_dusurme", 1 if k == 0 else 5
        V, T = ([isi_oku(e, f"{ad}_{k}_{i}", .03) for i in range(n)] for ad in ("val", "test"))
        thr = max((.05, .1, .15, .2, .25, .3), key=lambda t: np.mean([puan(run_tracker(kes(d, t), **ESKI), peds) for d in V]))
        for ad, f in (("eski", lambda d: run_tracker(kes(d, ESIK[e]), **ESKI)),
                      ("eski, secilmis esik", lambda d: run_tracker(kes(d, thr), **ESKI)),
                      ("yeni", lambda d: iki_asamali.calistir(d, **{**P, **PD.get(f"{c}|{8 - k}", {})}))):
            out[f"{c}|{ad}|{8 - k}"] = ozetle([olc(f(d), peds, TEST) for d in T])
            bas(f"{c} {8 - k} drone {ad}", out[f"{c}|{ad}|{8 - k}"])
    yaz("drone_kaybi.json", out)

    # egitimde gorulmemis ikinci sahne: ne ag ne de ayar degisir
    if not os.path.exists(os.path.join(ISI, "s2_A_0.npz")):
        print("ikinci sahne isi haritalari yok, atlandi")
        return
    peds2, out = kisiler("degistirilmis"), {}
    for c, ad in itertools.product("AE", ("eski", "yeni")):
        out[f"{c}|{ad}"] = ozetle([olc(yontem[ad](isi_oku(f"s2_{c}_{i}", "test", .05), f"{c}_{i}"), peds2, TEST) for i in range(3)])
        bas(f"ikinci sahne {c} {ad}", out[f"{c}|{ad}"])
    yaz("ikinci_sahne.json", out)


if __name__ == "__main__":
    {"isi": isi, "ayar": ayar, "test": test}[sys.argv[1]]()
