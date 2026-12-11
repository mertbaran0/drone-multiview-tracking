"""Kare basina hesaplama suresi olcumu (tek cekirdek-is parcacigi, Intel i7-1185G7)."""
import json, os, sys, time
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deneyler as D
from bev import assemble, build_inputs
from kalibrasyon import ransac_homography, sift_features, symmetric_ratio_match
from model import BEVFusionNet, decode, predict
from takip import run_tracker
cfg, sim, on, m = D.load("karmasik")
ref = cv2.imread(os.path.join(D.VERI, "ornek", "karmasik_d0_f0.png"), 0)
cur = cv2.imread(os.path.join(D.VERI, "ornek", "karmasik_d0_f300.png"), 0)
T = {}
def tm(key, fn, n=20):
    fn(); t = time.perf_counter()
    for _ in range(n): r = fn()
    T[key] = 1000 * (time.perf_counter() - t) / n; return r
pr, dr = sift_features(ref)
pc, dc = tm("SIFT (görüş başına)", lambda: sift_features(cur))
mm = tm("Simetrik oran eşleme (görüş başına)", lambda: symmetric_ratio_match(dc, dr))
tm("RANSAC homografi (görüş başına)", lambda: ransac_homography(pc[mm[:, 0]], pr[mm[:, 1]], 0))
fr = np.arange(399, 402)
views, covs = tm("BEV bükme, 8 görüş (kare başına)", lambda: build_inputs(on["dets"], sim["H"], cfg.size, frames=fr), 5)
X = assemble(views, covs, fr)
model = BEVFusionNet(10); model.load_state_dict(torch.load(os.path.join(D.VERI, "modeller", "karmasik_Onerilen.pt")))
T["BEV bükme, 8 görüş (kare başına)"] /= 3
tm("CNN çıkarımı (kare başına)", lambda: predict(model, X[:1]))
heat = predict(model, X)
tm("Kod çözme + takip (kare başına)", lambda: run_tracker([decode(h, 0.25) for h in heat[:1]], **D.TRK["karmasik"]))
for k, v in T.items(): print(f"{k}: {v:.1f} ms")
json.dump(T, open(os.path.join(D.SONUC, "zamanlama.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
