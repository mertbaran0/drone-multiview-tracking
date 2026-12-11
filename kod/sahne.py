"""MATRIX benzeri cok-dronlu sahne simulasyonu.

Makalenin III-A bolumundeki veri uretim hattinin (Unreal Engine 5 + AirSim)
olceklendirilmis bir Python karsiligidir:
  * 8 drone, 1920x1080 cozunurluk, 70 derece yatay gorus acisi
  * Drone konumu: hiz tabanli konum kontrolu, Denklem (2), v_max = 1.5 m/s
  * Kamera yonelimi: sahne merkezine odaklanan PID kontrolu, Denklem (1)
  * Yayalar: hedef noktali yuruyus, kolondan ve birbirinden kacinma
  * Kareler 0.5 s aralikla kaydedilir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- kamera sabitleri
IMG_W, IMG_H = 1920, 1080
HFOV = np.deg2rad(70.0)
FX = (IMG_W / 2) / np.tan(HFOV / 2)
K = np.array([[FX, 0.0, IMG_W / 2], [0.0, FX, IMG_H / 2], [0.0, 0.0, 1.0]])

DT = 0.5          # kayit araligi (s)
N_SUB = 10        # her kayit araliginda alt adim sayisi
DT_SUB = DT / N_SUB
V_MAX = 1.5       # drone azami hizi (m/s), Denklem (2)
KP, KI, KD = 2e-4, 2e-5, 1e-4   # PID kazanclari, Denklem (1)

PED_H = 1.75      # yaya boyu (m)
PED_R = 0.25      # yaya yaricapi (m)
N_DRONES = 8


@dataclass
class SceneConfig:
    name: str
    size: float                       # alan kenar uzunlugu (m)
    n_peds: int
    column: tuple | None              # (xmin, ymin, xmax, ymax, yukseklik)
    boards: list                      # [(cx, cy, dondurulmus_mu)]
    texture: str                      # 'cement' veya 'cobble'
    column_shade: int
    n_frames: int
    seed: int
    drone_offset: float = 3.0         # drone bolgesinin alan kenarina uzakligi
    zone_half: float = 1.5            # drone bolgesi: 3 m x 3 m
    z_range: tuple = (7.0, 8.0)       # drone yuksekligi (m)
    extra: dict = field(default_factory=dict)


def scene_configs(n_frames: int = 500) -> dict[str, SceneConfig]:
    """Makaledeki uc senaryo: basit, karmasik ve transfer icin degistirilmis."""
    col = (12.5, 12.5, 17.5, 17.5, 12.0)
    return {
        "basit": SceneConfig(
            "basit", 15.0, 10, None,
            boards=[(3.5, 3.5, False), (11.5, 3.5, True), (11.5, 11.5, False), (3.5, 11.5, True)],
            texture="cement", column_shade=40, n_frames=n_frames, seed=11),
        "karmasik": SceneConfig(
            "karmasik", 30.0, 40, col,
            boards=[(5, 5, False), (25, 5, True), (25, 25, False), (5, 25, True),
                    (15, 5, False), (15, 25, False)],
            texture="cement", column_shade=40, n_frames=n_frames, seed=22),
        # Transfer ogrenme senaryosu: parke tasi zemin, farkli kolon rengi,
        # yer degistirilmis kalibrasyon tahtalari, 50 yaya.
        "degistirilmis": SceneConfig(
            "degistirilmis", 30.0, 50, col,
            boards=[(7, 6.5, True), (23.5, 5, False), (24, 23.5, True), (6.5, 24, False),
                    (16.5, 6, True), (13.5, 24.5, True)],
            texture="cobble", column_shade=95, n_frames=n_frames, seed=33),
    }


# ---------------------------------------------------------------- geometri
def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Dunya -> kamera donusu (OpenCV: x sag, y asagi, z ileri). Dunya z yukari."""
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    d = np.cross(f, r)
    R0 = np.stack([r, d, f])
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ R0


def projection(R: np.ndarray, C: np.ndarray) -> np.ndarray:
    """P = K [R | t], t = -R C  (Denklem 7-8)."""
    t = -R @ C
    return K @ np.hstack([R, t[:, None]])


def ground_homography(P: np.ndarray) -> np.ndarray:
    """z = 0 duzlemi icin P'nin 3. sutunu atilarak elde edilen homografi (Denklem 9)."""
    H = P[:, [0, 1, 3]]
    return H / H[2, 2]


def project(P: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3B noktalari (N,3) piksele izdusurur; (uv, derinlik) dondurur."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    x = Xh @ P.T
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = x[:, :2] / z[:, None]
    return uv, z


def seg_hits_aabb(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    """a-b dogru parcasi eksene hizali kutuyu kesiyor mu (slab yontemi, Denklem 5-6)."""
    d = b - a
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if a[i] < lo[i] or a[i] > hi[i]:
                return False
        else:
            t1 = (lo[i] - a[i]) / d[i]
            t2 = (hi[i] - a[i]) / d[i]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def column_aabb(cfg: SceneConfig):
    if cfg.column is None:
        return None
    x0, y0, x1, y1, h = cfg.column
    return np.array([x0, y0, 0.0]), np.array([x1, y1, h])


def ray_blocked_by_peds(C: np.ndarray, T: np.ndarray, peds_xy: np.ndarray, skip: int | None) -> bool:
    """Kameradan T noktasina giden isini baska bir yaya silindiri kesiyor mu."""
    cxy, txy = C[:2], T[:2]
    v = txy - cxy
    vv = float(v @ v)
    if vv < 1e-9:
        return False
    w = peds_xy - cxy
    t = np.clip((w @ v) / vv, 0.0, 1.0)
    closest = cxy + t[:, None] * v
    dist = np.linalg.norm(peds_xy - closest, axis=1)
    z_at = C[2] + t * (T[2] - C[2])
    mask = (dist < PED_R) & (t < 0.97) & (z_at < PED_H)
    if skip is not None:
        mask[skip] = False
    return bool(mask.any())


# ---------------------------------------------------------------- dronelar
def drone_zone_centers(cfg: SceneConfig) -> np.ndarray:
    L, d = cfg.size, cfg.drone_offset
    return np.array([
        [L / 3, L + d], [2 * L / 3, L + d],        # Drone 1-2 (ust)
        [L + d, 2 * L / 3], [L + d, L / 3],        # Drone 3-4 (sag)
        [2 * L / 3, -d], [L / 3, -d],              # Drone 5-6 (alt)
        [-d, L / 3], [-d, 2 * L / 3],              # Drone 7-8 (sol)
    ])


class Drone:
    def __init__(self, zone_c: np.ndarray, cfg: SceneConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.zone_c = zone_c
        z = rng.uniform(*cfg.z_range)
        self.pos = np.array([zone_c[0], zone_c[1], z])
        self.target = self._new_target()
        c = self._center()
        delta = c - self.pos
        self.yaw = np.arctan2(delta[1], delta[0])
        self.pitch = np.arctan2(-delta[2], np.linalg.norm(delta[:2]))
        self.roll = 0.0
        self.ix = self.iy = 0.0
        self.ex_prev = self.ey_prev = 0.0

    def _center(self) -> np.ndarray:
        L = self.cfg.size
        return np.array([L / 2, L / 2, 0.0])

    def _new_target(self) -> np.ndarray:
        h = self.cfg.zone_half
        return np.array([self.zone_c[0] + self.rng.uniform(-h, h),
                         self.zone_c[1] + self.rng.uniform(-h, h),
                         self.rng.uniform(*self.cfg.z_range)])

    def R(self) -> np.ndarray:
        return rotation(self.yaw, self.pitch, self.roll)

    def step(self):
        # --- hiz tabanli konum kontrolu (Denklem 2)
        diff = self.target - self.pos
        dist = np.linalg.norm(diff)
        if dist < 0.1:
            self.target = self._new_target()
            diff = self.target - self.pos
            dist = np.linalg.norm(diff)
        v = diff / max(dist, 1e-9) * V_MAX
        if dist <= V_MAX * DT_SUB:
            self.pos = self.target.copy()
        else:
            self.pos = self.pos + v * DT_SUB
        # --- ruzgar benzeri yonelim bozuculari
        self.yaw += self.rng.normal(0, 0.0015)
        self.pitch += self.rng.normal(0, 0.0015)
        self.roll = 0.9 * self.roll + self.rng.normal(0, 0.003)
        # --- sahne merkezine odaklanan PID (Denklem 1), hata piksel cinsinden
        P = projection(self.R(), self.pos)
        uv, _ = project(P, self._center()[None])
        ex, ey = uv[0, 0] - IMG_W / 2, uv[0, 1] - IMG_H / 2
        self.ix = float(np.clip(self.ix + ex, -3000, 3000))
        self.iy = float(np.clip(self.iy + ey, -3000, 3000))
        self.yaw -= KP * ex + KI * self.ix + KD * (ex - self.ex_prev)
        self.pitch += KP * ey + KI * self.iy + KD * (ey - self.ey_prev)
        self.ex_prev, self.ey_prev = ex, ey


# ---------------------------------------------------------------- yayalar
def _inside_col(p, cfg, margin):
    if cfg.column is None:
        return False
    x0, y0, x1, y1, _ = cfg.column
    return (x0 - margin <= p[0] <= x1 + margin) and (y0 - margin <= p[1] <= y1 + margin)


def _path_hits_col(a, b, cfg, margin):
    if cfg.column is None:
        return False
    for s in np.linspace(0, 1, 25):
        if _inside_col(a + s * (b - a), cfg, margin):
            return True
    return False


class Pedestrians:
    def __init__(self, cfg: SceneConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        n = cfg.n_peds
        self.pos = np.zeros((n, 2))
        for i in range(n):
            while True:
                p = rng.uniform(0.7, cfg.size - 0.7, 2)
                if not _inside_col(p, cfg, 0.8) and (i == 0 or np.min(np.linalg.norm(self.pos[:i] - p, axis=1)) > 0.8):
                    break
            self.pos[i] = p
        self.speed = rng.uniform(0.9, 1.4, n)
        self.wp = np.array([self._waypoint(p) for p in self.pos])

    def _waypoint(self, p):
        for _ in range(200):
            w = self.rng.uniform(0.7, self.cfg.size - 0.7, 2)
            if not _inside_col(w, self.cfg, 0.8) and not _path_hits_col(p, w, self.cfg, 0.6):
                return w
        return p.copy()

    def step(self):
        L = self.cfg.size
        for i in range(len(self.pos)):
            d = self.wp[i] - self.pos[i]
            dist = np.linalg.norm(d)
            if dist < 0.3:
                self.wp[i] = self._waypoint(self.pos[i])
                continue
            self.pos[i] = self.pos[i] + d / dist * self.speed[i] * DT_SUB
        # birbirinden kacinma (basit itme)
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2) + np.eye(len(self.pos)) * 1e3
        close = dist < 0.7
        if close.any():
            push = np.where(close[..., None], diff / dist[..., None] * (0.7 - dist[..., None]) / 2, 0.0)
            self.pos += push.sum(axis=1)
        self.pos = np.clip(self.pos, 0.5, L - 0.5)
        # kolon icine itilen yayayi disari al
        if self.cfg.column is not None:
            x0, y0, x1, y1, _ = self.cfg.column
            for i, p in enumerate(self.pos):
                if _inside_col(p, self.cfg, 0.3):
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    v = p - np.array([cx, cy])
                    if abs(v[0]) > abs(v[1]):
                        p[0] = (x1 + 0.31) if v[0] > 0 else (x0 - 0.31)
                    else:
                        p[1] = (y1 + 0.31) if v[1] > 0 else (y0 - 0.31)
                    self.wp[i] = self._waypoint(p)


# ---------------------------------------------------------------- simulasyon
def simulate(cfg: SceneConfig) -> dict:
    """Tum kareler icin gercek drone pozlari, homografiler ve yaya konumlari."""
    rng = np.random.default_rng(cfg.seed)
    drones = [Drone(c, cfg, rng) for c in drone_zone_centers(cfg)]
    peds = Pedestrians(cfg, rng)
    # Kontrolculerin oturmasi icin isinma
    for _ in range(40):
        for d in drones:
            d.step()
    F = cfg.n_frames
    C = np.zeros((F, N_DRONES, 3))
    R = np.zeros((F, N_DRONES, 3, 3))
    H = np.zeros((F, N_DRONES, 3, 3))
    ped_xy = np.zeros((F, cfg.n_peds, 2))
    for f in range(F):
        for s, d in enumerate(drones):
            C[f, s], R[f, s] = d.pos, d.R()
            H[f, s] = ground_homography(projection(R[f, s], C[f, s]))
        ped_xy[f] = peds.pos
        for _ in range(N_SUB):
            for d in drones:
                d.step()
            peds.step()
    return {"C": C, "R": R, "H": H, "peds": ped_xy}
