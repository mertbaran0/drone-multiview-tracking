"""BEV uzayinda cok-nesne takibi (tespit ile takip, SORT benzeri).

Her iz sabit hizli bir Kalman filtresiyle (konum + hiz) modellenir. Her karede
izler ongorulur, tespitlerle Macar algoritmasi (Hungarian) ile Oklid mesafesine
gore eslestirilir (esik 1.0 m). Eslesmeyen tespitler yeni iz baslatir, ust uste
max_age kare eslesmeyen izler silinir. Bir iz en az min_hits kez eslestikten
sonra cikti olarak raporlanir.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from sahne import DT
except ImportError:          # bagimsiz kullanim (or. Colab'da WILDTRACK): 2 FPS
    DT = 0.5


class KalmanTrack:
    _F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    _H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    _Q = np.diag([0.02, 0.02, 0.15, 0.15])
    _R = np.diag([0.02, 0.02])

    def __init__(self, tid, xy, q_vel=0.15):
        self._Q = np.diag([0.02, 0.02, q_vel, q_vel])
        self.id = tid
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([0.05, 0.05, 1.0, 1.0])
        self.hits, self.misses = 1, 0

    def predict(self):
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self._Q

    def update(self, z):
        S = self._H @ self.P @ self._H.T + self._R
        Kg = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ (z - self._H @ self.x)
        self.P = (np.eye(4) - Kg @ self._H) @ self.P
        self.hits += 1
        self.misses = 0


class BEVTracker:
    def __init__(self, gate=1.0, max_age=3, min_hits=2, q_vel=0.15):
        self.gate, self.max_age, self.min_hits, self.q_vel = gate, max_age, min_hits, q_vel
        self.tracks: list[KalmanTrack] = []
        self.next_id = 0
        self.frame = 0

    def step(self, dets_xy):
        for t in self.tracks:
            t.predict()
        matched_t, matched_d = set(), set()
        if self.tracks and len(dets_xy):
            pred = np.array([t.x[:2] for t in self.tracks])
            cost = np.linalg.norm(pred[:, None] - dets_xy[None], axis=2)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] <= self.gate:
                    self.tracks[i].update(dets_xy[j])
                    matched_t.add(i)
                    matched_d.add(j)
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1
        out = []
        for i, t in enumerate(self.tracks):
            if i in matched_t and (t.hits >= self.min_hits or self.frame < self.min_hits):
                out.append((t.id, t.x[0], t.x[1]))
        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]
        for j in range(len(dets_xy)):
            if j not in matched_d:
                self.tracks.append(KalmanTrack(self.next_id, dets_xy[j], self.q_vel))
                self.next_id += 1
                if self.frame < self.min_hits:
                    out.append((self.next_id - 1, dets_xy[j][0], dets_xy[j][1]))
        self.frame += 1
        return out


def run_tracker(det_list, **kw):
    """det_list: kare basina (n,>=2) tespit dizileri. Doner: kare basina [(id, x, y)]."""
    trk = BEVTracker(**kw)
    return [trk.step(np.asarray(d)[:, :2]) for d in det_list]
