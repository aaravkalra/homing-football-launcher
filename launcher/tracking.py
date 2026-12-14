from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

DIRECTIONS = ["AWAY", "AWAY-RIGHT", "RIGHT", "TOWARD-RIGHT", "TOWARD", "TOWARD-LEFT", "LEFT", "AWAY-LEFT"]


def direction_label(vel, still_speed: float) -> str:
    speed = math.hypot(*vel)
    if speed < still_speed:
        return "STILL"
    heading = math.degrees(math.atan2(vel[0], vel[1])) % 360
    return DIRECTIONS[int(((heading + 22.5) % 360) // 45)]


# constant-velocity. state is [x, y, vx, vy]. accel noise is what lets him cut
class KalmanCV:

    def __init__(self, xy, t, accel_noise, pos_std, vel_std=3.0):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([pos_std ** 2, pos_std ** 2, vel_std ** 2, vel_std ** 2])
        self.q = accel_noise ** 2
        self.t = t
        self.Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Gm = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Gm @ Gm.T * self.q
        self.t = t

    def update(self, z, r_std):
        R = np.eye(2) * r_std ** 2
        y = np.asarray(z) - self.Hm @ self.x
        S = self.Hm @ self.P @ self.Hm.T + R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.Hm) @ self.P

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()


@dataclass
class TrackState:
    id: int
    t: float
    pos: np.ndarray
    vel: np.ndarray
    confirmed: bool
    age_s: float
    hits: int
    missed: int
    direction: str
    bbox: tuple | None = None
    history: list = field(default_factory=list)

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.vel))

    @property
    def heading_deg(self) -> float:
        return math.degrees(math.atan2(self.vel[0], self.vel[1]))

    def predict(self, t: float) -> np.ndarray:
        return self.pos + self.vel * (t - self.t)


class Tracker:
    def __init__(self, c):
        self.c = c
        self.kf: KalmanCV | None = None
        self.next_id = 1
        self.id = 0
        self.hits = self.missed = 0
        self.t_start = 0.0
        self.bbox = None
        self.history: deque = deque()

    def _r_std(self, xy) -> float:
        return self.c.meas_noise_base_m + self.c.meas_noise_per_m * math.hypot(*xy)

    def reset(self):
        self.kf = None

    def update(self, t: float, dets) -> TrackState | None:
        cands = [d for d in dets if d.ground is not None]
        if self.kf is not None:
            self.kf.predict(t)
            pred = self.kf.pos
            best, best_d = None, self.c.gate_m
            for d in cands:
                dist = math.hypot(d.ground[0] - pred[0], d.ground[1] - pred[1])
                if dist < best_d:
                    best, best_d = d, dist
            if best is not None:
                self.kf.update(best.ground, self._r_std(best.ground))
                self.hits += 1
                self.missed = 0
                self.bbox = best.bbox
            else:
                self.missed += 1
                self.bbox = None
                if self.missed > self.c.max_missed_frames:
                    self.kf = None
        if self.kf is None:
            if not cands:
                return None
            d = cands[0]
            self.kf = KalmanCV(d.ground, t, self.c.accel_noise, self._r_std(d.ground))
            self.id = self.next_id
            self.next_id += 1
            self.hits, self.missed, self.t_start = 1, 0, t
            self.bbox = d.bbox
            self.history.clear()

        pos, vel = self.kf.pos, self.kf.vel
        self.history.append((t, float(pos[0]), float(pos[1])))
        while self.history and t - self.history[0][0] > self.c.history_s:
            self.history.popleft()
        return TrackState(
            id=self.id, t=t, pos=pos, vel=vel,
            confirmed=self.hits >= self.c.min_hits_to_confirm,
            age_s=t - self.t_start, hits=self.hits, missed=self.missed,
            direction=direction_label(vel, self.c.stationary_speed_mps),
            bbox=self.bbox, history=list(self.history),
        )
