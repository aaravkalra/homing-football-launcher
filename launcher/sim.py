from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from .ballistics import simulate_flight
from .field import FieldModel

# (start xy in m, heading deg, speed m/s). +y is downfield, away from the gun
ROUTES = {
    "go":       ((1.0, 6.0), 0.0, 3.5),
    "slant":    ((-5.0, 6.0), 50.0, 3.5),
    "out":      ((-1.0, 9.0), 90.0, 3.0),
    "cross":    ((-7.0, 12.0), 95.0, 3.5),
    "post":     ((3.0, 6.0), -25.0, 4.0),
    "comeback": ((0.5, 18.0), 180.0, 2.5),
}


@dataclass
class Route:
    start: tuple
    heading_deg: float
    speed: float
    appear_t: float = 0.8
    go_t: float = 2.0
    accel: float = 3.0

    @classmethod
    def named(cls, name: str, rng: random.Random | None = None, jitter: bool = False) -> "Route":
        (x, y), h, v = ROUTES[name]
        if jitter and rng:
            x += rng.uniform(-1.0, 1.0); y += rng.uniform(-1.0, 1.0)
            h += rng.uniform(-10, 10); v *= rng.uniform(0.85, 1.15)
        return cls((x, y), h, v)

    def pos(self, t: float) -> np.ndarray:
        d = np.array([math.sin(math.radians(self.heading_deg)), math.cos(math.radians(self.heading_deg))])
        tr = max(0.0, t - self.go_t)
        t_acc = self.speed / self.accel
        if tr < t_acc:
            s = 0.5 * self.accel * tr * tr
        else:
            s = 0.5 * self.accel * t_acc ** 2 + self.speed * (tr - t_acc)
        return np.array(self.start) + d * s

    def visible(self, t: float) -> bool:
        return t >= self.appear_t


class SimCamera:
    def __init__(self, width, height, pos, pitch_deg, hfov_deg):
        self.w, self.h = width, height
        self.C = np.array(pos, dtype=float)
        self.f = (width / 2) / math.tan(math.radians(hfov_deg / 2))
        p = math.radians(pitch_deg)
        self.R = np.array([[1.0, 0.0, 0.0],
                           [0.0, -math.sin(p), -math.cos(p)],
                           [0.0, math.cos(p), -math.sin(p)]])

    def project(self, pts):
        pc = (np.asarray(pts, float) - self.C) @ self.R.T
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.f * pc[:, 0] / z + self.w / 2, self.f * pc[:, 1] / z + self.h / 2], axis=1)
        return uv, z

    def field_model(self, ground_pts, noise_px=0.0, rng=None) -> FieldModel:
        g = np.asarray(ground_pts, float)
        uv, _ = self.project(np.c_[g, np.zeros(len(g))])
        if noise_px:
            r = rng or random.Random(0)
            uv = uv + np.array([[r.gauss(0, noise_px), r.gauss(0, noise_px)] for _ in uv])
        return FieldModel.from_correspondences(uv, g)


@dataclass
class Ball:
    t0: float
    ts: np.ndarray
    pts: np.ndarray
    result: str | None = None
    miss_m: float | None = None


class SimWorld:
    def __init__(self, cfg, route: Route, seed: int = 0):
        self.cfg = cfg
        s = cfg.sim
        self.rng = random.Random(seed)
        self.route = route
        self.cam = SimCamera(cfg.camera.width, cfg.camera.height, s.camera_pos, s.camera_pitch_deg,
                             s.camera_hfov_deg)
        self.balls: list[Ball] = []
        self.wheel_map = None
        self.k_true = None
        self._bg = self._render_background()
        self._noise = [np.random.default_rng(seed + i).normal(0, 4, self._bg.shape).astype(np.int16)
                       for i in range(4)]
        self._frame_i = 0

    def _poly(self, img, ground_pts_3d, color):
        uv, z = self.cam.project(ground_pts_3d)
        if (z <= 0.1).any():
            return
        cv2.fillPoly(img, [np.round(uv).astype(np.int32)], color, lineType=cv2.LINE_AA)

    def _line(self, img, a, b, color, width_m=0.1):
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * width_m / 2
        pts = [a + n, b + n, b - n, a - n]
        self._poly(img, np.c_[pts, np.zeros(4)], color)

    def _render_background(self):
        h, w = self.cfg.camera.height, self.cfg.camera.width
        img = np.zeros((h, w, 3), np.uint8)
        horizon = self.cam.project(np.array([[0, 1e5, 0.0]]))[0][0][1]
        hz = int(np.clip(horizon, 0, h))
        img[:hz] = (210, 180, 140)
        grass = np.zeros((h - hz, w, 3), np.uint8)
        grass[:] = (60, 140, 55)
        stripes = (np.arange(h - hz)[:, None] // 18 % 2) * 8
        img[hz:] = np.clip(grass.astype(int) + stripes[..., None], 0, 255).astype(np.uint8)
        for y in np.arange(5, 60, 5.0):
            self._line(img, (-25, y), (25, y), (235, 235, 235), 0.1)
        for x in (-25, 25):
            self._line(img, (x, 1.5), (x, 60), (235, 235, 235), 0.1)
        for gx, gy in self.cfg.field.calibration_points:
            base = np.array([[gx - 0.12, gy, 0], [gx + 0.12, gy, 0], [gx, gy, 0.3]])
            self._poly(img, base, (0, 120, 255))
        return img

    def _draw_runner(self, img, p):
        to_cam = np.array([p[0] - self.cam.C[0], p[1] - self.cam.C[1]])
        side = np.array([-to_cam[1], to_cam[0]]) / (np.linalg.norm(to_cam) + 1e-9)

        def quad(z0, z1, half_w, color):
            a, b = p - side * half_w, p + side * half_w
            self._poly(img, np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]]), color)

        quad(0.0, 0.9, 0.20, (90, 50, 30))
        quad(0.9, 1.5, 0.25, (30, 30, 200))
        quad(1.5, 1.78, 0.11, (120, 160, 210))

    def render(self, t: float):
        img = self._bg.copy()
        if self.route.visible(t):
            self._draw_runner(img, self.route.pos(t))
        for b in self.balls:
            if b.ts[0] <= t - b.t0 <= b.ts[-1]:
                i = int(np.searchsorted(b.ts, t - b.t0))
                uv, z = self.cam.project(b.pts[min(i, len(b.pts) - 1)][None])
                if z[0] > 0.2:
                    r = max(2, int(self.cam.f * 0.08 / z[0]))
                    cv2.circle(img, tuple(np.round(uv[0]).astype(int)), r, (40, 60, 150), -1, cv2.LINE_AA)
        self._frame_i += 1
        noise = self._noise[self._frame_i % len(self._noise)]
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def launch(self, t: float, pan_deg: float, pwm_left: float, pwm_right: float):
        s, L = self.cfg.sim, self.cfg.launcher
        speed = self.wheel_map.speed_for_pwm((pwm_left + pwm_right) / 2) * (1 + self.rng.gauss(0, s.speed_noise))
        pan = math.radians(pan_deg + self.rng.gauss(0, s.pan_noise_deg))
        ts, hor, z = simulate_flight(speed, L.tilt_deg, L.launch_height_m, self.k_true * s.drag_scale)
        pts = np.c_[hor * math.sin(pan), hor * math.cos(pan), z]
        self.balls.append(Ball(t, ts, pts))

    def update(self, t: float):
        reach = self.cfg.sim.catch_radius_m
        for b in self.balls:
            if b.result is not None or t - b.t0 < b.ts[-1]:
                continue
            best = 1e9
            for tt, p in zip(b.ts[::5], b.pts[::5]):
                if 0.4 <= p[2] <= 2.3:
                    r = self.route.pos(b.t0 + tt)
                    best = min(best, float(np.hypot(p[0] - r[0], p[1] - r[1])))
            b.miss_m = best
            b.result = "CATCH" if best <= reach else "MISS"

    def done(self) -> bool:
        return bool(self.balls) and all(b.result for b in self.balls)
