from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
RHO_AIR = 1.2


@dataclass
class Ball:
    mass_kg: float = 0.12
    diameter_m: float = 0.14
    drag_coeff: float = 0.30

    @property
    def k(self) -> float:
        # quadratic drag: a = -k * |v| * v. baked in so the integrator stays simple
        area = math.pi * (self.diameter_m / 2) ** 2
        return 0.5 * RHO_AIR * self.drag_coeff * area / self.mass_kg

    @classmethod
    def from_config(cls, cfg) -> "Ball":
        return cls(cfg.ball.mass_kg, cfg.ball.diameter_m, cfg.ball.drag_coeff)


def simulate_flight(speed: float, tilt_deg: float, launch_h: float, k: float,
                    dt: float = 0.002, t_max: float = 8.0):
    th = math.radians(tilt_deg)
    x, z = 0.0, launch_h
    vx, vz = speed * math.cos(th), speed * math.sin(th)
    ts, xs, zs = [0.0], [x], [z]
    t = 0.0
    while z >= 0.0 and t < t_max:
        sp = math.hypot(vx, vz)
        vx += -k * sp * vx * dt
        vz += (-G - k * sp * vz) * dt
        x += vx * dt
        z += vz * dt
        t += dt
        ts.append(t); xs.append(x); zs.append(z)
    return np.array(ts), np.array(xs), np.array(zs)


# one step for a whole grid of speeds. stops a trajectory the first time it
# falls through catch height on the way down — that's the catch, not the bounce
def _crossings(speeds, tilt_deg, launch_h, target_h, k, dt=0.002, t_max=8.0):
    v = np.asarray(speeds, dtype=float)
    th = math.radians(tilt_deg)
    x = np.zeros_like(v)
    z = np.full_like(v, launch_h)
    vx, vz = v * math.cos(th), v * math.sin(th)
    rng = np.full_like(v, np.nan)
    tof = np.full_like(v, np.nan)
    active = np.ones(v.shape, dtype=bool)
    t = 0.0
    while t < t_max and active.any():
        sp = np.hypot(vx, vz)
        vx_n = vx - k * sp * vx * dt
        vz_n = vz + (-G - k * sp * vz) * dt
        x_n = x + vx_n * dt
        z_n = z + vz_n * dt
        cross = active & (z >= target_h) & (z_n < target_h) & (vz_n < 0)
        if cross.any():
            frac = (z[cross] - target_h) / (z[cross] - z_n[cross])
            rng[cross] = x[cross] + frac * (x_n[cross] - x[cross])
            tof[cross] = t + frac * dt
            active &= ~cross
        active &= ~((vz_n < 0) & (z_n < target_h))
        x, z, vx, vz = x_n, z_n, vx_n, vz_n
        t += dt
    return rng, tof


class TrajectoryTable:

    def __init__(self, tilt_deg: float, launch_h: float, target_h: float, k: float,
                 v_min: float = 1.0, v_max: float = 40.0, n: int = 400):
        self.tilt_deg, self.launch_h, self.target_h, self.k = tilt_deg, launch_h, target_h, k
        speeds = np.linspace(v_min, v_max, n)
        rng, tof = _crossings(speeds, tilt_deg, launch_h, target_h, k)
        ok = np.isfinite(rng)
        speeds, rng, tof = speeds[ok], rng[ok], tof[ok]
        keep = np.concatenate(([True], np.diff(rng) > 1e-6))
        self.speeds, self.ranges, self.tofs = speeds[keep], rng[keep], tof[keep]
        if len(self.ranges) < 2:
            raise ValueError("No usable trajectories — check tilt / launch height / catch height")

    @property
    def min_range(self) -> float:
        return float(self.ranges[0])

    @property
    def max_range(self) -> float:
        return float(self.ranges[-1])

    def speed_for_range(self, d: float) -> float | None:
        if not (self.min_range <= d <= self.max_range):
            return None
        return float(np.interp(d, self.ranges, self.speeds))

    def tof_for_range(self, d: float) -> float:
        return float(np.interp(d, self.ranges, self.tofs))

    def range_for_speed(self, v: float) -> float:
        return float(np.interp(v, self.speeds, self.ranges))
