from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from .ballistics import Ball, TrajectoryTable
from .config import resolve_path


@dataclass
class ThrowSolution:
    valid: bool
    reason: str = ""
    t_release: float = 0.0
    t_catch: float = 0.0
    catch_xy: tuple = (0.0, 0.0)
    range_m: float = 0.0
    pan_deg: float = 0.0
    speed_mps: float = 0.0
    pwm: int = 0
    flight_s: float = 0.0


class WheelMap:

    def __init__(self, speed_pwm_pairs):
        arr = np.array(sorted(speed_pwm_pairs, key=lambda p: p[1]), dtype=float)
        pwms = arr[:, 1]
        speeds = np.maximum.accumulate(arr[:, 0])
        uniq = np.unique(pwms)
        self.pwms = uniq
        self.speeds = np.array([speeds[pwms == p].mean() for p in uniq])
        if self.pwms[0] > 0:
            self.pwms = np.insert(self.pwms, 0, 0.0)
            self.speeds = np.insert(self.speeds, 0, 0.0)
        self.speeds = np.maximum.accumulate(self.speeds)

    @classmethod
    def from_config(cls, cfg) -> "WheelMap":
        path = resolve_path(cfg.wheels.calibration_file)
        if path.exists():
            data = json.loads(path.read_text())
            pairs = [(t["speed_mps"], t["pwm"]) for t in data.get("throws", [])]
            if len(pairs) >= 2:
                return cls(pairs)
        return cls([tuple(p) for p in cfg.wheels.default_table])

    @property
    def max_speed(self) -> float:
        return float(self.speeds[-1])

    def pwm_for_speed(self, v: float) -> int | None:
        if v > self.max_speed:
            return None
        sp, idx = np.unique(self.speeds, return_index=True)
        return int(round(float(np.interp(v, sp, self.pwms[idx]))))

    def speed_for_pwm(self, pwm: float) -> float:
        return float(np.interp(pwm, self.pwms, self.speeds))


class Planner:
    def __init__(self, cfg, wheel_map: WheelMap | None = None):
        L = cfg.launcher
        self.L = L
        self.ball = Ball.from_config(cfg)
        self.table = TrajectoryTable(L.tilt_deg, L.launch_height_m, L.catch_height_m, self.ball.k)
        self.wheels = wheel_map or WheelMap.from_config(cfg)
        self.min_range = max(L.min_range_m, self.table.min_range)
        self.max_range = min(L.max_range_m, self.table.max_range)

    def solve(self, pos, vel, t_state: float, t_release: float) -> ThrowSolution:
        pos, vel = np.asarray(pos, float), np.asarray(vel, float)
        lead = t_release - t_state
        T = 1.0
        p = pos
        # flight time depends on where he is, and where he is depends on flight time.
        # guess T, move him, look up tof, repeat. converges in a handful of iters
        for _ in range(30):
            p = pos + vel * (lead + T)
            d = math.hypot(*p) + self.L.range_trim_m
            if d < self.min_range:
                return ThrowSolution(False, f"too close ({d:.1f} m)", catch_xy=tuple(p), range_m=d)
            if d > self.max_range:
                return ThrowSolution(False, f"too far ({d:.1f} m)", catch_xy=tuple(p), range_m=d)
            T_new = self.table.tof_for_range(d)
            if abs(T_new - T) < 1e-4:
                T = T_new
                break
            T = T_new
        p = pos + vel * (lead + T)
        d = math.hypot(*p) + self.L.range_trim_m
        pan = math.degrees(math.atan2(p[0], p[1])) + self.L.pan_trim_deg
        base = dict(t_release=t_release, t_catch=t_release + T, catch_xy=(float(p[0]), float(p[1])),
                    range_m=d, pan_deg=pan, flight_s=T)
        if abs(pan) > self.L.pan_limit_deg:
            return ThrowSolution(False, f"outside pan range ({pan:+.0f} deg)", **base)
        speed = self.table.speed_for_range(d)
        if speed is None:
            return ThrowSolution(False, "no trajectory", **base)
        pwm = self.wheels.pwm_for_speed(speed)
        if pwm is None:
            return ThrowSolution(False, f"needs {speed:.1f} m/s (> calibrated max)", speed_mps=speed, **base)
        return ThrowSolution(True, "", speed_mps=speed, pwm=pwm, **base)
