from __future__ import annotations

import math
from enum import Enum

from .hardware import LauncherIO
from .planner import Planner, ThrowSolution


class State(str, Enum):
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    ARMED = "ARMED"
    FIRING = "FIRING"
    COOLDOWN = "COOLDOWN"
    ESTOP = "E-STOP"


class LauncherController:
    def __init__(self, cfg, io: LauncherIO, planner: Planner):
        self.cfg, self.io, self.planner = cfg, io, planner
        self.W, self.T, self.L = cfg.wheels, cfg.throw, cfg.launcher
        self.state = State.IDLE
        self.solution: ThrowSolution | None = None
        self.message = ""
        self.auto_fire = bool(self.T.auto_fire)
        self.wheel_est = 0.0
        self.wheel_target = 0.0
        self.wheel_needed = 0.0
        self._needed_rate = 0.0
        self._last_needed = None
        self.throws: list[dict] = []
        self._fire_requested = False
        self._state_since = 0.0
        self._last_now = None
        self._last_track_t = -1e9
        self._fired_ids: set[int] = set()
        self._moving_since = None
        io.configure()

    def request_fire(self):
        self._fire_requested = True

    def estop(self):
        self.io.stop()
        self._set(State.ESTOP, self._last_now or 0.0, "E-STOP — press R to reset")

    def reset(self):
        if self.state == State.ESTOP:
            self._set(State.IDLE, self._last_now or 0.0, "reset")

    def step(self, now: float, track):
        dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
        self._last_now = now
        self.io.update(now)
        # wheels don't hit commanded pwm instantly. first-order lag so "ready"
        # means the ball will actually leave at the speed we planned
        tau = max(1e-3, self.W.spinup_s / 3.0)
        self.wheel_est += (self.wheel_target - self.wheel_est) * (1 - math.exp(-dt / tau))

        for ev in self.io.events():
            if ev.startswith("BTN"):
                self.request_fire()
            elif ev.startswith(("ERR", "WDT")):
                self.message = f"arduino: {ev}"

        if self.state == State.ESTOP:
            self._fire_requested = False
            self._wheels(0)
            return

        have = track is not None and track.confirmed
        if have:
            self._last_track_t = now
            t_release = now + self.T.feed_delay_s
            self.solution = self.planner.solve(track.pos, track.vel, track.t, t_release)
        else:
            self.solution = None
        sol = self.solution
        if have and track.speed >= self.T.auto_fire_min_speed_mps:
            if self._moving_since is None:
                self._moving_since = now
        else:
            self._moving_since = None
        steady = self._moving_since is not None and now - self._moving_since >= self.T.auto_fire_after_s

        if sol is not None and sol.valid and self.state != State.FIRING:
            self.io.pan_to_deg(sol.pan_deg)
            if self._last_needed is not None and dt > 0:
                rate = (sol.pwm - self._last_needed) / dt
                self._needed_rate += (rate - self._needed_rate) * min(1.0, dt / 0.3)
            self._last_needed = self.wheel_needed = float(sol.pwm)
            if self.W.prespin or self.state == State.ARMED:
                # add tau * d(pwm)/dt so the laggy estimate arrives at the target
                # instead of always trailing a moving runner
                self._wheels(min(255.0, max(0.0, sol.pwm + tau * self._needed_rate)))
        elif sol is None or not sol.valid:
            self._last_needed, self._needed_rate = None, 0.0
        if not have and now - self._last_track_t > self.T.lost_grace_s and self.state != State.FIRING:
            self._wheels(self.W.idle_pwm)

        s = self.state
        if s == State.IDLE:
            if have:
                self._set(State.TRACKING, now, f"tracking runner #{track.id}")
            if self._fire_requested:
                self.message = "no runner to throw to"
        elif s == State.TRACKING:
            if not have and now - self._last_track_t > self.T.lost_grace_s:
                self._set(State.IDLE, now, "lost runner")
            elif self._fire_requested or (
                    self.auto_fire and have and steady and track.id not in self._fired_ids):
                self._set(State.ARMED, now, "armed — waiting for aim + wheel speed")
                if have:
                    self._fired_ids.add(track.id)
        elif s == State.ARMED:
            if not have and now - self._last_track_t > self.T.lost_grace_s:
                self._set(State.IDLE, now, "lost runner while armed — throw cancelled")
            elif now - self._state_since > self.T.arm_timeout_s:
                why = sol.reason if (sol and not sol.valid) else "aim/wheels never settled"
                self._set(State.TRACKING, now, f"throw cancelled: {why}")
            elif self._ready(sol):
                self.io.fire()
                self.throws.append(self._record(now, track, sol))
                self._set(State.FIRING, now, f"FIRE  {sol.range_m:.1f} m  pan {sol.pan_deg:+.1f}")
        elif s == State.FIRING:
            if now - self._state_since > self.T.feed_delay_s + 0.4:
                self._set(State.COOLDOWN, now)
        elif s == State.COOLDOWN:
            if now - self._state_since > self.T.cooldown_s:
                self._set(State.TRACKING if have else State.IDLE, now)
        self._fire_requested = False

    def pan_error_deg(self) -> float:
        return abs(self.io.geom.steps_to_deg(self.io.pan_target - self.io.pan_pos))

    def wheels_ready(self) -> bool:
        need = self.wheel_needed
        return need > 0 and self.wheel_target > 0 and abs(self.wheel_est - need) <= self.W.ready_tolerance * need

    def _ready(self, sol) -> bool:
        return (sol is not None and sol.valid and self.pan_error_deg() <= self.L.pan_tolerance_deg
                and self.wheels_ready())

    def _wheels(self, pwm):
        self.wheel_target = float(pwm)
        self.io.set_wheels(int(round(pwm)), int(round(pwm * self.W.balance_right)))

    def _set(self, state, now, msg=None):
        self.state = state
        self._state_since = now
        if msg:
            self.message = msg

    def _record(self, now, track, sol) -> dict:
        return {
            "t_fire": now, "track_id": track.id,
            "runner_x": float(track.pos[0]), "runner_y": float(track.pos[1]),
            "runner_vx": float(track.vel[0]), "runner_vy": float(track.vel[1]),
            "direction": track.direction,
            "catch_x": sol.catch_xy[0], "catch_y": sol.catch_xy[1],
            "range_m": sol.range_m, "pan_deg": sol.pan_deg, "speed_mps": sol.speed_mps,
            "pwm": sol.pwm, "wheel_est": round(self.wheel_est, 1), "flight_s": sol.flight_s,
            "pan_actual_deg": self.io.pan_deg,
        }
