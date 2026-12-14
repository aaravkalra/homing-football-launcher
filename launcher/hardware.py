from __future__ import annotations

import math
import queue
import threading
import time


class PanGeometry:
    def __init__(self, L):
        # motor steps -> turret degrees, including the belt ratio. sign flips if
        # the wiring makes +pan go the wrong way on the field
        self.steps_per_deg = L.steps_per_rev * L.microsteps * L.pan_gear_ratio / 360.0
        self.sign = -1 if L.pan_invert else 1
        self.limit_steps = int(L.pan_limit_deg * self.steps_per_deg)
        self.max_speed = L.pan_max_deg_s * self.steps_per_deg
        self.accel = L.pan_accel_deg_s2 * self.steps_per_deg

    def deg_to_steps(self, deg: float) -> int:
        return int(round(self.sign * deg * self.steps_per_deg))

    def steps_to_deg(self, steps: float) -> float:
        return self.sign * steps / self.steps_per_deg


class LauncherIO:

    def __init__(self, geom: PanGeometry):
        self.geom = geom
        self.pan_pos = 0
        self.pan_target = 0
        self.wheel_pwm = (0, 0)
        self.wheel_cmd = (0, 0)
        self.feed_busy = False
        self._events: queue.Queue = queue.Queue()

    @property
    def pan_deg(self) -> float:
        return self.geom.steps_to_deg(self.pan_pos)

    def events(self) -> list[str]:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def pan_to_deg(self, deg: float):
        self.pan_to(self.geom.deg_to_steps(deg))

    def configure(self): ...
    def set_wheels(self, left: int, right: int): ...
    def pan_to(self, steps: int): ...
    def zero_pan(self): ...
    def fire(self): ...
    def stop(self): ...
    def enable_stepper(self, on: bool): ...
    def update(self, now: float): ...
    def close(self): ...


def find_arduino_port() -> str:
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        text = f"{p.device} {p.description} {p.manufacturer}".lower()
        if any(k in text for k in ("arduino", "usbmodem", "wchusbserial", "ch340", "ttyacm", "usbserial")):
            return p.device
    raise SystemExit("No Arduino found. Plug it in or set serial.port in config.yaml. Ports seen: "
                     + (", ".join(p.device for p in ports) or "none"))


class ArduinoLink(LauncherIO):
    def __init__(self, port: str, baud: int, geom: PanGeometry, keepalive: bool = False):
        super().__init__(geom)
        import serial
        if port == "auto":
            port = find_arduino_port()
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self._lock = threading.Lock()
        self._last_send = 0.0
        self._last_wheels_sent = None
        self._last_pan_sent = None
        self._ready = threading.Event()
        self._alive = True
        threading.Thread(target=self._reader, daemon=True).start()
        if not self._ready.wait(4.0):
            self._send("?")
            if not self._ready.wait(2.0):
                raise SystemExit(f"Arduino on {port} did not say READY — is the firmware uploaded?")
        self.configure()
        if keepalive:
            threading.Thread(target=self._keepalive, daemon=True).start()

    def _reader(self):
        while self._alive:
            try:
                raw = self.ser.readline()
            except Exception as e:
                self._events.put(f"ERR serial: {e}")
                return
            if not raw:
                continue
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            if line.startswith("READY"):
                self._ready.set()
            if line.startswith("S "):
                parts = line.split()
                try:
                    self.pan_pos, self.pan_target = int(parts[1]), int(parts[2])
                    self.wheel_pwm = (int(parts[3]), int(parts[4]))
                    self.feed_busy = parts[5] != "0"
                except (IndexError, ValueError):
                    pass
                continue
            self._events.put(line)

    def _keepalive(self):
        while self._alive:
            if time.monotonic() - self._last_send > 0.2:
                self._send("H")
            time.sleep(0.05)

    def _send(self, line: str):
        with self._lock:
            self.ser.write((line + "\n").encode())
            self._last_send = time.monotonic()

    def configure(self):
        g = self.geom
        self._send(f"L {g.limit_steps}")
        self._send(f"V {int(g.max_speed)} {int(g.accel)}")

    def set_wheels(self, left: int, right: int):
        left, right = int(max(0, min(255, left))), int(max(0, min(255, right)))
        self.wheel_cmd = (left, right)
        if (left, right) != self._last_wheels_sent:
            self._send(f"W {left} {right}")
            self._last_wheels_sent = (left, right)

    def pan_to(self, steps: int):
        steps = int(max(-self.geom.limit_steps, min(self.geom.limit_steps, steps)))
        if steps != self._last_pan_sent:
            self._send(f"P {steps}")
            self._last_pan_sent = steps
            self.pan_target = steps

    def zero_pan(self):
        self._send("Z")
        self._last_pan_sent = 0

    def fire(self):
        self._send("F")

    def stop(self):
        self._send("S")
        self.wheel_cmd = (0, 0)
        self._last_wheels_sent = (0, 0)
        self._last_pan_sent = None

    def enable_stepper(self, on: bool):
        self._send(f"E {1 if on else 0}")

    def update(self, now: float):
        if time.monotonic() - self._last_send > 0.2:
            self._send("H")

    def close(self):
        try:
            self.stop()
            time.sleep(0.05)
        finally:
            self._alive = False
            self.ser.close()


class MockLauncher(LauncherIO):
    RAMP_UP_PER_S = 3 / 0.005
    RAMP_DOWN_PER_S = 6 / 0.005
    MIN_FIRE_PWM = 40

    def __init__(self, geom: PanGeometry, feed_delay_s: float = 0.25, on_release=None, spinup_s: float = 1.5):
        super().__init__(geom)
        self.feed_delay = feed_delay_s
        self.on_release = on_release
        self.motor_tau = spinup_s / 3.0
        self.motor = [0.0, 0.0]
        self._pos = 0.0
        self._speed = 0.0
        self._pwm = [0.0, 0.0]
        self._now = None
        self._release_at = None
        self._feed_until = None

    def configure(self):
        pass

    def set_wheels(self, left, right):
        self.wheel_cmd = (int(max(0, min(255, left))), int(max(0, min(255, right))))

    def pan_to(self, steps):
        self.pan_target = int(max(-self.geom.limit_steps, min(self.geom.limit_steps, steps)))

    def zero_pan(self):
        self._pos = 0.0
        self.pan_target = 0

    def fire(self):
        if self._feed_until is not None:
            self._events.put("ERR feed busy")
        elif min(self._pwm) < self.MIN_FIRE_PWM:
            self._events.put("ERR wheels not spinning")
        else:
            self._events.put("FIRED")
            now = self._now or 0.0
            self._release_at = now + self.feed_delay
            self._feed_until = now + 0.65
            self.feed_busy = True

    def stop(self):
        self.wheel_cmd = (0, 0)
        self.pan_target = int(round(self._pos))

    def enable_stepper(self, on):
        pass

    def update(self, now: float):
        if self._now is None:
            self._now = now
        dt = max(0.0, now - self._now)
        n = max(1, int(math.ceil(dt / 0.002)))
        h = dt / n if dt > 0 else 0.0
        for i in range(n):
            t = self._now + (i + 1) * h
            self._step_pan(h)
            for k in range(2):
                tgt = self.wheel_cmd[k]
                rate = self.RAMP_UP_PER_S if tgt > self._pwm[k] else self.RAMP_DOWN_PER_S
                delta = max(-rate * h, min(rate * h, tgt - self._pwm[k]))
                self._pwm[k] += delta
                self.motor[k] += (self._pwm[k] - self.motor[k]) * (h / self.motor_tau)
            if self._release_at is not None and t >= self._release_at:
                self._release_at = None
                if self.on_release:
                    self.on_release(t, self.geom.steps_to_deg(self._pos), self.motor[0], self.motor[1])
            if self._feed_until is not None and t >= self._feed_until:
                self._feed_until = None
                self.feed_busy = False
        self._now = now
        self.pan_pos = int(round(self._pos))
        self.wheel_pwm = (int(self._pwm[0]), int(self._pwm[1]))

    def _step_pan(self, h):
        if h <= 0:
            return
        g = self.geom
        dist = self.pan_target - self._pos
        stop_dist = self._speed ** 2 / (2 * g.accel)
        same_dir = (dist > 0 and self._speed >= 0) or (dist < 0 and self._speed <= 0)
        if abs(dist) < 0.5 and abs(self._speed) < g.accel * h * 2:
            self._speed = 0.0
            self._pos = float(self.pan_target)
            return
        if not same_dir or abs(dist) <= stop_dist:
            dv = min(abs(self._speed), g.accel * h)
            self._speed -= math.copysign(dv, self._speed) if self._speed else 0.0
        else:
            self._speed += math.copysign(g.accel * h, dist)
            self._speed = max(-g.max_speed, min(g.max_speed, self._speed))
        self._pos += self._speed * h

    def close(self):
        pass
