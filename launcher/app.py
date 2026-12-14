from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from . import ui
from .ballistics import Ball, TrajectoryTable
from .config import load_config, resolve_path
from .controller import LauncherController, State
from .detectors import Detector
from .field import FieldModel
from .hardware import ArduinoLink, MockLauncher, PanGeometry
from .planner import Planner, WheelMap
from .sim import ROUTES, Route, SimWorld
from .tracking import Tracker

WINDOW = "Homing Football Launcher"


class CameraSource:
    realtime = True

    def __init__(self, cfg):
        c = cfg.camera
        src = c.source
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera {src!r}. Try camera.source: 1 in config.yaml")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.height)
        self.cap.set(cv2.CAP_PROP_FPS, c.fps)
        if not c.autofocus:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.latency = c.latency_s
        self.fps = c.fps

    def read(self):
        ok, frame = self.cap.read()
        return ok, frame, time.monotonic() - self.latency

    def now(self):
        return time.monotonic()

    def close(self):
        self.cap.release()


class VideoSource:
    realtime = False

    def __init__(self, path, cfg):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.latency = cfg.camera.latency_s
        self.i = 0
        self.t = 0.0

    def read(self):
        ok, frame = self.cap.read()
        self.t = self.i / self.fps
        self.i += 1
        return ok, frame, self.t

    def now(self):
        return self.t + self.latency

    def close(self):
        self.cap.release()


class SimSource:
    realtime = False

    def __init__(self, world: SimWorld, cfg):
        self.world, self.fps, self.latency = world, cfg.camera.fps, cfg.camera.latency_s
        self.i, self.t = 0, 0.0

    def read(self):
        self.t = self.i / self.fps
        self.i += 1
        return True, self.world.render(self.t), self.t

    def now(self):
        return self.t + self.latency

    def close(self):
        pass


def ground_detections(dets, field, cfg):
    f = cfg.field
    for d in dets:
        g = field.image_to_ground(d.foot)
        if g is not None and f.ignore_radius_m <= math.hypot(*g) <= f.max_range_m:
            d.ground = g
    return dets


def run_loop(cfg, source, field, ctrl, detector, tracker, *, show=True, world=None, max_t=None,
             on_frame=None, extra_hud=None):
    fps_ema, last = source.fps, time.perf_counter()
    paused = False
    try:
        while True:
            ok, frame, t_cap = source.read()
            if not ok:
                break
            dets = ground_detections(detector.detect(frame), field, cfg)
            track = tracker.update(t_cap, dets)
            now = source.now()
            ctrl.step(now, track)
            if world is not None:
                world.update(now)
            if on_frame:
                on_frame(t_cap, track, ctrl)
            if max_t is not None and t_cap >= max_t:
                break
            if world is not None and world.done() and not show:
                break
            if not show:
                continue

            tnow = time.perf_counter()
            dt = tnow - last
            last = tnow
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(dt, 1e-3))
            extra = extra_hud() if extra_hud else []
            cv2.imshow(WINDOW, ui.draw(frame, field, dets, track, ctrl, fps_ema, extra))
            delay = 1 if source.realtime else max(1, int(1000 / source.fps - (time.perf_counter() - tnow) * 1000))
            key = cv2.waitKey(0 if paused else delay) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                ctrl.request_fire()
            elif key == ord("a"):
                ctrl.auto_fire = not ctrl.auto_fire
            elif key == ord("e"):
                ctrl.estop()
            elif key == ord("r"):
                ctrl.reset()
            elif key == ord("z"):
                ctrl.io.zero_pan()
            elif key == ord("p"):
                paused = not paused
            elif key == ord("b"):
                detector.reset()
                tracker.reset()
                ctrl.message = "background relearned (field should be empty)"
    finally:
        ctrl.io.stop()
        source.close()
        if show:
            cv2.destroyAllWindows()


class ThrowLogger:

    def __init__(self, cfg):
        d = resolve_path(cfg.logging.dir)
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"throws_{datetime.now():%Y%m%d}.csv"
        self.n = 0

    def __call__(self, t, track, ctrl):
        while self.n < len(ctrl.throws):
            row = {"time": datetime.now().isoformat(timespec="seconds"), **ctrl.throws[self.n]}
            new = not self.path.exists()
            with open(self.path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[throw] logged to {self.path.name}: range {row['range_m']:.1f} m, pan {row['pan_deg']:+.1f}")
            self.n += 1


def load_field(cfg) -> FieldModel:
    path = resolve_path(cfg.field.calibration_file)
    if not path.exists():
        raise SystemExit(f"No field calibration at {path}.\nRun:  python -m launcher calibrate-field")
    return FieldModel.load(path)


def cmd_sim(cfg, args):
    if args.detector:
        cfg.detector.type = args.detector
    rng = random.Random(cfg.sim.seed if args.seed is None else args.seed)
    route_names = list(ROUTES) if args.route == "random" else [args.route]
    headless = args.headless or args.trials > 1
    results = []
    for trial in range(args.trials):
        name = rng.choice(route_names)
        route = Route.named(name, rng, jitter=args.trials > 1 or args.route == "random")
        world = SimWorld(cfg, route, seed=rng.randrange(1 << 30))
        field = world.cam.field_model(cfg.field.calibration_points, cfg.sim.calib_noise_px, rng)
        planner = Planner(cfg)
        world.wheel_map = planner.wheels
        world.k_true = planner.ball.k
        io = MockLauncher(PanGeometry(cfg.launcher), cfg.throw.feed_delay_s, on_release=world.launch,
                          spinup_s=cfg.wheels.spinup_s)
        ctrl = LauncherController(cfg, io, planner)
        ctrl.auto_fire = args.auto or headless
        run_loop(cfg, SimSource(world, cfg), field, ctrl, Detector(cfg.detector), Tracker(cfg.tracker),
                 show=not headless, world=world, max_t=args.max_time)
        world.update(1e9)
        if not world.balls:
            results.append((name, "NO THROW", None, ctrl.message))
        for b in world.balls:
            results.append((name, b.result, b.miss_m, ctrl.message if b.result != "CATCH" else ""))
        r = results[-1]
        miss = f"{r[2]:.2f} m" if r[2] is not None else "-"
        print(f"trial {trial + 1:3d}  {name:9s} {r[1]:8s} closest ball {miss:8s} {r[3]}")
    catches = sum(r[1] == "CATCH" for r in results)
    print(f"\n{catches}/{len(results)} caught ({100 * catches / max(1, len(results)):.0f}%)")
    return catches, len(results)


def cmd_run(cfg, args):
    if args.detector:
        cfg.detector.type = args.detector
    field = load_field(cfg)
    source = VideoSource(args.video, cfg) if args.video else CameraSource(cfg)
    geom = PanGeometry(cfg.launcher)
    if args.no_arduino:
        io = MockLauncher(geom, cfg.throw.feed_delay_s, spinup_s=cfg.wheels.spinup_s)
        print("Using pretend motors (--no-arduino).")
    else:
        io = ArduinoLink(cfg.serial.port, cfg.serial.baud, geom)
        print(f"Arduino connected on {io.port}. Make sure the launcher points straight downfield, then press Z.")
    ctrl = LauncherController(cfg, io, Planner(cfg))
    ctrl.auto_fire = args.auto or cfg.throw.auto_fire
    try:
        run_loop(cfg, source, field, ctrl, Detector(cfg.detector), Tracker(cfg.tracker), on_frame=ThrowLogger(cfg))
    finally:
        io.close()


def cmd_track_test(cfg, args):
    if args.detector:
        cfg.detector.type = args.detector
    field = load_field(cfg)
    source = VideoSource(args.video, cfg) if args.video else CameraSource(cfg)
    ctrl = LauncherController(cfg, MockLauncher(PanGeometry(cfg.launcher)), Planner(cfg))
    stats = {"start": None, "frames": 0, "tracked": 0, "best": 0.0, "run_start": None,
             "dirs": collections.Counter(), "last_id": None}

    def on_frame(t, track, c):
        s = stats
        if s["start"] is None:
            s["start"] = t
        s["frames"] += 1
        ok = track is not None and track.confirmed and track.missed == 0
        if ok:
            s["tracked"] += 1
            if s["run_start"] is None or track.id != s["last_id"]:
                s["run_start"] = t
            s["last_id"] = track.id
            s["best"] = max(s["best"], t - s["run_start"])
            s["dirs"][track.direction] += 1
        elif track is None:
            s["run_start"] = None

    def hud():
        s = stats
        el = 0.0 if s["start"] is None else source.now() - s["start"]
        return [f"TRACK TEST  {el:4.1f}/{args.seconds:.0f}s   longest continuous track {s['best']:.1f}s"]

    t0 = None if args.video else source.now()
    run_loop(cfg, source, field, ctrl, Detector(cfg.detector), Tracker(cfg.tracker), on_frame=on_frame,
             extra_hud=hud, max_t=(t0 or 0) + args.seconds + (cfg.camera.latency_s if t0 else 0))
    s = stats
    moving = {k: v for k, v in s["dirs"].items() if k != "STILL"}
    main_dir = max(moving, key=moving.get) if moving else "STILL"
    print("\n=== Track test ===")
    print(f"frames: {s['frames']}, tracked: {s['tracked']} ({100 * s['tracked'] / max(1, s['frames']):.0f}%)")
    print(f"longest continuous track: {s['best']:.1f} s  ({'PASS' if s['best'] >= args.seconds - 0.5 else 'FAIL'} vs {args.seconds:.0f} s)")
    print(f"direction (most frames): {main_dir}   all: {dict(s['dirs'].most_common())}")
    print("Write down the direction the runner actually ran and compare.")


def cmd_calibrate_field(cfg, args):
    pts_g = [tuple(p) for p in cfg.field.calibration_points]
    if args.image:
        frame = cv2.imread(args.image)
    else:
        src = CameraSource(cfg)
        for _ in range(15):
            ok, frame, _ = src.read()
        src.close()
        if not ok:
            raise SystemExit("Could not read from camera")
    clicks: list[tuple[float, float]] = []
    model = None

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(pts_g):
            clicks.append((float(x), float(y)))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("Click each cone in the order shown. U = undo, ENTER = compute, S = save, Q = quit.")
    while True:
        img = frame.copy()
        for i, (u, v) in enumerate(clicks):
            cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), 2)
            cv2.putText(img, f"{pts_g[i]}", (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if model is not None:
            for y in range(2, 31):
                for x0 in range(-10, 10):
                    a, b = model.ground_to_image((x0, y)), model.ground_to_image((x0 + 1, y))
                    if a and b and y % 2 == 0:
                        cv2.line(img, ui._pt(a), ui._pt(b), (0, 255, 255), 1)
            for x in range(-10, 11, 2):
                a, b = model.ground_to_image((x, 2)), model.ground_to_image((x, 30))
                if a and b:
                    cv2.line(img, ui._pt(a), ui._pt(b), (0, 255, 255), 1)
            msg = f"error {model.rms_error_m:.2f} m  — grid = 1-2 m squares. S to save"
        elif len(clicks) < len(pts_g):
            msg = f"click cone at {pts_g[len(clicks)]}  ({len(clicks) + 1}/{len(pts_g)})"
        else:
            msg = "all points clicked — press ENTER"
        cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(WINDOW, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("u") and clicks:
            clicks.pop()
            model = None
        if k in (13, 10) and len(clicks) >= 4:
            model = FieldModel.from_correspondences(clicks, pts_g[: len(clicks)])
            print(f"RMS error: {model.rms_error_m:.3f} m (under ~0.15 m is good)")
        if k == ord("s") and model is not None:
            path = resolve_path(cfg.field.calibration_file)
            model.save(path, image_points=clicks, ground_points=pts_g[: len(clicks)],
                       image_size=list(frame.shape[1::-1]), created=datetime.now().isoformat())
            cv2.imwrite(str(path.with_suffix(".jpg")), frame)
            print(f"Saved {path}")
            break
    cv2.destroyAllWindows()


def cmd_console(cfg, args):
    geom = PanGeometry(cfg.launcher)
    if args.mock:
        io = MockLauncher(geom, cfg.throw.feed_delay_s)
    else:
        io = ArduinoLink(cfg.serial.port, cfg.serial.baud, geom, keepalive=True)
    L = cfg.launcher
    ground_table = TrajectoryTable(L.tilt_deg, L.launch_height_m, 0.0, Ball.from_config(cfg).k)
    cal_path = resolve_path(cfg.wheels.calibration_file)
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {"throws": []}
    if cal.get("tilt_deg") not in (None, L.tilt_deg):
        print(f"NOTE: saved calibration was at tilt {cal['tilt_deg']}, config says {L.tilt_deg}")
    last_pwm = 0
    print(__doc_console__)
    t0 = time.monotonic()
    while True:
        try:
            line = input("launcher> ").strip()
        except (EOFError, KeyboardInterrupt):
            line = "q"
        io.update(time.monotonic() - t0)
        for ev in io.events():
            print("  arduino:", ev)
        parts = line.split()
        if not parts:
            continue
        c, a = parts[0].lower(), parts[1:]
        try:
            if c == "w":
                left = int(a[0]); right = int(a[1]) if len(a) > 1 else int(round(left * cfg.wheels.balance_right))
                io.set_wheels(left, right); last_pwm = left
                print(f"  wheels -> {left}/{right}" + (f"  (model: {WheelMap.from_config(cfg).speed_for_pwm(left):.1f} m/s)"))
            elif c == "p":
                io.pan_to_deg(float(a[0])); print(f"  pan -> {float(a[0]):+.1f} deg ({geom.deg_to_steps(float(a[0]))} steps)")
            elif c == "z":
                io.zero_pan(); print("  pan zeroed here")
            elif c == "f":
                io.fire(); print(f"  fire at pwm {last_pwm}. Measure where it LANDS, then: r <meters>")
            elif c == "s":
                io.stop(); print("  stopped")
            elif c == "r":
                dist = float(a[0]); pwm = int(a[1]) if len(a) > 1 else last_pwm
                v = ground_table.speed_for_range(dist)
                if v is None:
                    print(f"  {dist} m is outside the model's range"); continue
                cal["throws"].append({"pwm": pwm, "range_m": dist, "speed_mps": round(v, 3)})
                print(f"  recorded: pwm {pwm} -> landed {dist} m -> exit speed {v:.2f} m/s")
            elif c == "show":
                for t in sorted(cal["throws"], key=lambda t: t["pwm"]):
                    print(f"  pwm {t['pwm']:3d}  landed {t['range_m']:5.2f} m  speed {t['speed_mps']:5.2f} m/s")
            elif c == "save":
                cal["tilt_deg"] = L.tilt_deg
                cal_path.parent.mkdir(parents=True, exist_ok=True)
                cal_path.write_text(json.dumps(cal, indent=2))
                print(f"  saved {len(cal['throws'])} throws to {cal_path}")
            elif c == "status":
                print(f"  pan {io.pan_deg:+.1f} deg (pos {io.pan_pos}, target {io.pan_target}), wheels {io.wheel_pwm}")
            elif c in ("q", "quit", "exit"):
                break
            else:
                print(__doc_console__)
        except (IndexError, ValueError):
            print("  bad arguments")
    io.close()


__doc_console__ = """Commands:
  w <pwm> [right]   set wheel PWM (0-255)          f             fire (feed servo)
  p <deg>           pan to angle (+ = right)        z             call current pan 0
  s                 stop everything                 status        show motor state
  r <meters> [pwm]  record where the last throw landed (on the ground) -> calibrates speed
  show / save       list / save recorded throws to calibration/wheels.json
  q                 quit (stops motors)
Wheel calibration: for pwm in ~5 values: 'w <pwm>', wait 2 s, 'f', measure landing distance, 'r <m>'. Repeat 2-3x each, then 'save'."""


def cmd_tune_color(cfg, args):
    src = CameraSource(cfg)
    cv2.namedWindow("mask")
    init = getattr(cfg.detector, "target_color", None)
    lo, hi = (list(init.lower), list(init.upper)) if init else ([35, 80, 80], [85, 255, 255])
    for i, n in enumerate("HSV"):
        cv2.createTrackbar(f"{n} low", "mask", lo[i], 179 if n == "H" else 255, lambda v: None)
        cv2.createTrackbar(f"{n} high", "mask", hi[i], 179 if n == "H" else 255, lambda v: None)
    print("Adjust until only the pinnie is white. Q to quit and print values.")
    while True:
        ok, frame, _ = src.read()
        if not ok:
            break
        lo = [cv2.getTrackbarPos(f"{n} low", "mask") for n in "HSV"]
        hi = [cv2.getTrackbarPos(f"{n} high", "mask") for n in "HSV"]
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(lo), np.array(hi))
        cv2.imshow(WINDOW, frame)
        cv2.imshow("mask", mask)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    src.close()
    cv2.destroyAllWindows()
    print(f"\nPut this in config.yaml under detector:\n  target_color:\n    lower: {lo}\n    upper: {hi}\n    min_fraction: 0.08")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m launcher", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="config file (default config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sim", help="simulated field + receiver + launcher")
    s.add_argument("--route", default="go", choices=[*ROUTES, "random"])
    s.add_argument("--trials", type=int, default=1)
    s.add_argument("--headless", action="store_true", help="no window, run as fast as possible")
    s.add_argument("--auto", action="store_true", help="auto-fire (always on when headless)")
    s.add_argument("--seed", type=int)
    s.add_argument("--max-time", type=float, default=12.0)
    s.add_argument("--detector", choices=["motion", "hog", "yolo"])

    r = sub.add_parser("run", help="real camera (+ Arduino)")
    r.add_argument("--no-arduino", action="store_true")
    r.add_argument("--video", help="replay a recorded video instead of the live camera")
    r.add_argument("--auto", action="store_true")
    r.add_argument("--detector", choices=["motion", "hog", "yolo"])

    t = sub.add_parser("track-test", help="criterion 1: track for N seconds, report direction")
    t.add_argument("--seconds", type=float, default=10.0)
    t.add_argument("--video")
    t.add_argument("--detector", choices=["motion", "hog", "yolo"])

    c = sub.add_parser("calibrate-field", help="click cones to calibrate pixels -> meters")
    c.add_argument("--image", help="use a saved photo instead of the live camera")

    k = sub.add_parser("console", help="manual motor control + wheel speed calibration")
    k.add_argument("--mock", action="store_true", help="no Arduino (practice)")

    sub.add_parser("tune-color", help="find HSV values for a pinnie color")

    args = p.parse_args(argv)
    cfg = load_config(args.config)
    {"sim": cmd_sim, "run": cmd_run, "track-test": cmd_track_test, "calibrate-field": cmd_calibrate_field,
     "console": cmd_console, "tune-color": cmd_tune_color}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
