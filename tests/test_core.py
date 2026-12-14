import math
import random

import numpy as np
import pytest

from launcher.ballistics import G, TrajectoryTable
from launcher.config import load_config
from launcher.controller import LauncherController, State
from launcher.hardware import MockLauncher, PanGeometry
from launcher.planner import Planner, WheelMap
from launcher.sim import SimCamera
from launcher.tracking import KalmanCV, Tracker, direction_label
from launcher.detectors import Detection


@pytest.fixture
def cfg():
    return load_config()


def test_no_drag_matches_textbook():
    tilt, h0, ht = 30.0, 0.9, 0.9
    table = TrajectoryTable(tilt, h0, ht, k=0.0)
    v = 12.0
    expected = v * v * math.sin(math.radians(2 * tilt)) / G
    assert table.range_for_speed(v) == pytest.approx(expected, rel=0.01)
    assert table.speed_for_range(expected) == pytest.approx(v, rel=0.01)


def test_drag_shortens_throws():
    a = TrajectoryTable(25, 0.9, 1.3, k=0.0)
    b = TrajectoryTable(25, 0.9, 1.3, k=0.02)
    assert b.range_for_speed(15) < a.range_for_speed(15)


def test_homography_roundtrip_and_horizon(cfg):
    cam = SimCamera(1280, 720, [0.3, -0.1, 1.4], 8.0, 70.0)
    field = cam.field_model(cfg.field.calibration_points)
    assert field.rms_error_m < 1e-6
    for g in [(0, 5), (-3, 12), (4, 20)]:
        uv, _ = cam.project(np.array([[*g, 0.0]]))
        x, y = field.image_to_ground(uv[0])
        assert (x, y) == pytest.approx(g, abs=1e-6)
    sky = (640, 10)
    g = field.image_to_ground(sky)
    assert g is None or g[1] < 0 or g[1] > 1000


def test_kalman_learns_velocity():
    rng = np.random.default_rng(0)
    kf = KalmanCV((0, 5), 0.0, accel_noise=4.0, pos_std=0.2)
    for i in range(1, 60):
        t = i / 30
        z = np.array([2.0 * t, 5 + 3.0 * t]) + rng.normal(0, 0.15, 2)
        kf.predict(t)
        kf.update(z, 0.15)
    assert kf.vel == pytest.approx([2.0, 3.0], abs=0.4)


def test_direction_labels():
    assert direction_label((0, 3), 0.5) == "AWAY"
    assert direction_label((3, 0), 0.5) == "RIGHT"
    assert direction_label((-3, 0), 0.5) == "LEFT"
    assert direction_label((0, -3), 0.5) == "TOWARD"
    assert direction_label((2, 2), 0.5) == "AWAY-RIGHT"
    assert direction_label((0.1, 0.1), 0.5) == "STILL"


def test_tracker_ignores_far_jump(cfg):
    tr = Tracker(cfg.tracker)
    for i in range(10):
        d = Detection((0, 0, 10, 30), 1.0, ground=(0.0, 8.0 + 0.1 * i))
        s = tr.update(i / 30, [d])
    far = Detection((0, 0, 10, 30), 5.0, ground=(8.0, 20.0))
    s = tr.update(10 / 30, [far])
    assert s.missed == 1 and s.pos[1] < 10


def test_planner_hits_moving_runner(cfg):
    pl = Planner(cfg)
    pos, vel = np.array([-3.0, 8.0]), np.array([3.0, 1.0])
    sol = pl.solve(pos, vel, t_state=0.0, t_release=0.4)
    assert sol.valid, sol.reason
    runner_at_catch = pos + vel * sol.t_catch
    assert runner_at_catch == pytest.approx(sol.catch_xy, abs=0.05)
    assert math.hypot(*sol.catch_xy) == pytest.approx(sol.range_m, abs=0.05)
    assert sol.pan_deg == pytest.approx(math.degrees(math.atan2(*sol.catch_xy)), abs=0.01)


def test_planner_refuses_outside_pan(cfg):
    sol = Planner(cfg).solve([10.0, 3.0], [0, 0], 0, 0)
    assert not sol.valid


def test_wheel_map_monotonic():
    wm = WheelMap([(5, 50), (9, 80), (8.5, 80), (14, 120)])
    assert wm.pwm_for_speed(0) == 0
    assert wm.pwm_for_speed(9) <= wm.pwm_for_speed(12) <= 120
    assert wm.pwm_for_speed(20) is None


def test_controller_fires_only_when_ready(cfg):
    released = []
    io = MockLauncher(PanGeometry(cfg.launcher), 0.25, on_release=lambda *a: released.append(a),
                      spinup_s=cfg.wheels.spinup_s)
    ctrl = LauncherController(cfg, io, Planner(cfg))
    tr = Tracker(cfg.tracker)
    t = 0.0
    for i in range(200):
        t = i / 30
        s = tr.update(t, [Detection((0, 0, 10, 30), 1, ground=(2.0, 10.0))])
        if i == 20:
            ctrl.request_fire()
        ctrl.step(t + 0.1, s)
        if ctrl.state == State.FIRING:
            assert ctrl.wheels_ready() and ctrl.pan_error_deg() <= cfg.launcher.pan_tolerance_deg
    assert len(ctrl.throws) == 1 and len(released) == 1
    assert released[0][1] == pytest.approx(math.degrees(math.atan2(2, 10)), abs=1.0)


def test_estop_blocks_fire(cfg):
    io = MockLauncher(PanGeometry(cfg.launcher), 0.25)
    ctrl = LauncherController(cfg, io, Planner(cfg))
    tr = Tracker(cfg.tracker)
    ctrl.estop()
    for i in range(120):
        s = tr.update(i / 30, [Detection((0, 0, 10, 30), 1, ground=(0.0, 10.0))])
        ctrl.request_fire()
        ctrl.step(i / 30, s)
    assert ctrl.state == State.ESTOP and not ctrl.throws and io.wheel_cmd == (0, 0)
