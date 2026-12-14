from __future__ import annotations

import math

import cv2
import numpy as np

YELLOW, RED, GREEN, CYAN, GRAY, WHITE = (0, 220, 255), (40, 40, 255), (80, 220, 80), (255, 220, 0), (170, 170, 170), (255, 255, 255)
STATE_COLORS = {"IDLE": GRAY, "TRACKING": GREEN, "ARMED": YELLOW, "FIRING": RED, "COOLDOWN": CYAN, "E-STOP": RED}

HELP = "SPACE fire  A auto  E e-stop  R reset  Z zero pan  B relearn bg  P pause  Q quit"


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _ring(img, field, center, radius, color, thick=2):
    pts = []
    for a in np.linspace(0, 2 * math.pi, 32):
        q = field.ground_to_image((center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)))
        if q is None:
            return
        pts.append(_pt(q))
    cv2.polylines(img, [np.array(pts, np.int32)], True, color, thick, cv2.LINE_AA)


def draw(frame, field, dets, track, ctrl, fps: float, extra: list[str] = ()):
    img = frame
    for d in dets:
        x, y, w, h = d.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), GRAY, 1)

    if track is not None:
        col = YELLOW if track.confirmed else GRAY
        if track.bbox:
            x, y, w, h = track.bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        trail = [field.ground_to_image((hx, hy)) for _, hx, hy in track.history]
        trail = [_pt(q) for q in trail if q is not None]
        if len(trail) > 1:
            cv2.polylines(img, [np.array(trail, np.int32)], False, col, 2, cv2.LINE_AA)
        a = field.ground_to_image(track.pos)
        b = field.ground_to_image(track.pos + track.vel)
        if a and b:
            cv2.arrowedLine(img, _pt(a), _pt(b), CYAN, 2, cv2.LINE_AA, tipLength=0.25)

    sol = ctrl.solution
    if sol is not None and track is not None:
        col = RED if sol.valid else GRAY
        _ring(img, field, sol.catch_xy, 0.75, col)
        c = field.ground_to_image(sol.catch_xy)
        if c:
            cv2.drawMarker(img, _pt(c), col, cv2.MARKER_CROSS, 22, 2)

    _hud(img, track, ctrl, fps, extra)
    mm = minimap(ctrl, track, size=min(300, img.shape[0] // 2))
    h, w = mm.shape[:2]
    img[-h - 10:-10, -w - 10:-10] = mm
    return img


def _hud(img, track, ctrl, fps, extra):
    lines = [(f"{ctrl.state.value}", STATE_COLORS.get(ctrl.state.value, WHITE))]
    lines.append((f"{fps:4.1f} fps   auto-fire {'ON' if ctrl.auto_fire else 'off'}", WHITE))
    if track is not None:
        lines.append((f"runner #{track.id}  ({track.pos[0]:+.1f}, {track.pos[1]:.1f}) m  "
                      f"{track.speed:.1f} m/s  {track.direction}", YELLOW if track.confirmed else GRAY))
    else:
        lines.append(("no runner", GRAY))
    sol = ctrl.solution
    if sol is not None:
        if sol.valid:
            lines.append((f"catch {sol.range_m:.1f} m  pan {sol.pan_deg:+.1f}  "
                          f"{sol.speed_mps:.1f} m/s  pwm {sol.pwm}  flight {sol.flight_s:.2f}s", RED))
        else:
            lines.append((f"no throw: {sol.reason}", GRAY))
    io = ctrl.io
    wr = "ready" if ctrl.wheels_ready() else "spinning up" if ctrl.wheel_target > 0 else "off"
    lines.append((f"pan {io.pan_deg:+.1f} deg   wheels {io.wheel_pwm[0]}/{io.wheel_pwm[1]} ({wr})", WHITE))
    if ctrl.message:
        lines.append((ctrl.message, CYAN))
    lines += [(e, WHITE) for e in extra]
    lines.append((HELP, GRAY))

    pad, lh = 8, 22
    box_h = pad * 2 + lh * len(lines)
    box_w = 620
    roi = img[0:box_h, 0:box_w]
    roi[:] = (roi * 0.45).astype(np.uint8)
    for i, (text, col) in enumerate(lines):
        scale = 0.7 if i == 0 else 0.5
        cv2.putText(img, text, (pad, pad + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, col,
                    2 if i == 0 else 1, cv2.LINE_AA)


def minimap(ctrl, track, size=280, max_range=25.0):
    img = np.full((size, size, 3), 30, np.uint8)
    s = (size - 30) / max_range
    ox, oy = size // 2, size - 12

    def P(x, y):
        return int(ox + x * s), int(oy - y * s)

    for r in (5, 10, 15, 20, 25):
        cv2.ellipse(img, (ox, oy), (int(r * s), int(r * s)), 0, 180, 360, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(img, f"{r}", P(0.3, r + 0.2), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (110, 110, 110), 1)
    lim = math.radians(ctrl.L.pan_limit_deg)
    for sgn in (-1, 1):
        cv2.line(img, (ox, oy), P(sgn * max_range * math.sin(lim), max_range * math.cos(lim)), (90, 90, 90), 1)
    pa = math.radians(ctrl.io.pan_deg)
    cv2.line(img, (ox, oy), P(30 * math.sin(pa), 30 * math.cos(pa)), GREEN, 1, cv2.LINE_AA)
    if track is not None:
        pts = np.array([P(x, y) for _, x, y in track.history], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, YELLOW, 1, cv2.LINE_AA)
        cv2.circle(img, P(*track.pos), 4, YELLOW, -1)
        cv2.line(img, P(*track.pos), P(*(track.pos + track.vel)), CYAN, 1, cv2.LINE_AA)
    sol = ctrl.solution
    if sol is not None and track is not None:
        cv2.drawMarker(img, P(*sol.catch_xy), RED if sol.valid else GRAY, cv2.MARKER_TILTED_CROSS, 10, 2)
    cv2.circle(img, (ox, oy), 5, WHITE, -1)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (120, 120, 120), 1)
    return img
