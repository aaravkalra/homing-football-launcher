from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    score: float
    ground: tuple[float, float] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def foot(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, float(y + h)


def _resize(frame, width):
    h, w = frame.shape[:2]
    if w <= width:
        return frame, 1.0
    s = width / w
    return cv2.resize(frame, (width, int(round(h * s))), interpolation=cv2.INTER_AREA), s


class MotionDetector:
    def __init__(self, c):
        self.width = c.process_width
        self.min_area = c.min_area_px
        self.lr = c.learning_rate
        self.c = c
        self.reset()
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 21))
        self.last_mask = None

    def reset(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=self.c.history, varThreshold=self.c.var_threshold,
                                                     detectShadows=True)
        self.frames = 0

    def detect(self, frame) -> list[Detection]:
        small, s = _resize(frame, self.width)
        self.frames += 1
        # first frames: learn the background fast (lr=-1 is opencv's auto rate),
        # then slow down so a standing runner doesn't get absorbed into the bg
        lr = -1 if self.frames < 15 else self.lr
        fg = self.bg.apply(small, learningRate=lr)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        self.last_mask = fg
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if h < 0.8 * w:
                continue
            dets.append(Detection((int(x / s), int(y / s), int(w / s), int(h / s)), float(area)))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets


class HOGDetector:
    def __init__(self, c):
        self.width = c.process_width
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame) -> list[Detection]:
        small, s = _resize(frame, self.width)
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        weights = np.asarray(weights).reshape(-1)
        idx = cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], weights.tolist(), 0.3, 0.4)
        dets = []
        for i in np.asarray(idx).reshape(-1):
            x, y, w, h = rects[i]
            dets.append(Detection((int(x / s), int(y / s), int(w / s), int(h / s)), float(weights[i])))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets


class YOLODetector:
    def __init__(self, c):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit("detector.type=yolo needs:  pip install ultralytics") from e
        self.model = YOLO(c.yolo_model)
        self.conf = c.yolo_conf
        self.width = c.process_width

    def detect(self, frame) -> list[Detection]:
        res = self.model(frame, classes=[0], conf=self.conf, imgsz=self.width, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            dets.append(Detection((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), float(conf)))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets


class ColorFilter:

    def __init__(self, c):
        self.lower = np.array(c.lower, dtype=np.uint8)
        self.upper = np.array(c.upper, dtype=np.uint8)
        self.min_fraction = getattr(c, "min_fraction", 0.08)

    def fraction(self, frame, det: Detection) -> float:
        x, y, w, h = det.bbox
        H, W = frame.shape[:2]
        x0, x1 = max(0, x), min(W, x + w)
        y0, y1 = max(0, y + int(0.15 * h)), min(H, y + int(0.6 * h))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        return float(np.count_nonzero(cv2.inRange(hsv, self.lower, self.upper))) / hsv[..., 0].size

    def __call__(self, frame, dets):
        keep = []
        for d in dets:
            f = self.fraction(frame, d)
            d.meta["color_fraction"] = f
            if f >= self.min_fraction:
                keep.append(d)
        return keep


class Detector:
    def __init__(self, c):
        kinds = {"motion": MotionDetector, "hog": HOGDetector, "yolo": YOLODetector}
        if c.type not in kinds:
            raise SystemExit(f"Unknown detector.type '{c.type}' (use {', '.join(kinds)})")
        self.impl = kinds[c.type](c)
        self.color = ColorFilter(c.target_color) if getattr(c, "target_color", None) else None

    def detect(self, frame) -> list[Detection]:
        dets = self.impl.detect(frame)
        return self.color(frame, dets) if self.color else dets

    def reset(self):
        if hasattr(self.impl, "reset"):
            self.impl.reset()
