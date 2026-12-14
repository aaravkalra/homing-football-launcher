from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class FieldModel:
    def __init__(self, H: np.ndarray, ref_img_pt=None, ref_ground_pt=None):
        self.H = np.asarray(H, dtype=float)
        self.Hinv = np.linalg.inv(self.H)
        self._w_img = 1.0
        self._w_gnd = 1.0
        # homography can flip the plane behind the camera. remember the sign of a
        # known good point so image_to_ground can reject the other side
        if ref_img_pt is not None:
            self._w_img = np.sign(self.H @ [*ref_img_pt, 1.0])[2]
        if ref_ground_pt is not None:
            self._w_gnd = np.sign(self.Hinv @ [*ref_ground_pt, 1.0])[2]
        self.ref_img_pt, self.ref_ground_pt = ref_img_pt, ref_ground_pt
        self.rms_error_m: float | None = None

    @classmethod
    def from_correspondences(cls, img_pts, ground_pts) -> "FieldModel":
        img = np.asarray(img_pts, dtype=np.float64)
        gnd = np.asarray(ground_pts, dtype=np.float64)
        if len(img) < 4:
            raise ValueError("Need at least 4 points")
        H, _ = cv2.findHomography(img, gnd, 0)
        if H is None:
            raise ValueError("Homography failed — are 3 of the points in a straight line?")
        model = cls(H, tuple(img[0]), tuple(gnd[0]))
        errs = [np.linalg.norm(np.array(model.image_to_ground(p, check=False)) - g) for p, g in zip(img, gnd)]
        model.rms_error_m = float(np.sqrt(np.mean(np.square(errs))))
        return model

    def image_to_ground(self, uv, check: bool = True):
        p = self.H @ np.array([uv[0], uv[1], 1.0])
        if abs(p[2]) < 1e-12 or (check and np.sign(p[2]) != self._w_img):
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def ground_to_image(self, xy, check: bool = True):
        p = self.Hinv @ np.array([xy[0], xy[1], 1.0])
        if abs(p[2]) < 1e-12 or (check and np.sign(p[2]) != self._w_gnd):
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def save(self, path: str | Path, **extra) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "H": self.H.tolist(),
            "ref_img_pt": list(self.ref_img_pt) if self.ref_img_pt is not None else None,
            "ref_ground_pt": list(self.ref_ground_pt) if self.ref_ground_pt is not None else None,
            "rms_error_m": self.rms_error_m,
            **extra,
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "FieldModel":
        data = json.loads(Path(path).read_text())
        m = cls(np.array(data["H"]), data.get("ref_img_pt"), data.get("ref_ground_pt"))
        m.rms_error_m = data.get("rms_error_m")
        return m
