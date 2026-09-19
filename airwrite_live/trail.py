"""Pen trail — the index fingertip's path drawn while the state is writing.

Display only: nothing here feeds the model. The trail follows the state the
user sees, so it inherits the model's decision lag (a few frames) and draws
exactly what the detector believes was written, which makes a missed pause
or a false stroke visible at a glance.

Points are kept in the unmirrored, normalised landmark coordinates and only
mirrored when drawn, like the skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

INDEX_TIP = 8
SMOOTHING = 0.5          # exponential smoothing of the tip; tames MediaPipe jitter
MIN_STEP = 0.002         # ignore moves below this (normalised units): jitter, not ink
MAX_POINTS = 20_000      # keep a long session bounded


@dataclass
class PenTrail:
    strokes: list[list[tuple[float, float]]] = field(default_factory=list)
    _pen_down: bool = False
    _tip: np.ndarray | None = None

    def update(self, state: str, xyz: np.ndarray | None) -> None:
        """Advance by one displayed frame.

        `state` is the pipeline state ("writing", "not_writing", "erasing",
        "warming_up"); `xyz` the tracked hand's landmarks or None.
        """
        if state == "erasing":
            self.clear()
            return
        if state != "writing" or xyz is None:
            # Pen up: the next writing frame starts a new stroke
            self._pen_down = False
            self._tip = None
            return

        raw = np.asarray(xyz[INDEX_TIP][:2], dtype=float)
        self._tip = raw if self._tip is None else (
            SMOOTHING * self._tip + (1 - SMOOTHING) * raw)
        point = (float(self._tip[0]), float(self._tip[1]))
        if not self._pen_down:
            self.strokes.append([point])
            self._pen_down = True
        else:
            last = self.strokes[-1][-1]
            if np.hypot(point[0] - last[0], point[1] - last[1]) >= MIN_STEP:
                self.strokes[-1].append(point)
        self._trim()

    def clear(self) -> None:
        self.strokes.clear()
        self._pen_down = False
        self._tip = None

    @property
    def n_points(self) -> int:
        return sum(len(s) for s in self.strokes)

    def _trim(self) -> None:
        while self.n_points > MAX_POINTS and len(self.strokes) > 1:
            self.strokes.pop(0)

    def draw(self, display: np.ndarray, mirrored: bool = True,
             colour=(40, 40, 230), thickness: int = 4) -> None:
        """Draw every stroke onto a BGR image in place."""
        h, w = display.shape[:2]
        for stroke in self.strokes:
            pts = np.array([((1.0 - x) if mirrored else x, y) for x, y in stroke])
            pts = np.round(pts * [w, h]).astype(np.int32)
            if len(pts) == 1:
                cv2.circle(display, tuple(pts[0]), thickness // 2 + 1, colour, -1, cv2.LINE_AA)
            else:
                cv2.polylines(display, [pts.reshape(-1, 1, 2)], False, colour,
                              thickness, cv2.LINE_AA)
