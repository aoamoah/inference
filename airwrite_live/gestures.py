"""Fist / eraser gesture — a pose rule, not a model.

Operates on the same landmarks the classifier already consumed, so it costs
nothing extra. Raw MediaPipe coordinates are fine: the rule compares
relative distances, so wrist normalisation is irrelevant to it.

A frame is a fist candidate when all four fingers are curled in past their
middle joint. The thumb is deliberately ignored — thumb placement in a fist
varies too much between people to be a reliable signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))   # (tip, PIP)
ENTER_FRAMES = 5
LEAVE_FRAMES = 3


def is_fist(xyz: np.ndarray | None) -> bool:
    if xyz is None:
        return False
    wrist = xyz[WRIST]
    return all(
        np.linalg.norm(xyz[tip] - wrist) < np.linalg.norm(xyz[pip] - wrist)
        for tip, pip in FINGERS
    )


@dataclass
class EraserGesture:
    """Debounced fist detection.

    Without debouncing the state flickers through the transition into and
    out of a fist, which is far more distracting than a few frames of lag.
    """

    enabled: bool = True
    enter_frames: int = ENTER_FRAMES
    leave_frames: int = LEAVE_FRAMES
    active: bool = False
    _streak: int = 0

    def reset(self) -> None:
        self.active = False
        self._streak = 0

    def update(self, xyz: np.ndarray | None) -> bool:
        if not self.enabled:
            self.active = False
            return False
        candidate = is_fist(xyz)
        if candidate == (self._streak > 0):
            self._streak += 1 if candidate else -1
        else:
            self._streak = 1 if candidate else -1

        if not self.active and candidate and self._streak >= self.enter_frames:
            self.active = True
        elif self.active and not candidate and -self._streak >= self.leave_frames:
            self.active = False
        return self.active
