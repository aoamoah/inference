"""CSV session log — the thesis output of this app.

Every row carries the model's full provenance, because a latency or accuracy
number that cannot be attributed to a specific corpus, architecture and
window is not usable in a comparison table.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

COLUMNS = [
    "wall_clock", "frame_index", "session_time_s",
    "corpus", "model", "window", "threshold", "smoothing",
    "hand_detected", "p_writing", "raw_decision", "state", "eraser",
    "ms_landmarks", "ms_preprocess", "ms_inference", "ms_total",
    # the training clock: ticks released by this frame, how the camera rate
    # was handled, and the hand label that decides mirroring
    "ticks", "clock_mode", "camera_fps", "handedness",
    # 1 where the no-hand guard overrode a writing state
    "no_hand_guard",
]


@dataclass
class SessionLog:
    path: Path
    _file: object = None
    _writer: object = None
    rows: int = 0

    @classmethod
    def create(cls, directory: str | Path) -> "SessionLog":
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return cls(path=directory / f"session_{stamp}.csv")

    def open(self) -> "SessionLog":
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        return self

    def write(self, result, model, smoothing_on: bool) -> None:
        if self._writer is None:
            return
        t = result.timings_ms
        self._writer.writerow([
            datetime.now().isoformat(timespec="milliseconds"),
            result.frame_index, round(result.timestamp_s, 4),
            model.identity.corpus, model.identity.architecture,
            model.identity.window or "", round(model.threshold, 4),
            int(smoothing_on),
            int(result.hand_detected),
            "" if result.probability is None else round(result.probability, 6),
            int(result.raw_decision), result.state, int(result.eraser),
            round(t.get("landmarks", 0), 3), round(t.get("preprocess", 0), 3),
            round(t.get("inference", 0), 3), round(result.total_ms, 3),
            result.ticks, result.clock_mode,
            "" if result.camera_fps is None else round(result.camera_fps, 2),
            result.handedness, int(getattr(result, "no_hand_guard", False)),
        ])
        self.rows += 1

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = self._writer = None
