"""The training clock, reproduced live.

Spec v3 models were trained on sessions resampled to one frame rate (the
trainer's `src/data/timing.py`), so every window length and rolling window is
a fixed duration. A live camera does not run at that rate — MediaPipe alone
caps near 25 fps here — so its frames are held onto the same clock before any
feature is computed.

The rule is the trainer's, exactly: grid ticks every 1000/target_fps ms from
the first frame; each tick takes the latest frame at or before it (sample and
hold); tick timestamps are rounded to whole milliseconds. When frame k
arrives, every tick up to its timestamp can be finalised — ticks before it
hold frame k-1, a tick landing exactly on it takes frame k — so the output
lags the camera by at most one frame and never uses the future.

Also like the trainer, a stream already within 5% of the target is passed
through untouched rather than resampled, so a 30 fps webcam is not jittered
by a few milliseconds of clock noise. The trainer makes that decision once
per session, from the whole session's median interval, and so does this:
from the median of the first `decide_after` intervals, ignoring the very
first (camera start-up gaps of a second are common — P011/S043 opens with
1133 ms), and then it is locked. Frames before the decision pass through.
Re-deciding mid-stream would depart from the trainer: a variable-rate clip
that dips to 24 fps for a stretch is passed through in training, so it is
passed through here too. Restarting (or swapping model) decides afresh.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .features import HandObservation, StreamingFeatureExtractor
from .spec import InferenceSpec

TOLERANCE = 0.05          # the trainer's resample_session default


class FrameClock:
    """Frames in (at camera rate), ticks out (at the training rate)."""

    def __init__(self, target_fps: float | None, tolerance: float = TOLERANCE,
                 decide_after: int = 10, mode: str | None = None):
        """`mode` forces "resample" or "pass-through" from the first frame —
        for replaying a recorded session under the decision the trainer made
        for it. Left None, the live policy above decides."""
        self.target_fps = target_fps
        self.tolerance = tolerance
        self.decide_after = decide_after
        self.step_ms = 1000.0 / target_fps if target_fps else None
        self._forced = mode if target_fps else "pass-through"
        self._dts: list[float] = []
        self.reset()

    def reset(self) -> None:
        self._prev: tuple[int, Any] | None = None
        self._origin = 0.0
        self._next_j = 1
        self.mode = self._forced or "undecided"
        self._dts = []
        self._recent: deque[float] = deque(maxlen=30)

    @property
    def measured_fps(self) -> float | None:
        """Running camera rate over the last 30 intervals (display only)."""
        positive = [d for d in self._recent if d > 0]
        return 1000.0 / float(np.median(positive)) if positive else None

    def _decide(self) -> None:
        intervals = [d for d in self._dts[1:] if d > 0]   # first one is start-up
        if len(intervals) < self.decide_after:
            return
        fps = 1000.0 / float(np.median(intervals))
        off = abs(fps - self.target_fps) / self.target_fps
        self.mode = "pass-through" if off <= self.tolerance else "resample"

    def push(self, item: Any, ts_ms: int) -> list[tuple[int, Any]]:
        """Returns the (tick_ms, item) pairs finalised by this frame."""
        ts_ms = int(ts_ms)
        if self._prev is None:                  # tick 0 is the first frame
            self._prev = (ts_ms, item)
            self._origin, self._next_j = float(ts_ms), 1
            return [(ts_ms, item)]
        prev_ts, prev_item = self._prev
        if ts_ms <= prev_ts:                    # a clock that did not move
            ts_ms = prev_ts + 1
        self._recent.append(ts_ms - prev_ts)
        if self.mode == "undecided":
            self._dts.append(ts_ms - prev_ts)
            self._decide()
            if self.mode == "resample":
                # start the grid at the last frame passed through
                self._origin, self._next_j = float(prev_ts), 1
        self._prev = (ts_ms, item)

        if self.mode != "resample":
            return [(ts_ms, item)]
        ticks = []
        while True:
            g = self._origin + self._next_j * self.step_ms
            if g > ts_ms:
                break
            ticks.append((int(np.round(g)), item if g >= ts_ms else prev_item))
            self._next_j += 1
        return ticks


class FeatureStream:
    """Clock + feature extractor: camera frames in, model-ready ticks out.

    The one path from landmarks to feature vectors, shared by the live
    pipeline, the parity test and the smoke test — so what is tested is what
    runs."""

    def __init__(self, spec: InferenceSpec, aspect: float,
                 clock_mode: str | None = None):
        self.spec = spec
        self.clock = FrameClock(spec.target_fps, mode=clock_mode)
        self.extractor = StreamingFeatureExtractor(
            aspect=aspect,
            pose=spec.flag("pose_features", True),
            motion=spec.flag("add_motion", True),
            normalize=spec.normalize,
            pose_source=spec.pose_source,
            mirror_left_hands=spec.mirror_left_hands,
        )

    @property
    def aspect(self) -> float:
        return self.extractor.aspect

    def set_aspect(self, aspect: float) -> None:
        """A resolution change invalidates the motion history."""
        if abs(aspect - self.extractor.aspect) > 1e-9:
            self.extractor.aspect = aspect
            self.reset()

    def reset(self) -> None:
        self.clock.reset()
        self.extractor.reset()

    def push(self, hand: HandObservation | None, ts_ms: int
             ) -> list[tuple[int, np.ndarray]]:
        return [(tick_ms, self.extractor.push(held, tick_ms / 1000.0))
                for tick_ms, held in self.clock.push(hand, ts_ms)]
