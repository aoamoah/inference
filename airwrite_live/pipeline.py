"""Per-frame orchestration: capture -> landmarks -> features -> inference.

Holds the window buffer, the per-stage timings, and the composed output
state. Kept free of Qt so it can be driven from a test or an offline replay
as easily as from the UI — the parity test and any thesis measurement should
not have to open a window.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .clock import FeatureStream
from .features import expected_feature_order
from .gestures import EraserGesture
from .landmarks import HandLandmarker
from .models import LoadedModel
from .smoothing import LiveSmoother
from .spec import InferenceSpec, SpecError

WRITING, NOT_WRITING, ERASING, WARMUP = "writing", "not_writing", "erasing", "warming_up"

# After this long with no tracked hand the state is forced to not-writing.
# With no hand every input feature is zero, and what a model makes of that
# depends on how many such frames its corpus had: IPN models (28% no-hand,
# mostly not-writing) score it low, but WITA models (1% no-hand) and a corpus
# with a failed extraction score it as writing. A second is long enough to
# ride out a tracker dropout mid-stroke, which training labels as writing.
NO_HAND_GUARD_S = 1.0


@dataclass
class FrameResult:
    frame_index: int
    timestamp_s: float
    hand_detected: bool
    probability: float | None      # None while a window is still filling
    raw_decision: bool
    state: str
    eraser: bool
    landmarks: np.ndarray | None
    timings_ms: dict = field(default_factory=dict)
    ticks: int = 1                  # training-clock ticks this frame released
    handedness: str = ""
    clock_mode: str = ""
    camera_fps: float | None = None
    no_hand_guard: bool = False     # state forced to not-writing: hand gone too long

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())


class _Stopwatch:
    """Per-stage timing. The thesis reports these, so they are measured
    around exactly one stage each, never nested."""

    def __init__(self):
        self.timings: dict[str, float] = {}
        self._label = None
        self._t0 = 0.0

    def __call__(self, label: str):
        self._label = label
        return self

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.timings[self._label] = (time.perf_counter() - self._t0) * 1000.0


def check_feature_order(spec: InferenceSpec) -> None:
    """The names this app computes must be the names the models saw.

    The model check only compares widths; two different 76-column layouts
    would pass it and predict nonsense."""
    ours = expected_feature_order(pose=spec.flag("pose_features", True),
                                  motion=spec.flag("add_motion", True),
                                  pose_source=spec.pose_source)
    if ours != spec.feature_order:
        first = next((i for i, (a, b) in enumerate(zip(ours, spec.feature_order))
                      if a != b), min(len(ours), len(spec.feature_order)))
        raise SpecError(
            f"feature order differs from the spec at position {first}: this "
            f"app builds {ours[first:first + 3]}, the spec declares "
            f"{spec.feature_order[first:first + 3]} ({len(ours)} vs "
            f"{len(spec.feature_order)} features)")


class InferencePipeline:
    """Everything between a camera frame and a displayed state."""

    def __init__(self, model: LoadedModel, spec: InferenceSpec,
                 landmarker: HandLandmarker, aspect: float = 4 / 3,
                 smoothing: bool = True, eraser: bool = True,
                 no_hand_guard: bool = True):
        check_feature_order(spec)
        self.model = model
        self.spec = spec
        self.landmarker = landmarker
        # The aspect is re-read from every frame's shape (see process), so a
        # camera that delivers a different size than it was asked for is
        # still corrected with the size it actually produced
        self.features = FeatureStream(spec, aspect)
        self.smoother = self._smoother(model, smoothing)
        self.eraser = EraserGesture(enabled=eraser)
        self.buffer: deque[np.ndarray] = deque(maxlen=model.window or 1)
        self.frame_index = 0
        self._last = (None, False, WARMUP)
        self._t0 = time.perf_counter()
        self.no_hand_guard = no_hand_guard
        self._no_hand_since: float | None = None

    def _smoother(self, model: LoadedModel, smoothing: bool) -> LiveSmoother:
        cfg = self.spec.smoothing
        return LiveSmoother(
            threshold=model.threshold,
            band=float(cfg.get("band", 0.2)),
            min_on=int(cfg.get("min_on", 3)),
            # Measured to hurt the window models, whose overlapping windows
            # already smooth their output
            enabled=smoothing and not model.identity.is_recurrent,
        )

    @property
    def aspect(self) -> float:
        return self.features.aspect

    def swap_model(self, model: LoadedModel, smoothing: bool = True) -> None:
        """Switch models without restarting; the window buffer resets."""
        self.model = model
        self.buffer = deque(maxlen=model.window or 1)
        self.smoother = self._smoother(model, smoothing)
        self.features.reset()
        self.eraser.reset()
        self._last = (None, False, WARMUP)

    def process(self, bgr: np.ndarray) -> FrameResult:
        watch = _Stopwatch()
        now = time.perf_counter() - self._t0
        timestamp_ms = int(now * 1000)
        height, width = bgr.shape[:2]
        self.features.set_aspect(width / height)

        with watch("landmarks"):
            hand = self.landmarker.detect(bgr, timestamp_ms)

        # The clock may release no tick (camera faster than the training
        # rate), one, or several (camera slower). Each tick is a training
        # frame: the model scores every one, in order, and the smoother sees
        # them all; the display shows the newest.
        with watch("preprocess"):
            ticks = self.features.push(hand, timestamp_ms)

        with watch("inference"):
            for _tick_ms, vector in ticks:
                self.buffer.append(vector)
                probability = None
                if self.model.identity.is_recurrent:
                    if len(self.buffer) == self.buffer.maxlen:
                        probability = self.model.predict(np.stack(self.buffer))
                else:
                    probability = self.model.predict(vector)
                if probability is None:
                    self._last = (None, False, WARMUP)
                else:
                    smoothed = self.smoother.update(probability)
                    self._last = (probability, probability >= self.model.threshold,
                                  WRITING if smoothed else NOT_WRITING)

        xyz = hand.xyz if hand is not None else None
        eraser_active = self.eraser.update(xyz)
        probability, raw, state = self._last

        # The model's probability is kept (and logged) untouched; only the
        # displayed state is overridden, so the log still shows what the
        # model itself did with an empty input
        if hand is None:
            if self._no_hand_since is None:
                self._no_hand_since = now
        else:
            self._no_hand_since = None
        guarded = (self.no_hand_guard and self._no_hand_since is not None
                   and now - self._no_hand_since >= NO_HAND_GUARD_S
                   and state == WRITING)
        if guarded:
            state = NOT_WRITING
        if eraser_active:
            # The eraser takes precedence; a fist scores as not-writing
            # anyway, so this is precedence rather than conflict
            state = ERASING

        self.frame_index += 1
        return FrameResult(
            frame_index=self.frame_index,
            timestamp_s=now,
            hand_detected=hand is not None,
            probability=probability,
            raw_decision=bool(raw),
            state=state,
            eraser=eraser_active,
            landmarks=xyz,
            timings_ms=watch.timings,
            ticks=len(ticks),
            handedness=hand.handedness if hand is not None else "",
            clock_mode=self.features.clock.mode,
            camera_fps=self.features.clock.measured_fps,
            no_hand_guard=guarded,
        )

    @property
    def warmup_remaining(self) -> int:
        if not self.model.identity.is_recurrent:
            return 0
        return max(0, (self.buffer.maxlen or 0) - len(self.buffer))
