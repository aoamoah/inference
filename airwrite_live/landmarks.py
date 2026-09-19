"""MediaPipe hand landmarks, matching the collector exactly.

The models were trained on landmarks produced by the collector's extractor,
so this file reproduces its two consequential choices:

- **VIDEO mode with strictly increasing timestamps.** MediaPipe raises on a
  repeated timestamp, and VIDEO mode carries inter-frame tracking that
  recovers hands a single-image pass would miss.
- **Hand selection.** Verified empirically on this project's unmirrored
  recordings: the Tasks HandLandmarker labels the physical right hand
  "Right", so the mapping is identity and the legacy mirrored-image caveat
  in the MediaPipe docs does not apply. Do not "fix" this.

A known and unfixable difference from training: the collector extracts
offline from a file, where every frame is available and tracking is
continuous. A live app drops frames under load, so its detection rate is
*lower* than training's — and because P(writing | no hand) was 0.03 in
training against 0.38 with a hand, a dropped frame reads as strong evidence
of not-writing. `DetectionStats` exposes the live rate so this is visible
rather than silently degrading predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .features import HandObservation

VISION = mp.tasks.vision
# The app's own models/ folder first, so a copy of the app runs on another
# computer; the collector's copy next door otherwise
_APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = next(
    (p for p in (_APP_ROOT / "models" / "hand_landmarker.task",
                 _APP_ROOT.parent / "data_collector" / "models" / "hand_landmarker.task")
     if p.exists()),
    _APP_ROOT / "models" / "hand_landmarker.task")


def expected_label(target_hand: str) -> str:
    return "Right" if target_hand.lower() == "right" else "Left"


def select_hand_index(hand_landmarks, handedness, target_hand: str):
    """Pick the tracked hand: (index, score, label) or None.

    Mirrors the collector's `select_hand_index` exactly — the models were
    trained on whichever hand it kept."""
    if not hand_landmarks:
        return None
    candidates = [
        (i, h[0].score if h else 0.0, h[0].category_name if h else None)
        for i, h in enumerate(handedness[:len(hand_landmarks)])
    ]
    if target_hand.lower() != "either":
        label = expected_label(target_hand)
        candidates = [c for c in candidates if c[2] == label]
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[1])


@dataclass
class DetectionStats:
    frames: int = 0
    detected: int = 0
    dropped_timestamps: int = 0

    @property
    def rate(self) -> float:
        return self.detected / self.frames if self.frames else 0.0

    def warning(self) -> str | None:
        """Training saw 88% detection; well below that, scores are suspect."""
        if self.frames < 60:
            return None
        if self.rate < 0.70:
            return (f"hand detected in only {100 * self.rate:.0f}% of frames "
                    "(training saw 88%). A missing hand reads as strong "
                    "evidence of not-writing, so predictions are unreliable "
                    "— check lighting, framing and camera load.")
        return None


@dataclass
class HandLandmarker:
    """Per-frame landmark extraction with the collector's settings."""

    target_hand: str = "right"
    model_path: Path = field(default_factory=lambda: DEFAULT_MODEL)
    min_confidence: float = 0.5
    stats: DetectionStats = field(default_factory=DetectionStats)
    _landmarker: object = field(default=None, init=False)
    _last_ts_ms: int = field(default=-1, init=False)

    def __enter__(self):
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"hand_landmarker.task not found at {self.model_path}. "
                "Copy the collector's data_collector/models/hand_landmarker.task "
                "into this app's models/ folder — the models were "
                "trained on this exact landmarker, so another detector's "
                "output is meaningless to them."
            )
        options = VISION.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)),
            running_mode=VISION.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self.min_confidence,
            min_hand_presence_confidence=self.min_confidence,
            min_tracking_confidence=self.min_confidence,
        )
        self._landmarker = VISION.HandLandmarker.create_from_options(options)
        return self

    def __exit__(self, *exc):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, bgr: np.ndarray, timestamp_ms: int) -> HandObservation | None:
        """The tracked hand in this frame, or None.

        `bgr` must be the UNMIRRORED camera frame — handedness was verified
        against unmirrored data. Mirror only for display.
        """
        self.stats.frames += 1
        if timestamp_ms <= self._last_ts_ms:
            # MediaPipe raises on non-increasing timestamps; treat it as a
            # missed frame rather than crashing the live view
            self.stats.dropped_timestamps += 1
            return None
        self._last_ts_ms = timestamp_ms

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        picked = select_hand_index(result.hand_landmarks, result.handedness,
                                   self.target_hand) if result else None
        if not picked or picked[1] < self.min_confidence:
            return None

        index, score, label = picked
        self.stats.detected += 1
        as_array = lambda pts: np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)
        world = (as_array(result.hand_world_landmarks[index])
                 if index < len(result.hand_world_landmarks) else None)
        return HandObservation(xyz=as_array(result.hand_landmarks[index]),
                               world=world, handedness=label or "",
                               score=float(score))
