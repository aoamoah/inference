"""The inference contract: rebuild the training feature vector, exactly.

This is the highest-risk module in the app. Every other bug announces
itself; a mismatch here produces a correctly-shaped vector of wrong numbers,
the model returns a confident probability, and nothing anywhere reports an
error. `tests/test_feature_parity.py` checks this file against the trainer's
own `preprocess()` on real session data, and that test is the only reason to
trust anything this app displays.

The pipeline, in the order the spec mandates:

0. **Fixed frame rate** (spec v3) — frames are held onto the training clock
   before any of this runs; see `clock.py`.
1. **Aspect correction** — x is a fraction of frame *width*, y of frame
   *height*, so on a non-square frame the axes carry different scales.
   Multiply x by width/height to put both in image-height units.
2. **Elapsed time** — every speed is per second, from the real inter-frame
   interval, so the model behaves the same at 30 and 60 fps.
3. **Motion features** — fingertip and wrist speed in hand-widths per
   second, plus rolling means and standard deviations. Computed on
   aspect-corrected but *un*-normalised coordinates, because wrist
   normalisation is about to delete exactly the translation they measure.
4. **Wrist normalisation** of the pose block — the image landmarks, or the
   world landmarks when the spec's `pose_source` is `world`.
5. **Canonical hand** (spec v3) — a pose MediaPipe labels Left has its x
   negated after normalisation, so it takes right-hand form. Speeds are
   unchanged by a mirror and are never touched.

## Rolling windows

Training has used **trailing** windows since `causal_motion` became the
default: the mean at frame t spans t-30..t, which a live app can compute.
`Windowing.TRAILING` is that, and is what the live pipeline runs.
`Windowing.CENTRED` (t-15..t+15, needs the future) only reproduces older
runs trained with `causal_motion: false`; `compare_windowing()` measures how
far apart the two are.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# Must match src/data/preprocess.py in the trainer.
MOTION_MEAN_WINDOWS = (5, 15, 31)
MOTION_SD_WINDOWS = (15, 31)
DT_MIN_S, DT_MAX_S = 0.005, 0.200
DEFAULT_DT_S = 1.0 / 30.0

WRIST, INDEX_TIP, MIDDLE_MCP = 0, 8, 9
N_LANDMARKS = 21


class Windowing(enum.Enum):
    CENTRED = "centred"      # older runs only; needs future frames
    TRAILING = "trailing"    # causal; what training and the live app use


@dataclass(frozen=True)
class HandObservation:
    """One frame's tracked hand, as the collector records it.

    `xyz` is [21, 3] image landmarks (x, y as fractions of width, height),
    `world` [21, 3] MediaPipe world landmarks in metres, `handedness`
    MediaPipe's "Left"/"Right" label for this hand."""

    xyz: np.ndarray
    world: np.ndarray | None = None
    handedness: str = ""
    score: float = 0.0


def landmark_columns() -> list[str]:
    return [f"l{i}_{a}" for i in range(N_LANDMARKS) for a in ("x", "y", "z")]


def world_columns() -> list[str]:
    return [f"wl{i}_{a}" for i in range(N_LANDMARKS) for a in ("x", "y", "z")]


def motion_columns() -> list[str]:
    cols = []
    for label in ("tip", "wrist"):
        cols.append(f"mot_{label}_speed")
        cols += [f"mot_{label}_speed_m{w}" for w in MOTION_MEAN_WINDOWS]
        cols += [f"mot_{label}_speed_sd{w}" for w in MOTION_SD_WINDOWS]
    return cols


def expected_feature_order(pose: bool = True, motion: bool = True,
                           pose_source: str = "image") -> list[str]:
    cols = ["hand_detected"]
    if pose:
        cols += world_columns() if pose_source == "world" else landmark_columns()
    if motion:
        cols += motion_columns()
    return cols


# ---------------------------------------------------------------------------
# Individual stages, written so the batch and streaming paths share them
# ---------------------------------------------------------------------------


def apply_aspect(xyz: np.ndarray, detected: np.ndarray, aspect: float) -> np.ndarray:
    """Scale x into image-height units. Undetected rows are zero sentinels."""
    out = xyz.copy()
    out[detected, :, 0] *= aspect
    return out


def clamp_dt(dt: np.ndarray, fallback: float = DEFAULT_DT_S) -> np.ndarray:
    """Repair implausible frame intervals rather than dividing by them.

    A dropped frame or a clock glitch produces a dt of zero or of seconds;
    either turns a speed into an infinity that poisons every rolling
    statistic downstream.
    """
    dt = np.asarray(dt, dtype=np.float64).copy()
    bad = ~np.isfinite(dt) | (dt < DT_MIN_S) | (dt > DT_MAX_S)
    if bad.all():
        dt[:] = fallback
    elif bad.any():
        dt[bad] = float(np.median(dt[~bad]))
    return np.clip(dt, DT_MIN_S, DT_MAX_S)


def hand_scale(xyz: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Wrist to middle-finger MCP: one hand width, in frame units.

    Dividing by this is what makes the speeds independent of how close the
    hand is to the camera.
    """
    scale = np.linalg.norm(
        xyz[:, MIDDLE_MCP, :2] - xyz[:, WRIST, :2], axis=1)
    valid = detected & (scale > 1e-6)
    if valid.any():
        return np.where(valid, scale, float(np.median(scale[valid])))
    return np.ones_like(scale)


def point_speed(xyz: np.ndarray, index: int, scale: np.ndarray,
                dt: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Speed of one landmark in hand-widths per second.

    Each frame's position is divided by *its own* frame's scale before
    differencing — this matches the trainer, which normalises the position
    series and then differences it, not the other way round. An undetected
    frame breaks the difference rather than spanning it: both the gap frame
    and the frame after it yield zero.
    """
    pts = xyz[:, index, :2] / scale[:, None]
    pts = np.where(detected[:, None], pts, np.nan)
    diff = np.diff(pts, axis=0, prepend=np.full((1, 2), np.nan))
    step = np.sqrt((diff ** 2).sum(axis=1))
    speed = step / dt
    return np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)


def _rolling(values: np.ndarray, window: int, mode: Windowing,
             statistic: str, min_periods: int) -> np.ndarray:
    """Rolling mean/std matching pandas' semantics for the trainer's calls."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if mode is Windowing.CENTRED:
            half = window // 2
            lo, hi = max(0, i - half), min(n, i + half + 1)
        else:
            lo, hi = max(0, i - window + 1), i + 1
        chunk = values[lo:hi]
        if len(chunk) < min_periods:
            out[i] = 0.0
        elif statistic == "mean":
            out[i] = chunk.mean()
        else:
            out[i] = chunk.std(ddof=1) if len(chunk) > 1 else 0.0
    return out


def motion_features(xyz: np.ndarray, detected: np.ndarray, dt: np.ndarray,
                    mode: Windowing = Windowing.CENTRED) -> np.ndarray:
    """The 12 motion columns, in the trainer's column order."""
    scale = hand_scale(xyz, detected)
    blocks = []
    for index in (INDEX_TIP, WRIST):
        speed = point_speed(xyz, index, scale, dt, detected)
        blocks.append(speed)
        for w in MOTION_MEAN_WINDOWS:
            blocks.append(_rolling(speed, w, mode, "mean", min_periods=1))
        for w in MOTION_SD_WINDOWS:
            blocks.append(_rolling(speed, w, mode, "std", min_periods=2))
    return np.stack(blocks, axis=1)


def wrist_normalise(xyz: np.ndarray) -> np.ndarray:
    """Subtract the wrist, divide by hand span. All-zero rows stay zero."""
    out = xyz - xyz[:, WRIST:WRIST + 1, :]
    span = np.sqrt((out ** 2).sum(axis=2)).max(axis=1)
    span = np.where(span == 0, 1.0, span)
    return out / span[:, None, None]


def mirror_pose(block: np.ndarray, left: np.ndarray, *, wrist_relative: bool,
                width: float = 1.0) -> np.ndarray:
    """Mirror Left-labelled poses into right-hand form, as the trainer does.

    Wrist-relative poses are mirrored about the wrist (x -> -x); absolute
    image poses (normalize: none) about the frame's centre line, x -> width - x
    in image-height units."""
    out = block.copy()
    if wrist_relative:
        out[left, :, 0] = -out[left, :, 0]
    else:
        out[left, :, 0] = width - out[left, :, 0]
    return out


# ---------------------------------------------------------------------------
# Batch path — used by the parity test and any offline replay
# ---------------------------------------------------------------------------


def extract_batch(xyz: np.ndarray, detected: np.ndarray, dt: np.ndarray,
                  aspect: float, *, mode: Windowing = Windowing.TRAILING,
                  pose: bool = True, motion: bool = True,
                  normalize: str = "wrist", pose_source: str = "image",
                  world: np.ndarray | None = None,
                  left: np.ndarray | None = None) -> np.ndarray:
    """Feature matrix [n_frames, n_features] for one continuous session.

    `xyz` is [n_frames, 21, 3] raw MediaPipe coordinates, `detected` a
    boolean per frame, `dt` seconds since the previous frame.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    detected = np.asarray(detected, dtype=bool)
    dt = clamp_dt(dt)

    corrected = apply_aspect(xyz, detected, aspect)
    motion_block = (motion_features(corrected, detected, dt, mode)
                    if motion else None)

    source = (np.nan_to_num(np.asarray(world, dtype=np.float64))
              if pose_source == "world" else corrected)
    pose_block = wrist_normalise(source) if normalize == "wrist" else source
    if left is not None:
        pose_block = mirror_pose(
            pose_block, np.asarray(left, dtype=bool) & detected,
            wrist_relative=(normalize == "wrist" or pose_source == "world"),
            width=aspect)
    pose_block = np.where(detected[:, None, None], pose_block, 0.0)

    columns = [detected.astype(np.float64)[:, None]]
    if pose:
        columns.append(pose_block.reshape(len(xyz), -1))
    if motion_block is not None:
        columns.append(motion_block)
    return np.concatenate(columns, axis=1).astype(np.float32)


def compare_windowing(xyz, detected, dt, aspect) -> dict:
    """Quantify what causality costs on the motion features.

    Training used centred windows; a live app cannot. Rather than assume the
    difference is negligible, measure it and report it next to any live
    number.
    """
    centred = extract_batch(xyz, detected, dt, aspect, mode=Windowing.CENTRED)
    trailing = extract_batch(xyz, detected, dt, aspect, mode=Windowing.TRAILING)
    motion_start = centred.shape[1] - len(motion_columns())
    a, b = centred[:, motion_start:], trailing[:, motion_start:]
    denom = np.maximum(np.abs(a).mean(axis=0), 1e-9)
    return {
        "max_abs_diff": float(np.abs(a - b).max()),
        "mean_abs_diff": float(np.abs(a - b).mean()),
        "worst_column": motion_columns()[int((np.abs(a - b).mean(axis=0)
                                              / denom).argmax())],
        "mean_relative_diff": float((np.abs(a - b).mean(axis=0) / denom).mean()),
    }


# ---------------------------------------------------------------------------
# Streaming path — what the live app runs
# ---------------------------------------------------------------------------


@dataclass
class StreamingFeatureExtractor:
    """Per-frame feature vectors from a live camera.

    Holds only what the longest rolling window needs. Trailing windows by
    necessity: `Windowing.CENTRED` would require frames that have not been
    captured yet.
    """

    aspect: float
    pose: bool = True
    motion: bool = True
    normalize: str = "wrist"
    pose_source: str = "image"
    mirror_left_hands: bool = False
    _history: int = field(default=max(MOTION_MEAN_WINDOWS + MOTION_SD_WINDOWS),
                          init=False)
    _tip: deque = field(init=False)
    _wrist: deque = field(init=False)
    _prev_pt: dict = field(default_factory=dict, init=False)
    _last_ts: float | None = field(default=None, init=False)
    _dt_history: deque = field(init=False)

    def __post_init__(self):
        self._tip = deque(maxlen=self._history)
        self._wrist = deque(maxlen=self._history)
        self._dt_history = deque(maxlen=60)

    def reset(self) -> None:
        self._tip.clear()
        self._wrist.clear()
        self._prev_pt.clear()
        self._last_ts = None
        self._dt_history.clear()

    def push(self, hand: HandObservation | np.ndarray | None,
             timestamp_s: float) -> np.ndarray:
        """One frame in, one feature vector out.

        `hand` is the tracked hand (a bare [21, 3] image-landmark array is
        accepted for image-pose specs), or None when no acceptable hand was
        found — in which case every feature is zero, matching how training
        represents an undetected frame.
        """
        if hand is not None and not isinstance(hand, HandObservation):
            hand = HandObservation(xyz=np.asarray(hand))
        detected = hand is not None
        frame = (np.asarray(hand.xyz, dtype=np.float64) if detected
                 else np.zeros((N_LANDMARKS, 3)))

        dt = DEFAULT_DT_S if self._last_ts is None else timestamp_s - self._last_ts
        dt = float(clamp_dt(np.array([dt]),
                            fallback=(float(np.median(self._dt_history))
                                      if self._dt_history else DEFAULT_DT_S))[0])
        self._last_ts = timestamp_s
        self._dt_history.append(dt)

        corrected = frame.copy()
        if detected:
            corrected[:, 0] *= self.aspect

        motion_vec = self._push_motion(corrected, detected, dt) if self.motion else None

        pose_vec = np.zeros(N_LANDMARKS * 3)
        if detected and self.pose:
            if self.pose_source == "world":
                if hand.world is None:
                    raise ValueError("spec pose_source is world but the hand "
                                     "has no world landmarks")
                source = np.nan_to_num(np.asarray(hand.world, dtype=np.float64))
            else:
                source = corrected
            block = (wrist_normalise(source[None, ...])[0]
                     if self.normalize == "wrist" else source)
            if self.mirror_left_hands and hand.handedness == "Left":
                block = mirror_pose(
                    block[None, ...], np.array([True]),
                    wrist_relative=(self.normalize == "wrist"
                                    or self.pose_source == "world"),
                    width=self.aspect)[0]
            pose_vec = block.reshape(-1)

        parts = [np.array([1.0 if detected else 0.0])]
        if self.pose:
            parts.append(pose_vec)
        if motion_vec is not None:
            parts.append(motion_vec)
        return np.concatenate(parts).astype(np.float32)

    def _push_motion(self, corrected, detected, dt) -> np.ndarray:
        scale = float(np.linalg.norm(
            corrected[MIDDLE_MCP, :2] - corrected[WRIST, :2])) if detected else 0.0
        values = []
        for name, index, buffer in (("tip", INDEX_TIP, self._tip),
                                    ("wrist", WRIST, self._wrist)):
            speed = 0.0
            if detected and scale > 1e-6:
                point = corrected[index, :2] / scale
                previous = self._prev_pt.get(name)
                if previous is not None:
                    speed = float(np.linalg.norm(point - previous) / dt)
                self._prev_pt[name] = point
            else:
                # A gap breaks the difference; it does not span it
                self._prev_pt.pop(name, None)
            buffer.append(speed)

            series = np.asarray(buffer, dtype=np.float64)
            values.append(speed)
            for w in MOTION_MEAN_WINDOWS:
                tail = series[-w:]
                values.append(float(tail.mean()) if len(tail) else 0.0)
            for w in MOTION_SD_WINDOWS:
                tail = series[-w:]
                values.append(float(tail.std(ddof=1)) if len(tail) > 1 else 0.0)
        return np.asarray(values, dtype=np.float64)
