"""The live training-clock policy (airwrite_live/clock.py).

Runs with the app's own venv — numpy only, no camera, no models:

    venv/bin/python tests/test_clock.py

test_feature_parity.py proves the clock reproduces the trainer's resampler
tick for tick under the trainer's decision. This covers the part that has to
differ live — deciding pass-through or resample from the first second of a
stream instead of a whole recorded session.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwrite_live.clock import FrameClock  # noqa: E402


def run(clock: FrameClock, timestamps):
    ticks = []
    for i, ts in enumerate(timestamps):
        ticks += [(t, item) for t, item in clock.push(i, int(ts))]
    return ticks


def stream(fps, n, jitter_ms=0.0, start_gap_ms=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ts = np.arange(n) * 1000.0 / fps + rng.uniform(-jitter_ms, jitter_ms, n)
    ts[1:] += start_gap_ms
    return np.maximum.accumulate(np.round(ts)).astype(int)


def test_jittery_30fps_passes_through():
    ts = stream(30, 300, jitter_ms=3)
    clock = FrameClock(30)
    ticks = run(clock, ts)
    assert clock.mode == "pass-through"
    assert len(ticks) == len(ts)                # one tick per frame, none invented


def test_25fps_is_resampled_and_never_uses_the_future():
    ts = stream(25, 250)
    clock = FrameClock(30)
    ticks = run(clock, ts)
    assert clock.mode == "resample"
    decided_at = 11                             # frames before the decision pass through
    after = [(t, i) for t, i in ticks if t > ts[decided_at]]
    spacing = np.diff([t for t, _ in after])
    assert set(spacing) <= {33, 34}
    # sample and hold: each tick carries the latest frame at or before it
    for t, i in after:
        assert ts[i] <= t and (i + 1 == len(ts) or ts[i + 1] > t)
    # ~30 ticks per second of stream after the decision
    seconds = (ts[-1] - ts[decided_at]) / 1000.0
    assert abs(len(after) / seconds - 30) < 1.0


def test_startup_gap_does_not_force_resampling():
    # a camera whose first frame arrives 1.1 s late, then runs at 30 fps —
    # the opening of P011/S043
    ts = stream(30, 200, start_gap_ms=1100)
    clock = FrameClock(30)
    run(clock, ts)
    assert clock.mode == "pass-through"


def test_60fps_halves():
    ts = stream(60, 600)
    clock = FrameClock(30)
    ticks = run(clock, ts)
    assert clock.mode == "resample"
    assert abs(len(ticks) - 300) <= 12          # half, less the pre-decision frames


def test_no_target_means_native_rate():
    ts = stream(25, 50)
    clock = FrameClock(None)
    assert len(run(clock, ts)) == len(ts) and clock.mode == "pass-through"


def test_forced_mode_resamples_from_the_first_frame():
    ts = stream(60, 120)
    clock = FrameClock(30, mode="resample")
    ticks = run(clock, ts)
    assert ticks[0] == (ts[0], 0)
    assert np.diff([t for t, _ in ticks]).max() <= 34


def test_stalled_clock_is_advanced():
    clock = FrameClock(None)
    out = run(clock, [0, 33, 33, 66])
    stamps = [t for t, _ in out]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  OK   {name}")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL {name}: {e}")
    print(f"\n{'PASS' if not failures else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
