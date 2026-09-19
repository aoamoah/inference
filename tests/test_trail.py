"""Pen trail: strokes follow the writing state, lift on pauses, clear on erase.

    venv/bin/python tests/test_trail.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwrite_live.trail import PenTrail  # noqa: E402


def hand_at(x, y):
    xyz = np.full((21, 3), 0.5)
    xyz[8] = (x, y, 0.0)
    return xyz


def write(trail, xs, y=0.5, state="writing"):
    for x in xs:
        trail.update(state, hand_at(x, y))


def test_a_pause_splits_the_trail_into_strokes():
    trail = PenTrail()
    write(trail, np.linspace(0.2, 0.4, 10))
    write(trail, np.linspace(0.4, 0.5, 5), state="not_writing")
    write(trail, np.linspace(0.5, 0.7, 10))
    assert len(trail.strokes) == 2, len(trail.strokes)
    assert all(len(s) > 3 for s in trail.strokes)


def test_losing_the_hand_lifts_the_pen():
    trail = PenTrail()
    write(trail, np.linspace(0.2, 0.4, 10))
    trail.update("writing", None)
    write(trail, np.linspace(0.6, 0.7, 10))
    assert len(trail.strokes) == 2


def test_jitter_does_not_add_points():
    trail = PenTrail()
    for _ in range(50):
        trail.update("writing", hand_at(0.5 + np.random.uniform(-2e-4, 2e-4), 0.5))
    assert trail.n_points <= 2, trail.n_points


def test_eraser_and_clear_remove_everything():
    trail = PenTrail()
    write(trail, np.linspace(0.2, 0.4, 10))
    trail.update("erasing", hand_at(0.4, 0.5))
    assert trail.n_points == 0
    write(trail, np.linspace(0.2, 0.4, 10))
    trail.clear()
    assert trail.n_points == 0


def test_drawing_is_mirrored_like_the_display():
    trail = PenTrail()
    write(trail, np.linspace(0.1, 0.2, 10), y=0.5)       # left side, unmirrored
    image = np.zeros((100, 200, 3), np.uint8)
    trail.draw(image)
    ink = np.argwhere(image.any(axis=2))
    assert ink[:, 1].min() > 100, "ink should land on the mirrored (right) half"


def main() -> int:
    failures = 0
    for name, fn in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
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
