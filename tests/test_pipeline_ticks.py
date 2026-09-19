"""InferencePipeline with stand-ins for the camera, MediaPipe and the model —
the orchestration a v3 spec adds (training clock, aspect read off each
frame, feature-order check), testable before any v3 model exists.

    venv/bin/python tests/test_pipeline_ticks.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwrite_live.features import HandObservation, expected_feature_order  # noqa: E402
from airwrite_live.pipeline import InferencePipeline  # noqa: E402
from airwrite_live.spec import InferenceSpec, SpecError  # noqa: E402


def v3_spec(**prep) -> InferenceSpec:
    preprocessing = {"aspect_correct": True, "time_normalize": True, "add_motion": True,
                     "normalize": "wrist", "target_fps": 30, "pose_source": "image",
                     "mirror_left_hands": True, **prep}
    return InferenceSpec(path=Path("spec.json"), raw={
        "spec_version": 3,
        "feature_order": expected_feature_order(pose_source=preprocessing["pose_source"]),
        "preprocessing": preprocessing,
        "smoothing": {"band": 0.2, "min_on": 3, "min_off": 3},
        "recurrent_input": {"window_label": "last"},
    })


class FakeClock:
    """Stands in for perf_counter so frame timing is controlled."""
    def __init__(self):
        self.t = 0.0


@dataclass
class Identity:
    is_recurrent: bool = False


class FakeModel:
    identity = Identity()
    window = None
    threshold = 0.5

    def __init__(self):
        self.calls = 0

    def predict(self, features):
        self.calls += 1
        return float(features[0])           # hand_detected: 1.0 with a hand


class FakeLandmarker:
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def detect(self, bgr, timestamp_ms):
        xyz = np.clip(0.5 + self.rng.normal(0, 0.05, (21, 3)), 0, 1)
        return HandObservation(xyz=xyz, handedness="Left")


def drive(pipeline, fps, seconds, size=(480, 640)):
    import airwrite_live.pipeline as module
    fake = FakeClock()
    real = module.time.perf_counter
    module.time.perf_counter = lambda: fake.t
    try:
        pipeline._t0 = 0.0
        frame = np.zeros((*size, 3), np.uint8)
        results = []
        for _ in range(int(fps * seconds)):
            fake.t += 1.0 / fps
            results.append(pipeline.process(frame))
        return results
    finally:
        module.time.perf_counter = real


class ConstantModel(FakeModel):
    """Scores everything as writing — what a WITA model does with no hand."""
    def predict(self, features):
        return 0.9


class NoHandLandmarker:
    def detect(self, bgr, timestamp_ms):
        return None


def test_no_hand_guard_forces_not_writing_after_a_second():
    pipe = InferencePipeline(ConstantModel(), v3_spec(), NoHandLandmarker())
    results = drive(pipe, fps=30, seconds=2)
    early = [r for r in results if r.timestamp_s < 0.9]
    late = [r for r in results if r.timestamp_s >= 1.1]
    assert all(r.state == "writing" and not r.no_hand_guard for r in early[5:])
    assert all(r.state == "not_writing" and r.no_hand_guard for r in late)
    assert all(r.probability == 0.9 for r in late)   # the model's output is untouched


def test_no_hand_guard_can_be_switched_off():
    pipe = InferencePipeline(ConstantModel(), v3_spec(), NoHandLandmarker(),
                             no_hand_guard=False)
    results = drive(pipe, fps=30, seconds=2)
    assert results[-1].state == "writing" and not results[-1].no_hand_guard


def test_slow_camera_is_scored_at_the_training_rate():
    model = FakeModel()
    pipe = InferencePipeline(model, v3_spec(), FakeLandmarker())
    results = drive(pipe, fps=25, seconds=4)
    assert results[-1].clock_mode == "resample"
    # ~30 predictions per second once the clock has decided
    assert 110 <= model.calls <= 122, model.calls
    assert any(r.ticks == 2 for r in results)        # a 25 fps frame sometimes owes two ticks
    assert results[-1].state == "writing" and results[-1].handedness == "Left"


def test_aspect_comes_from_the_frame():
    pipe = InferencePipeline(FakeModel(), v3_spec(), FakeLandmarker())
    drive(pipe, fps=30, seconds=0.5, size=(640, 360))      # portrait 360x640
    assert abs(pipe.aspect - 360 / 640) < 1e-9
    drive(pipe, fps=30, seconds=0.5, size=(720, 1280))     # a new camera size
    assert abs(pipe.aspect - 1280 / 720) < 1e-9


def test_feature_order_mismatch_is_refused():
    spec = v3_spec()
    spec.raw["feature_order"] = expected_feature_order(pose_source="world")
    try:
        InferencePipeline(FakeModel(), spec, FakeLandmarker())
    except SpecError as e:
        assert "position 1" in str(e)
    else:
        raise AssertionError("mismatched feature order was accepted")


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
