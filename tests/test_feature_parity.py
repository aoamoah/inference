"""Prove this app builds the same feature vectors the models were trained on.

Run with the TRAINER's venv, which has pandas and the trainer package:

    cd airwrite_inference_py
    PYTHONPATH=.:../airwrite_trainer ../airwrite_trainer/venv/bin/python \\
        tests/test_feature_parity.py

Why this test exists: every other bug in this app is visible. This one is
not. If the app drifts from the trainer, the model still receives a vector
of the right width, still returns a probability between 0 and 1, and the UI
still lights up — it is simply wrong, silently, forever.

So the ground truth is the trainer's real code — `load_dataset_folder`
(including its frame-rate resampling) and `preprocess` — with the
preprocessing from its current `config.yaml`, and the spec the app reads is
written by the trainer's own `export_onnx.write_spec`. The app side is the
exact path the live pipeline runs: raw frames at their recorded timestamps
into `FeatureStream` (training clock + streaming extractor). The two must
agree tick for tick: same number of ticks, same timestamps, same features.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwrite_live.clock import FeatureStream  # noqa: E402
from airwrite_live.features import HandObservation  # noqa: E402
from airwrite_live.spec import load_spec  # noqa: E402

TRAINER = Path(__file__).resolve().parents[2] / "airwrite_trainer"
TOLERANCE = 1e-5
RESOLUTIONS = json.loads((TRAINER / "session_resolutions.json").read_text())["sessions"]

# (session, why it is here)
CASES = [
    ("P001/S002", "640x480 at 30 fps — passed through the clock untouched"),
    ("P016/S082", "800x480 at 60 fps — resampled onto the 30 Hz clock"),
    ("P011/S043", "portrait 362x640, variable rate (24-30 fps, 1.1 s start-up gap) — "
                  "aspect 0.566, median within 5% so not resampled"),
]


def _stage_session(session: str, out_root: Path, extra_columns=None) -> Path:
    """Copy one session into a scratch corpus, with metadata.json v2."""
    src = TRAINER / "dataset" / session
    dst = out_root / session
    dst.mkdir(parents=True)
    shutil.copy(src / "labels.csv", dst / "labels.csv")
    res = RESOLUTIONS[f"dataset/{session}"]
    (dst / "metadata.json").write_text(json.dumps(
        {"schema_version": 2, "video": {"width": res["width"], "height": res["height"]}}))
    if extra_columns is None:
        shutil.copy(src / "landmarks.csv", dst / "landmarks.csv")
    else:
        import pandas as pd
        frame = pd.read_csv(src / "landmarks.csv")
        extra_columns(frame).to_csv(dst / "landmarks.csv", index=False)
    return dst


def _add_world_and_handedness(frame):
    """Synthetic but structurally real v3 columns: handedness in blocks
    (so mirroring switches on and off mid-session, as with a flickering
    label) and world landmarks derived from the image ones."""
    rng = np.random.default_rng(0)
    n = len(frame)
    detected = frame["hand_detected"].astype(str).str.lower().isin(["true", "1"])
    blocks = (np.arange(n) // 97) % 3 == 1
    frame["handedness"] = np.where(detected, np.where(blocks, "Left", "Right"), "")
    for i in range(21):
        for a in "xyz":
            base = frame[f"l{i}_{a}"].to_numpy() - frame[f"l0_{a}"].to_numpy()
            frame[f"wl{i}_{a}"] = np.where(detected, 0.1 * base + rng.normal(0, 1e-3, n), 0.0)
    return frame


def _spec(prep: dict, workdir: Path):
    """The spec the app would read, written by the trainer's exporter."""
    from export_onnx import write_spec
    from src.config import load_config
    cfg = copy.deepcopy(load_config())
    cfg["preprocessing"] = prep
    models = workdir / "models"
    models.mkdir()
    write_spec(models, cfg, [], workdir)
    return load_spec(models)


def _trainer(root: Path, prep: dict):
    from src.data.loaders import load_dataset_folder
    from src.data.preprocess import preprocess
    ds = load_dataset_folder(root, "dataset", target_fps=prep.get("target_fps"))
    frames, columns, _ = preprocess(ds.frames, ds.feature_columns, prep)
    frames = frames.sort_values(["group", "frame_index"], kind="stable")
    return frames, columns


def _trainer_clock_mode(session_dir: Path, prep: dict) -> str:
    """The resample decision the trainer made for this session. Offline it
    sees the whole session; live the app decides from the first second (see
    clock.py), so replays are run under the trainer's decision and the live
    policy is tested on its own in test_clock.py."""
    import pandas as pd
    from src.data.timing import DEFAULT_TOLERANCE, measured_fps
    target = prep.get("target_fps")
    if not target:
        return "pass-through"
    fps = measured_fps(pd.read_csv(session_dir / "landmarks.csv",
                                   usecols=["timestamp_ms"])["timestamp_ms"].to_numpy())
    return "pass-through" if abs(fps - target) <= DEFAULT_TOLERANCE * target else "resample"


def _app(session_dir: Path, spec, aspect: float, clock_mode: str):
    import pandas as pd
    lm = pd.read_csv(session_dir / "landmarks.csv")
    labels = pd.read_csv(session_dir / "labels.csv")
    lm = lm.merge(labels, on="frame_index", how="inner").sort_values("frame_index")
    detected = lm["hand_detected"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    xyz = np.stack([lm[[f"l{i}_{a}" for a in "xyz"]].to_numpy() for i in range(21)], axis=1)
    world = (np.stack([lm[[f"wl{i}_{a}" for a in "xyz"]].to_numpy() for i in range(21)], axis=1)
             if "wl0_x" in lm else None)
    hands = lm["handedness"].fillna("").astype(str).to_numpy() if "handedness" in lm else None

    stream = FeatureStream(spec, aspect, clock_mode=clock_mode)
    ticks = []
    for i, ts in enumerate(lm["timestamp_ms"].to_numpy()):
        hand = None
        if detected[i]:
            hand = HandObservation(xyz=xyz[i],
                                   world=world[i] if world is not None else None,
                                   handedness=hands[i] if hands is not None else "")
        ticks += stream.push(hand, int(ts))
    return ticks, stream.clock.mode


def check(session: str, why: str, prep: dict, extra_columns=None) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "dataset"
        session_dir = _stage_session(session, root, extra_columns)
        spec = _spec(prep, tmp)
        res = RESOLUTIONS[f"dataset/{session}"]
        aspect = res["width"] / res["height"]

        frames, columns = _trainer(root, prep)
        expected = frames[columns].to_numpy(dtype=np.float32)
        ticks, mode = _app(session_dir, spec, aspect,
                           _trainer_clock_mode(session_dir, prep))

        label = f"{session}{' +world/handedness' if extra_columns else ''}"
        print(f"\n=== {label} — {why}")
        print(f"    pose {prep.get('pose_source')}, mirror {prep.get('mirror_left_hands')}, "
              f"target {prep.get('target_fps')} fps · app clock: {mode}")
        failures = 0
        if columns != spec.feature_order:
            print(f"  FAIL spec feature order differs from preprocessing")
            return 1
        if len(ticks) != len(expected):
            print(f"  FAIL tick count: app {len(ticks):,}, trainer {len(expected):,}")
            return 1
        ts_app = np.array([t for t, _ in ticks])
        ts_trainer = frames["timestamp_ms"].to_numpy()
        if not np.array_equal(ts_app, ts_trainer):
            bad = int(np.flatnonzero(ts_app != ts_trainer)[0])
            print(f"  FAIL tick timestamps diverge at tick {bad}: app {ts_app[bad]}, "
                  f"trainer {ts_trainer[bad]}")
            return 1
        got = np.stack([v for _, v in ticks])
        diff = np.abs(got - expected)
        worst = float(diff.max())
        ok = worst <= TOLERANCE
        failures += 0 if ok else 1
        print(f"  {'OK  ' if ok else 'FAIL'} {len(ticks):,} ticks, timestamps identical, "
              f"max abs diff {worst:.3e} (worst column {columns[int(diff.max(axis=0).argmax())]})")
        groups = {"hand_detected": [0], "pose": [i for i, c in enumerate(columns) if c[:1] in "lw"],
                  "motion": [i for i, c in enumerate(columns) if c.startswith("mot_")]}
        for name, idx in groups.items():
            if idx:
                print(f"      {name:<14} max {diff[:, idx].max():.3e}")
        return failures


def main() -> int:
    from src.config import load_config
    prep = dict(load_config()["preprocessing"])
    print(f"trainer preprocessing: target_fps {prep.get('target_fps')}, "
          f"pose {prep.get('pose_source')}, causal {prep.get('causal_motion')}, "
          f"mirror {prep.get('mirror_left_hands')}")
    if not prep.get("causal_motion"):
        print("  (causal_motion is off: training used centred windows, which no "
              "live app can compute — parity cannot hold)")

    failures = 0
    for session, why in CASES:
        failures += check(session, why, prep)
    # The v3 stages the recorded sessions cannot exercise: mirroring and the
    # world-landmark pose
    failures += check("P001/S002", "mirroring switched mid-session", prep,
                      _add_world_and_handedness)
    failures += check("P001/S002", "world-landmark pose, mirrored",
                      {**prep, "pose_source": "world"}, _add_world_and_handedness)

    print(f"\n{'PASS' if not failures else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
