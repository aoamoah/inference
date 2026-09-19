"""End-to-end check: recorded landmarks -> app features -> ONNX -> probability.

Runs without a camera. Beyond "does it execute", this measures whether the
model still *separates* the two classes when driven through this app's own
feature path — mean p(writing) on frames labelled writing versus the rest,
and the resulting ROC AUC. A feature-order or preprocessing bug shows up
here as an AUC near 0.5 rather than as an exception, which is exactly the
failure mode that would otherwise reach the user as a working-looking app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwrite_live.clock import FeatureStream  # noqa: E402
from airwrite_live.features import HandObservation  # noqa: E402
from airwrite_live.models import LoadedModel, discover  # noqa: E402
from airwrite_live.pipeline import check_feature_order  # noqa: E402
from airwrite_live.spec import load_spec  # noqa: E402

TRAINER = Path(__file__).resolve().parents[2] / "airwrite_trainer"


def read_session(session_dir: Path):
    import csv
    rows, labels = [], {}
    with open(session_dir / "labels.csv") as f:
        for row in csv.DictReader(f):
            labels[row["frame_index"]] = row["label"]
    with open(session_dir / "landmarks.csv") as f:
        for row in csv.DictReader(f):
            label = labels.get(row["frame_index"])
            if label is None:
                continue
            detected = str(row["hand_detected"]).lower() in ("true", "1")
            hand = None
            if detected:
                grid = lambda prefix: np.array(
                    [[float(row[f"{prefix}{i}_{a}"]) for a in ("x", "y", "z")]
                     for i in range(21)])
                hand = HandObservation(
                    xyz=grid("l"),
                    world=grid("wl") if "wl0_x" in row else None,
                    handedness=row.get("handedness", "") or "")
            rows.append((hand, int(float(row["timestamp_ms"])), label))
    return rows


def auc(y, scores):
    y = np.asarray(y)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> int:
    models_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if models_dir is None:
        runs = sorted((TRAINER / "reports").glob("run_*/models"), reverse=True)
        models_dir = next(d for d in runs if (d / "inference_spec.json").exists())
    spec = load_spec(models_dir)
    print(f"spec: {spec.path}  (v{spec.version}, {spec.n_features} features, "
          f"from {spec.run})")

    session = sorted((TRAINER / "dataset").glob("P00*/S*"))[1]
    rows = read_session(session)
    print(f"session: {session.parent.name}/{session.name}  {len(rows):,} frames "
          f"({100 * np.mean([r[2] == 'writing' for r in rows]):.0f}% writing)")
    check_feature_order(spec)
    print(f"feature order matches the spec · clock "
          f"{f'{spec.target_fps:g} Hz' if spec.target_fps else 'native rate'} · "
          f"pose {spec.pose_source} · mirror {spec.mirror_left_hands} · "
          f"windows labelled by {spec.window_label}\n")

    aspect = 640 / 480
    failures = 0
    for identity in discover(models_dir):
        try:
            model = LoadedModel(identity, spec)
        except Exception as e:
            print(f"  FAIL {identity.describe()}: {e}")
            failures += 1
            continue

        stream = FeatureStream(spec, aspect)
        buffer, scores, truth = [], [], []
        window = identity.window or 1
        for hand, ts, label in rows:
            for _tick, vector in stream.push(hand, ts):
                buffer.append(vector)
                if len(buffer) > window:
                    buffer.pop(0)
                if identity.is_recurrent:
                    if len(buffer) < window:
                        continue
                    p = model.predict(np.stack(buffer))
                else:
                    p = model.predict(vector)
                if label == "unsure":
                    continue            # never scored, as in training
                scores.append(p)
                truth.append(int(label == "writing"))

        scores, truth = np.array(scores), np.array(truth)
        area = auc(truth, scores)
        mean_pos = scores[truth == 1].mean() if (truth == 1).any() else float("nan")
        mean_neg = scores[truth == 0].mean() if (truth == 0).any() else float("nan")
        verdict = "OK  " if area > 0.6 else ("WEAK" if area > 0.55 else "FAIL")
        if area <= 0.55:
            failures += 1
        print(f"  {verdict} {identity.describe()}")
        print(f"        AUC {area:.3f} · p(writing) mean {mean_pos:.3f} on "
              f"writing vs {mean_neg:.3f} on not_writing · "
              f"threshold {model.threshold:.3f}")

    print(f"\n{'PASS' if not failures else f'{failures} problem(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
