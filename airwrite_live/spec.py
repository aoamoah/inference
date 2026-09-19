"""Load and validate `inference_spec.json`.

The spec is the contract between the trainer and this app. Every value here
is read at runtime and never hardcoded, because the one failure mode this
whole app has to avoid is silent drift: a feature vector of the right shape
carrying the wrong numbers produces plausible probabilities and no error.

So this module is deliberately strict. It refuses a spec it does not
understand rather than guessing, and it exposes `assert_model_matches` so a
model whose input width disagrees with the declared feature order fails at
load time instead of predicting nonsense for an hour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# v2: aspect, time normalisation, motion features, fitted thresholds.
# v3: adds a fixed frame-rate clock, pose source, canonical (mirrored) hand
#     and last-frame window labels. A v2 spec is read as "none of those",
#     which is exactly how its models were trained.
SUPPORTED_SPEC_VERSIONS = (2, 3)


class SpecError(RuntimeError):
    """The spec is missing, malformed, or from an incompatible trainer."""


@dataclass(frozen=True)
class ModelThreshold:
    recommended: float
    exported_fold: float
    fold_min: float
    fold_max: float
    n_folds: int
    f1_writing_mean: float | None = None

    @property
    def spread(self) -> float:
        return self.fold_max - self.fold_min


@dataclass
class InferenceSpec:
    path: Path
    raw: dict

    # ---- identity -------------------------------------------------------
    @property
    def version(self) -> int:
        return int(self.raw.get("spec_version", 1))

    @property
    def run(self) -> str:
        return self.raw.get("generated_from_run", "unknown run")

    # ---- the feature contract -------------------------------------------
    @property
    def feature_order(self) -> list[str]:
        return list(self.raw["feature_order"])

    @property
    def n_features(self) -> int:
        return int(self.raw.get("n_features", len(self.feature_order)))

    @property
    def preprocessing(self) -> dict:
        return dict(self.raw.get("preprocessing", {}))

    def flag(self, name: str, default: bool = False) -> bool:
        return bool(self.preprocessing.get(name, default))

    @property
    def normalize(self) -> str:
        return str(self.preprocessing.get("normalize", "none"))

    @property
    def target_fps(self) -> float | None:
        """Rate the models were trained at; None = native frame rates (v2)."""
        value = self.preprocessing.get("target_fps")
        return float(value) if value else None

    @property
    def pose_source(self) -> str:
        return str(self.preprocessing.get("pose_source", "image"))

    @property
    def mirror_left_hands(self) -> bool:
        # v2 never mirrored; v3 records the choice explicitly
        return bool(self.preprocessing.get("mirror_left_hands", False))

    @property
    def window_label(self) -> str:
        """'last': a window's output is the state of its newest frame.
        'majority' (v2 runs): roughly its middle frame, half a window old."""
        return str((self.raw.get("recurrent_input") or {}).get(
            "window_label", "majority" if self.version < 3 else "last"))

    # ---- decision -------------------------------------------------------
    def threshold_for(self, model_stem: str) -> ModelThreshold | None:
        """Fitted operating point for one model, or None if not recorded.

        Falls back to the spec-wide `decision_threshold` only at the call
        site, and that value is a placeholder the trainer explicitly warns
        against — a fitted threshold beat 0.5 by a wide margin in testing.
        """
        entry = (self.raw.get("per_model_threshold") or {}).get(model_stem)
        if not entry:
            return None
        folds = entry.get("across_folds", {})
        return ModelThreshold(
            recommended=float(entry["recommended"]),
            exported_fold=float(entry.get("exported_fold", entry["recommended"])),
            fold_min=float(folds.get("min", entry["recommended"])),
            fold_max=float(folds.get("max", entry["recommended"])),
            n_folds=int(folds.get("n", 1)),
            f1_writing_mean=entry.get("f1_writing_mean"),
        )

    @property
    def fallback_threshold(self) -> float:
        return float(self.raw.get("decision_threshold", 0.5))

    @property
    def smoothing(self) -> dict:
        return dict(self.raw.get("smoothing") or {})

    def smoothing_applies_to_recurrent(self) -> bool:
        """Training measured smoothing to HURT the window models."""
        return False

    @property
    def labels(self) -> dict[int, str]:
        return {int(k): v for k, v in self.raw.get(
            "labels", {"0": "not_writing", "1": "writing"}).items()}

    # ---- validation -----------------------------------------------------
    def assert_model_matches(self, model_name: str, n_inputs: int) -> None:
        if n_inputs != self.n_features:
            raise SpecError(
                f"{model_name} expects {n_inputs} features but the spec "
                f"declares {self.n_features}. These models were trained on a "
                "specific feature order; running them on a different one "
                "produces confident nonsense rather than an error. Re-export "
                "the models and the spec together from one trainer run."
            )


def load_spec(path: str | Path) -> InferenceSpec:
    path = Path(path)
    if path.is_dir():
        path = path / "inference_spec.json"
    if not path.exists():
        raise SpecError(f"No inference_spec.json at {path}")
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SpecError(f"{path} is not valid JSON: {e}") from e

    spec = InferenceSpec(path=path, raw=raw)
    if spec.version not in SUPPORTED_SPEC_VERSIONS:
        raise SpecError(
            f"{path} is spec version {spec.version}; this app understands "
            f"{SUPPORTED_SPEC_VERSIONS}. Version 1 predates the aspect, "
            "time-normalisation and motion-feature stages — a v1 spec "
            "describes 64 features while the models it shipped with were "
            "trained on 76, so running against it silently feeds garbage. "
            "Re-run `export_onnx.py` on the trainer run."
        )
    for required in ("feature_order", "preprocessing"):
        if required not in raw:
            raise SpecError(f"{path} is missing required key '{required}'")
    if spec.flag("add_velocity"):
        raise SpecError(
            f"{path} was trained with add_velocity (frame-to-frame landmark "
            "deltas), which this app does not compute. Re-export a run "
            "trained without --velocity.")
    if spec.pose_source not in ("image", "world"):
        raise SpecError(f"{path}: unknown pose_source {spec.pose_source!r}")
    return spec
