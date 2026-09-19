"""Discover, describe and run the exported ONNX models.

The model selector is the thesis instrument: the point of this app is to
compare models *in deployment*, so provenance is first-class. Every model
carries its parsed identity (corpus, architecture, window) and its fitted
operating point, and both are shown in the UI and written into every log row.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .spec import InferenceSpec

# <corpus>_<architecture>[_w<window>].onnx
NAME_RE = re.compile(r"^(?P<corpus>.+?)_(?P<arch>random_forest|lstm|gru)"
                     r"(?:_w(?P<window>\d+))?$")
PRETTY_ARCH = {"random_forest": "Random Forest", "lstm": "LSTM", "gru": "GRU"}


@dataclass(frozen=True)
class ModelIdentity:
    path: Path
    corpus: str
    architecture: str
    window: int | None

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def is_recurrent(self) -> bool:
        return self.architecture in ("lstm", "gru")

    def describe(self) -> str:
        arch = PRETTY_ARCH.get(self.architecture, self.architecture)
        window = f" · {self.window}-frame window" if self.window else " · per frame"
        return f"{arch} · trained on {self.corpus}{window}"


def discover(models_dir: str | Path) -> list[ModelIdentity]:
    found = []
    for path in sorted(Path(models_dir).glob("*.onnx")):
        m = NAME_RE.match(path.stem)
        if not m:
            continue
        found.append(ModelIdentity(
            path=path, corpus=m["corpus"], architecture=m["arch"],
            window=int(m["window"]) if m["window"] else None))
    return sorted(found, key=lambda i: (i.corpus, i.architecture, i.window or 0))


class LoadedModel:
    """One ONNX session plus everything needed to drive it correctly."""

    def __init__(self, identity: ModelIdentity, spec: InferenceSpec):
        self.identity = identity
        self.spec = spec
        self.session = ort.InferenceSession(
            str(identity.path), providers=["CPUExecutionProvider"])

        # Names are queried, never assumed — the exporters differ between
        # sklearn and tf2onnx
        self._input = self.session.get_inputs()[0]
        self._outputs = [o.name for o in self.session.get_outputs()]

        shape = self._input.shape
        n_features = int(shape[-1])
        spec.assert_model_matches(identity.path.name, n_features)
        self.n_features = n_features

        declared = shape[1] if identity.is_recurrent and len(shape) == 3 else None
        if identity.is_recurrent and isinstance(declared, int) and identity.window:
            if declared != identity.window:
                raise ValueError(
                    f"{identity.path.name} declares a {declared}-frame window "
                    f"but its filename says {identity.window}")

        threshold = spec.threshold_for(identity.stem)
        self.threshold = (threshold.recommended if threshold
                          else spec.fallback_threshold)
        self.threshold_info = threshold

    @property
    def window(self) -> int | None:
        return self.identity.window

    def predict(self, features: np.ndarray) -> float:
        """p(writing) for one frame or one window.

        `features` is [n_features] for a frame model, or [window, n_features]
        oldest-first for a recurrent one.
        """
        if self.identity.is_recurrent:
            batch = features[None, ...].astype(np.float32)
        else:
            batch = features.reshape(1, -1).astype(np.float32)
        outputs = self.session.run(None, {self._input.name: batch})

        if self.identity.is_recurrent:
            return float(np.asarray(outputs[0]).ravel()[0])
        # Forest: output 0 is the label, output 1 the probabilities with
        # zipmap disabled; column 1 is p(writing)
        probabilities = np.asarray(outputs[1])
        return float(probabilities.reshape(probabilities.shape[0], -1)[0, 1])
