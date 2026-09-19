"""Copy one or more trainer runs' models into this app's models/ folder.

    venv/bin/python bundle_models.py ../airwrite_trainer/reports/run_A [run_B ...]
    venv/bin/python bundle_models.py --all run_A ...   # keep models over 95 MB

Each run exports its own inference_spec.json. Runs can share one folder only
when their specs agree on everything that shapes the features — feature
order, preprocessing, smoothing, windowing — so that is checked first and the
bundle is refused otherwise. What differs per run (the model list, each
model's fitted threshold, the source run) is merged. Model files are named
<dataset>_<model>.onnx by the trainer, so runs on different corpora never
collide. hand_landmarker.task is kept.

GitHub refuses files over 100 MB, so a model over MAX_MB (in practice a
Random Forest trained on a large corpus) is left out unless --all is given.
"""
import json
import shutil
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
OUT = APP / "models"
PER_RUN = {"models", "per_model_threshold", "generated_from_run"}
MAX_MB = 95


def main() -> int:
    keep_all = "--all" in sys.argv[1:]
    runs = [Path(a).resolve() for a in sys.argv[1:] if a != "--all"]
    if not runs:
        print(__doc__)
        return 1
    specs = []
    for run in runs:
        path = run / "models" / "inference_spec.json"
        if not path.exists():
            print(f"no inference_spec.json in {run}/models")
            return 1
        specs.append(json.loads(path.read_text()))

    base = specs[0]
    for run, spec in zip(runs[1:], specs[1:]):
        differ = sorted(k for k in set(base) | set(spec)
                        if k not in PER_RUN and base.get(k) != spec.get(k))
        if differ:
            print(f"{run.name} was exported with different settings "
                  f"({', '.join(differ)}); its models cannot share a folder "
                  f"with {runs[0].name}.")
            return 1

    skipped = []
    for run, spec in zip(runs, specs):
        kept = []
        for name in spec["models"]:
            mb = (run / "models" / name).stat().st_size / 1e6
            if mb > MAX_MB and not keep_all:
                skipped.append(f"{name} ({mb:.0f} MB)")
            else:
                kept.append(name)
        spec["models"] = kept
    names = [m for s in specs for m in s["models"]]
    if len(names) != len(set(names)):
        print("two runs export a model with the same name; bundle them separately")
        return 1

    OUT.mkdir(exist_ok=True)
    for old in list(OUT.glob("*.onnx")) + [OUT / "inference_spec.json"]:
        old.unlink(missing_ok=True)
    merged = dict(base)
    merged["models"] = names
    merged["per_model_threshold"] = {
        k: v for s in specs for k, v in (s.get("per_model_threshold") or {}).items()}
    merged["generated_from_run"] = " + ".join(s["generated_from_run"] for s in specs)
    for run, spec in zip(runs, specs):
        for name in spec["models"]:
            shutil.copy2(run / "models" / name, OUT / name)
    (OUT / "inference_spec.json").write_text(json.dumps(merged, indent=2))
    (OUT / "SOURCE.txt").write_text("".join(f"{r.name}\n" for r in runs))

    landmarker = OUT / "hand_landmarker.task"
    if not landmarker.exists():
        collector = APP.parent / "data_collector" / "models" / "hand_landmarker.task"
        if collector.exists():
            shutil.copy2(collector, landmarker)
    print(f"{len(names)} models from {len(runs)} run(s) -> {OUT}"
          + ("" if landmarker.exists() else "  (hand_landmarker.task missing!)"))
    for s in skipped:
        print(f"  left out {s}: over {MAX_MB} MB, which GitHub refuses (--all keeps it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
