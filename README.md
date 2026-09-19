# AirWrite Inference (Python)

Live writing-state detection (`writing` vs `not_writing`) from a webcam,
using the ONNX models exported by `airwrite_trainer`.

The product of this app is the **live comparison**. Offline metrics say what
a model learned; this says what it does on a real camera, where the frame
rate wobbles, the hand leaves frame, and the future is not available.

> This is the Python sibling of the Qt/C++ app specified in
> `airwrite_inference/claude.md`. It implements the same inference contract
> and the same scope, and exists to get a working instrument in front of the
> data quickly. The contract section below is the authority for both.

---

## Setup

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

The MediaPipe landmarker file is reused from the collector at
`../data_collector/models/hand_landmarker.task`. The models were trained on
that exact landmarker's output, so another detector's landmarks are
meaningless to them.

## Run

```bash
venv/bin/python app.py                       # newest trainer run with a spec
venv/bin/python app.py --models ../airwrite_trainer/reports/run_<ts>/models
venv/bin/python app.py --camera 1
```

## Running on another computer

`models/` inside this folder makes the app self-contained: the ONNX models
and `inference_spec.json` of one trainer run (named in `models/SOURCE.txt`)
plus `hand_landmarker.task`. When it exists the app uses it by default, so
nothing from `../airwrite_trainer` or `../data_collector` is needed.

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python app.py                       # Windows: venv\Scripts\python app.py
```

To change what ships, rebuild the folder from trainer runs — one run or
several (e.g. one per corpus); their specs are checked for matching settings
and merged, and models over 95 MB are left out because GitHub refuses them:

```bash
venv/bin/python bundle_models.py ../airwrite_trainer/reports/run_A ../airwrite_trainer/reports/run_B
```

## Tests — run these before trusting anything the app displays

```bash
# 1. Feature parity against the trainer's own preprocessing, on real sessions.
#    Needs the TRAINER's venv (pandas + the trainer package).
PYTHONPATH=.:../airwrite_trainer ../airwrite_trainer/venv/bin/python \
    tests/test_feature_parity.py

# 2. End-to-end: recorded landmarks -> features -> ONNX -> probability,
#    reporting the AUC each model still achieves through this app's path.
venv/bin/python tests/test_pipeline_smoke.py [<trainer run>/models]

# 3. The live training-clock policy, and the pipeline's tick handling —
#    no camera, no models, the app's own venv.
venv/bin/python tests/test_clock.py
venv/bin/python tests/test_pipeline_ticks.py
```

Test 1 is the one that matters. Every other bug in this app announces
itself; a feature mismatch does not. The model still receives a
correctly-shaped vector, still returns a probability, and the UI still
lights up — it is simply wrong, silently. Test 1 runs the trainer's real
loader (including its frame-rate resampling) and `preprocess` with the
trainer's current `config.yaml`, has the trainer's own exporter write the
spec, streams the same raw frames through this app's `FeatureStream`, and
requires the two to agree tick for tick. Cases: a 30 fps session, a real
60 fps session (resampled), a portrait variable-rate clip (aspect 0.566),
and a session with handedness and world landmarks (mirroring switching
mid-session, and world-landmark pose). Last run: all identical, worst
difference 1.2e-06.

---

## The inference contract

Read from `inference_spec.json` at runtime; never hardcode it. The app
refuses a spec version it does not understand rather than guessing — a
version 1 spec declares 64 features while the models shipped beside it were
trained on 76, and running against it silently feeds garbage.

Spec versions 2 and 3 are accepted. v3 adds four stages; a v2 spec is read
as "none of them", which is how its models were trained.

Per frame, in this order (each stage depends on the previous one):

0. **Training clock** (v3, `target_fps`) — camera frames are held onto a
   fixed-rate grid exactly as the trainer resampled its sessions: each tick
   takes the latest frame at or before it, tick times rounded to whole ms.
   A camera frame can release zero, one or several ticks; the model scores
   every tick. Like the trainer, a stream within 5% of the target is passed
   through untouched. The trainer decides that once per session from its
   median interval; the app decides once from its first ten intervals
   (ignoring the first — start-up gaps of a second are common) and then
   locks. `clock.py`.
1. **Aspect correction** — multiply every landmark x by `width / height`.
   MediaPipe x is a fraction of frame width and y of frame height, so on a
   non-square frame the axes carry different scales. The width and height
   are read off every frame the camera actually delivers, so any resolution
   works, including one the driver substitutes for the one requested.
2. **Elapsed time** — `dt` from the capture clock, clamped to
   `[5 ms, 200 ms]` with the running median substituted outside that range.
   Every speed below is per second, so the model behaves the same at 30 and
   60 fps.
3. **Motion features** — `hand_scale = ||l9 - l0||`. For the index fingertip
   (`l8`) and wrist (`l0`): speed in hand-widths per second, plus rolling
   means over 5/15/31 frames and standard deviations over 15/31. Computed on
   aspect-corrected but *un*-normalised coordinates, because wrist
   normalisation is about to delete exactly the translation they measure.
4. **Wrist normalisation** of the 63 pose columns — image landmarks, or
   MediaPipe's world landmarks when the spec's `pose_source` is `world`.
5. **Canonical hand** (v3, `mirror_left_hands`) — when MediaPipe labels the
   tracked hand Left, the pose's x is negated after normalisation, so left
   hands and mirrored sources take right-hand form as in training. Speeds
   are never mirrored.

No hand detected → every feature is `0.0`, `hand_detected` included.

The app also checks its feature *names* against the spec's `feature_order`
when a model folder is opened — the model check alone only compares widths,
and two different 76-column layouts would pass it.

**Recurrent outputs** (v3, `window_label: last`) describe the newest frame
in the window. Older runs labelled windows by majority, so their output
describes roughly the window's middle — half a window behind real time. The
model selector's tooltip says which.

**Hand selection** replicates the collector exactly: unmirrored frames,
VIDEO mode with strictly increasing timestamps, and the identity handedness
mapping (the physical right hand is labelled `"Right"` — verified
empirically on this project's own recordings; do not "fix" it to the
mirrored mapping in the MediaPipe docs). Mirroring happens at display only.

### Causality — resolved in the trainer

Training originally used **centred** rolling windows: the mean at frame *t*
spans *t-15 … t+15*. A live app cannot see *t+15*. Measured on real
sessions, centred and trailing windows differ by **25–43% on average** — so
a model trained on centred windows is fed something materially different at
inference time, which is precisely the train/serve skew this project has
already been bitten by once.

The fix is in the trainer, not here: `preprocessing.causal_motion: true`
(now the default) trains on trailing windows. It costs **0.84 points of F1**
(66.96 → 66.12, Random Forest, 10-fold LOPO) and removes the skew entirely.

**Only use models exported from a run with `causal_motion: true`** — the
parity test says so if the trainer's config has it off.

### Decision threshold

Not 0.5. The spec carries a fitted operating point per model under
`per_model_threshold`, and the app uses `recommended` (the median across
folds, which is more robust than whichever fold's weights happened to be
exported). In training, a fitted threshold beat 0.5 by a wide margin, and
thresholds vary a lot by architecture — around 0.34 for the forest and as
low as 0.16 for the recurrent models.

### Temporal smoothing

Hysteresis plus a minimum on-duration, applied to **frame-level models
only**. Measured in training to roughly halve episode fragmentation
(3.53 → 1.90 predicted fragments per true writing episode for the forest) at
no cost to frame accuracy — that fragmentation is what a user experiences as
the detector cutting out mid-stroke. It measurably *hurts* the recurrent
models, whose overlapping windows already smooth the output, so the app
disables it for LSTM/GRU regardless of the checkbox.

---

## What the app shows

- Live mirrored preview with the hand skeleton, a colour-coded state banner
  and the `p(writing)` readout (raw decision shown alongside the smoothed
  one).
- **Model selector** with parsed identity — "GRU · trained on dataset_excl3p
  · 30-frame window", never a raw filename — plus that model's fitted
  threshold, its spread across folds, and its offline LOPO F1 for direct
  offline-versus-live comparison. Models can be switched while running; the
  window buffer resets.
- **Per-stage latency** (landmarks / preprocess / inference / total) and FPS.
- **Detection-rate warning.** Training saw a hand in 88% of frames, and
  `P(writing | no hand)` was 0.03 against 0.38 with a hand — so a missing
  hand reads as strong evidence of not-writing. Below 70% live detection the
  app says so, because the collector extracts offline with inter-frame
  tracking that a live app cannot match, and a degraded detection rate
  silently degrades predictions.
- **CSV session log** to `logs/`, one row per frame with full model
  provenance (corpus, architecture, window, threshold, smoothing state) so
  logged performance is always attributable.
- **Eraser gesture** — a debounced fist rule on the landmarks already
  extracted, no model involved. Takes precedence over the writing state.

## Layout

```
app.py                        PySide6 UI and camera thread
airwrite_live/
  spec.py                     load + strictly validate inference_spec.json
  features.py                 THE contract — batch and streaming, both tested
  landmarks.py                MediaPipe + the collector's hand selection
  models.py                   ONNX discovery, identity parsing, prediction
  clock.py                    training clock + FeatureStream (the one
                              landmarks -> features path, shared by tests)
  smoothing.py                live hysteresis
  gestures.py                 fist / eraser rule
  pipeline.py                 per-frame orchestration and timing
  session_log.py              CSV logging (incl. ticks, clock mode, camera
                              fps, handedness per frame)
tests/
  test_feature_parity.py      vs the trainer's loader + preprocess(), tick for tick
  test_pipeline_smoke.py      recorded landmarks -> ONNX, end to end
  test_clock.py               live clock decision policy
  test_pipeline_ticks.py      pipeline orchestration with stand-ins
```

## Not implemented

- Side-by-side multi-model comparison (the C++ spec's stretch goal).
- Eraser *behaviour* beyond state reporting — there is no canvas to erase.
