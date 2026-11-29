"""AirWrite Inference (Python) — live writing-state detection.

    venv/bin/python app.py [--models <trainer run>/models] [--camera 0]

The product of this app is the *live comparison*: any exported model can be
loaded and evaluated interchangeably, with per-stage latency and prediction
logs suitable for the thesis. Offline metrics say what a model learned; this
says what it does on a real camera, where the frame rate wobbles and the
hand leaves the frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from airwrite_live.landmarks import HandLandmarker
from airwrite_live.models import LoadedModel, discover
from airwrite_live.pipeline import (ERASING, InferencePipeline, WARMUP, WRITING,
                                    check_feature_order)
from airwrite_live.recorder import VideoRecorder
from airwrite_live.session_log import SessionLog
from airwrite_live.trail import PenTrail
from airwrite_live.spec import SpecError, load_spec

# MediaPipe hand skeleton, for the overlay only
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
               (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20),
               (0, 17)]
STATE_COLOUR = {WRITING: "#2e7d32", "not_writing": "#455a64",
                ERASING: "#c62828", WARMUP: "#f9a825"}


class CaptureThread(QThread):
    """Camera loop. Kept off the UI thread so a slow frame cannot freeze it."""

    frame_ready = Signal(object, object)   # (FrameResult, display BGR)
    failed = Signal(str)

    def __init__(self, pipeline: InferencePipeline, camera_index: int):
        super().__init__()
        self.pipeline = pipeline
        self.camera_index = camera_index
        self._running = True
        self.log: SessionLog | None = None
        self.recorder: VideoRecorder | None = None

    def stop(self):
        self._running = False
        self.wait(2000)

    def run(self):
        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            self.failed.emit(f"Could not open camera {self.camera_index}")
            return
        try:
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    self.failed.emit("Camera returned no frame")
                    break
                # UNMIRRORED into the pipeline — handedness was verified on
                # unmirrored frames. Mirroring happens at display only.
                result = self.pipeline.process(frame)
                if self.log:
                    self.log.write(result, self.pipeline.model,
                                   self.pipeline.smoother.enabled)
                if self.recorder:
                    # The raw, unmirrored frame the model saw, under the same
                    # frame_index and clock as its log row
                    self.recorder.write(frame, result.frame_index,
                                        result.timestamp_s)
                self.frame_ready.emit(result, frame)
        finally:
            capture.release()


class MainWindow(QMainWindow):
    def __init__(self, models_dir: Path, camera_index: int):
        super().__init__()
        self.setWindowTitle("AirWrite Inference")
        self.models_dir = models_dir
        self.camera_index = camera_index
        self.spec = load_spec(models_dir)
        check_feature_order(self.spec)       # fail at open, not at Start
        self.identities = discover(models_dir)
        if not self.identities:
            raise SpecError(f"No .onnx models found in {models_dir}")

        self.thread: CaptureThread | None = None
        self.pipeline: InferencePipeline | None = None
        self.landmarker: HandLandmarker | None = None
        self.log: SessionLog | None = None
        self._fps_times: list[float] = []
        self.trail = PenTrail()

        self._build_ui()

    # ---------------------------------------------------------------- UI --
    def _build_ui(self):
        self.video = QLabel("Press Start")
        self.video.setMinimumSize(720, 540)
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setStyleSheet("background:#111;color:#888;border-radius:6px")

        self.state_label = QLabel("—")
        self.state_label.setAlignment(Qt.AlignCenter)
        self.state_label.setStyleSheet(
            "font-size:26px;font-weight:600;color:white;padding:10px;"
            "border-radius:6px;background:#455a64")
        self.prob_label = QLabel("p(writing) —")
        self.prob_label.setStyleSheet("font-size:15px")

        self.model_box = QComboBox()
        for identity in self.identities:
            self.model_box.addItem(identity.describe(), identity)
        self.model_box.currentIndexChanged.connect(self._model_changed)

        self.threshold_label = QLabel("—")
        self.threshold_label.setWordWrap(True)
        self.offline_label = QLabel("—")

        self.hand_box = QComboBox()
        self.hand_box.addItems(["right", "left", "either"])
        self.smoothing_check = QCheckBox("Temporal smoothing")
        self.smoothing_check.setChecked(True)
        self.smoothing_check.setToolTip(
            "Hysteresis + minimum duration. Measured to roughly halve episode "
            "fragmentation for frame-level models, and to HURT the recurrent "
            "ones — it is disabled automatically for LSTM/GRU.")
        self.eraser_check = QCheckBox("Eraser gesture (fist)")
        self.eraser_check.setChecked(True)
        self.guard_check = QCheckBox("No-hand guard (1 s)")
        self.guard_check.setChecked(True)
        self.guard_check.setToolTip(
            "Show NOT WRITING once no hand has been tracked for a second.\n"
            "Models trained with few no-hand frames (WITA) can score an empty\n"
            "input as writing. p(writing) still shows the model's own output.")
        self.guard_check.toggled.connect(self._on_guard_toggled)
        self.log_check = QCheckBox("Log session to CSV")
        self.log_check.setChecked(True)
        self.video_check = QCheckBox("Save video")
        self.video_check.setChecked(False)
        self.video_check.setToolTip(
            "Save the raw camera stream beside the CSV log, for annotating in\n"
            "the data collector and scoring live accuracy. Video frame k is log\n"
            "frame_index k+1; true capture times go to a _timestamps.csv.\n"
            "Saved unmirrored, exactly as the model saw it.")
        self.trail_check = QCheckBox("Pen trail")
        self.trail_check.setChecked(True)
        self.trail_check.setToolTip(
            "Draw the index fingertip's path while the state is WRITING.\n"
            "The pen lifts whenever the state leaves writing, so the trail\n"
            "shows exactly what the detector thinks was written. A fist\n"
            "(eraser gesture) or Clear trail wipes it.")
        self.clear_trail_button = QPushButton("Clear trail")
        self.clear_trail_button.clicked.connect(self.trail.clear)

        self.latency_label = QLabel("—")
        self.latency_label.setStyleSheet("font-family:monospace")
        self.detection_label = QLabel("—")
        self.detection_label.setWordWrap(True)
        self.detection_label.setStyleSheet("color:#b71c1c")

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._toggle)

        model_group = QGroupBox("Model")
        form = QFormLayout(model_group)
        form.addRow(self.model_box)
        form.addRow("Operating point", self.threshold_label)
        form.addRow("Offline (LOPO)", self.offline_label)

        settings = QGroupBox("Settings")
        sform = QFormLayout(settings)
        sform.addRow("Target hand", self.hand_box)
        sform.addRow(self.smoothing_check)
        sform.addRow(self.eraser_check)
        sform.addRow(self.guard_check)
        sform.addRow(self.trail_check, self.clear_trail_button)
        sform.addRow(self.log_check, self.video_check)

        perf = QGroupBox("Performance")
        pform = QFormLayout(perf)
        pform.addRow(self.latency_label)

        side = QVBoxLayout()
        side.addWidget(self.state_label)
        side.addWidget(self.prob_label)
        side.addWidget(model_group)
        side.addWidget(settings)
        side.addWidget(perf)
        side.addWidget(self.detection_label)
        side.addStretch(1)
        side.addWidget(self.start_button)

        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(340)

        layout = QHBoxLayout()
        layout.addWidget(self.video, 1)
        layout.addWidget(panel)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self._model_changed(0)

    def _current_identity(self):
        return self.model_box.currentData()

    @Slot(int)
    def _model_changed(self, _index: int):
        identity = self._current_identity()
        if identity is None:
            return
        if identity.is_recurrent:
            self.model_box.setToolTip(
                "Window output is the state of the NEWEST frame (last-frame labels)"
                if self.spec.window_label == "last" else
                "Window output describes roughly the MIDDLE of the window — "
                "half a window behind real time (majority labels, older run)")
        info = self.spec.threshold_for(identity.stem)
        if info:
            self.threshold_label.setText(
                f"{info.recommended:.3f}  (fitted; across folds "
                f"{info.fold_min:.2f}–{info.fold_max:.2f})")
            self.offline_label.setText(
                f"F1 {100 * (info.f1_writing_mean or 0):.1f}%"
                if info.f1_writing_mean else "—")
        else:
            self.threshold_label.setText(
                f"{self.spec.fallback_threshold:.2f} — NOT fitted; the trainer "
                "warns this performs measurably worse")
            self.offline_label.setText("—")
        if self.pipeline and self.thread:
            self.pipeline.swap_model(
                LoadedModel(identity, self.spec),
                smoothing=self.smoothing_check.isChecked())

    def _on_guard_toggled(self, on: bool):
        if self.pipeline:
            self.pipeline.no_hand_guard = on

    # ------------------------------------------------------------ control --
    def _toggle(self):
        if self.thread:
            self._stop()
        else:
            self._start()

    def _start(self):
        self.trail.clear()
        identity = self._current_identity()
        try:
            model = LoadedModel(identity, self.spec)
        except Exception as e:
            QMessageBox.critical(self, "Model failed to load", str(e))
            return

        self.landmarker = HandLandmarker(target_hand=self.hand_box.currentText())
        try:
            self.landmarker.__enter__()
        except FileNotFoundError as e:
            QMessageBox.critical(self, "Landmarker missing", str(e))
            return

        # No aspect here: the pipeline reads it off every frame it receives,
        # so any camera resolution — including one the driver silently
        # substitutes — is corrected with the size actually delivered
        try:
            self.pipeline = InferencePipeline(
                model, self.spec, self.landmarker,
                smoothing=self.smoothing_check.isChecked(),
                eraser=self.eraser_check.isChecked(),
                no_hand_guard=self.guard_check.isChecked())
        except SpecError as e:
            self.landmarker.__exit__(None, None, None)
            self.landmarker = None
            QMessageBox.critical(self, "Spec and app disagree", str(e))
            return

        self.log = None
        if self.log_check.isChecked():
            self.log = SessionLog.create(Path("logs")).open()

        # The video takes the log's name, so the pair is unmistakable; without
        # a log it gets a timestamped name of its own
        self.recorder = None
        if self.video_check.isChecked():
            stem = (self.log.path.with_suffix("") if self.log
                    else SessionLog.create(Path("logs")).path.with_suffix(""))
            self.recorder = VideoRecorder(stem)

        self.thread = CaptureThread(self.pipeline, self.camera_index)
        self.thread.log = self.log
        self.thread.recorder = self.recorder
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.failed.connect(self._on_failure)
        self.thread.start()
        self.start_button.setText("Stop")
        self.hand_box.setEnabled(False)
        self.video_check.setEnabled(False)

    def _stop(self):
        if self.thread:
            self.thread.stop()
            self.thread = None
        if self.landmarker:
            self.landmarker.__exit__(None, None, None)
            self.landmarker = None
        messages = []
        if self.log:
            self.log.close()
            messages.append(f"Logged {self.log.rows:,} frames to {self.log.path}")
            self.log = None
        if self.recorder:
            self.recorder.close()          # flushes every queued frame
            if self.recorder.error:
                QMessageBox.warning(self, "Video recording", self.recorder.error)
            messages.append(f"saved {self.recorder.frames:,} video frames to "
                            f"{self.recorder.path}")
            self.recorder = None
        if messages:
            self.statusBar().showMessage("; ".join(messages), 10000)
        self.start_button.setText("Start")
        self.hand_box.setEnabled(True)
        self.video_check.setEnabled(True)

    @Slot(str)
    def _on_failure(self, message: str):
        self._stop()
        QMessageBox.warning(self, "Capture stopped", message)

    # ------------------------------------------------------------ display --
    @Slot(object, object)
    def _on_frame(self, result, bgr):
        display = cv2.flip(bgr, 1)          # mirror for the user only
        self.trail.update(result.state, result.landmarks)
        if self.trail_check.isChecked():
            self.trail.draw(display)
        if result.landmarks is not None:
            self._draw_skeleton(display, result.landmarks)
        image = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape
        self.video.setPixmap(QPixmap.fromImage(
            QImage(image.data, w, h, 3 * w, QImage.Format_RGB888)
        ).scaled(self.video.width(), self.video.height(),
                 Qt.KeepAspectRatio, Qt.SmoothTransformation))

        warm = self.pipeline.warmup_remaining if self.pipeline else 0
        label = (f"filling window ({warm} frames)" if result.state == WARMUP
                 else result.state.replace("_", " "))
        self.state_label.setText(label.upper())
        self.state_label.setStyleSheet(
            "font-size:26px;font-weight:600;color:white;padding:10px;"
            f"border-radius:6px;background:{STATE_COLOUR.get(result.state, '#455a64')}")
        self.prob_label.setText(
            "p(writing) —" if result.probability is None
            else f"p(writing) {result.probability:.3f}"
                 f"   ·   raw {'yes' if result.raw_decision else 'no'}"
                 + ("   ·   no hand → held off" if result.no_hand_guard else ""))

        self._fps_times.append(result.timestamp_s)
        self._fps_times = self._fps_times[-30:]
        span = (self._fps_times[-1] - self._fps_times[0]) or 1e-9
        fps = (len(self._fps_times) - 1) / span if len(self._fps_times) > 1 else 0
        t = result.timings_ms
        h, w = bgr.shape[:2]
        clock = (f"{result.clock_mode} → {self.spec.target_fps:g} Hz"
                 if self.spec.target_fps else "native rate (v2 spec)")
        self.latency_label.setText(
            f"landmarks   {t.get('landmarks', 0):6.1f} ms\n"
            f"preprocess  {t.get('preprocess', 0):6.1f} ms\n"
            f"inference   {t.get('inference', 0):6.1f} ms\n"
            f"total       {result.total_ms:6.1f} ms\n"
            f"fps         {fps:6.1f}\n"
            f"frame       {w}×{h} (aspect {w / h:.3f})\n"
            f"clock       {clock}\n"
            f"hand        {result.handedness or '—'}"
            + (" (mirrored)" if result.handedness == "Left"
               and self.spec.mirror_left_hands else ""))

        warning = self.landmarker.stats.warning() if self.landmarker else None
        self.detection_label.setText(warning or "")

    @staticmethod
    def _draw_skeleton(display, xyz):
        h, w, _ = display.shape
        # Landmarks are in the unmirrored frame; the display is mirrored
        points = [(int((1.0 - p[0]) * w), int(p[1] * h)) for p in xyz]
        for a, b in CONNECTIONS:
            cv2.line(display, points[a], points[b], (0, 220, 120), 2)
        for point in points:
            cv2.circle(display, point, 3, (255, 255, 255), -1)

    def closeEvent(self, event):
        self._stop()
        super().closeEvent(event)


def default_models_dir() -> Path | None:
    # Models bundled with the app win, so a copy runs on another computer
    bundled = Path(__file__).resolve().parent / "models"
    if (bundled / "inference_spec.json").exists():
        return bundled
    reports = Path(__file__).resolve().parents[1] / "airwrite_trainer" / "reports"
    runs = sorted((p for p in reports.glob("run_*") if (p / "models").is_dir()),
                  reverse=True)
    for run in runs:
        if (run / "models" / "inference_spec.json").exists():
            return run / "models"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=None,
                        help="a trainer run's models/ folder (default: this "
                             "app's models/ if it has a spec, else the newest "
                             "trainer run with one)")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    models_dir = args.models or default_models_dir()
    if models_dir is None:
        print("No trainer run with an inference_spec.json found. Export one:\n"
              "    cd ../airwrite_trainer && "
              "CUDA_VISIBLE_DEVICES= venv/bin/python export_onnx.py "
              "reports/run_<timestamp>")
        return 1

    app = QApplication(sys.argv)
    try:
        window = MainWindow(models_dir, args.camera)
    except SpecError as e:
        QMessageBox.critical(None, "Cannot start", str(e))
        return 1
    window.resize(1120, 620)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
