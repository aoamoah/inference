"""Save the live camera stream, frame-aligned with the session log.

Purpose: to score live behaviour against ground truth. The saved video is
annotated in the data collector exactly like any other recording, and its
labels are then matched to the session log row by row:

    video frame k (0-based, as the collector numbers it)  ==  log frame_index k+1

That identity holds because every camera frame the pipeline processes is
written, in order, and nothing else is. Frames are saved UNMIRRORED, exactly
as the model saw them; mirroring is a display-only step.

A camera does not run at a fixed rate, so a container frame rate cannot
describe the timing. Each frame's capture time is therefore written to a
sidecar CSV (`<stem>_timestamps.csv`: frame_index, timestamp_ms), on the same
clock as the session log's session_time_s. Offline replay through the trainer
must use these times, not the container's nominal rate.

Encoding runs on a background thread so that recording never slows the
capture loop or distorts the latency figures the app reports.
"""

from __future__ import annotations

import csv
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

# Motion-JPEG keeps each frame intra-coded: no inter-frame prediction to blur
# a fast fingertip, so the landmarks the collector extracts from the saved
# file stay close to those the live landmarker saw
FOURCC = "MJPG"
SUFFIX = ".avi"
NOMINAL_FPS = 30.0          # container metadata only; true timing is in the CSV


class VideoRecorder:
    """Background writer: `write` never blocks on encoding."""

    def __init__(self, stem: str | Path):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        self.path = stem.with_suffix(SUFFIX)
        self.timestamps_path = stem.with_name(stem.name + "_timestamps.csv")
        self.frames = 0
        self.error: str | None = None
        self._queue: queue.Queue = queue.Queue()
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self._ts_file = open(self.timestamps_path, "w", newline="")
        self._ts = csv.writer(self._ts_file)
        self._ts.writerow(["frame_index", "timestamp_ms"])
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, bgr: np.ndarray, frame_index: int, timestamp_s: float) -> None:
        """Queue one frame. Copied, because the caller reuses its buffer."""
        self._queue.put((bgr.copy(), int(frame_index), float(timestamp_s)))

    def close(self) -> None:
        """Flush every queued frame, then release the file."""
        self._queue.put(None)
        self._thread.join()
        if self._writer is not None:
            self._writer.release()
        self._ts_file.close()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self.error:
                continue                    # drain, but stop writing
            bgr, frame_index, timestamp_s = item
            h, w = bgr.shape[:2]
            if self._writer is None:
                self._size = (w, h)
                self._writer = cv2.VideoWriter(
                    str(self.path), cv2.VideoWriter_fourcc(*FOURCC),
                    NOMINAL_FPS, self._size)
                if not self._writer.isOpened():
                    self.error = f"could not open {self.path} for writing"
                    continue
            if (w, h) != self._size:
                # A container holds one size; a resolution change mid-session
                # would silently break the frame-index alignment, so stop
                self.error = (f"camera changed size mid-session ({self._size} "
                              f"to {(w, h)}); recording stopped at frame "
                              f"{self.frames}")
                continue
            self._writer.write(bgr)
            self._ts.writerow([frame_index, int(round(timestamp_s * 1000))])
            self.frames += 1
