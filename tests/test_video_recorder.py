"""The saved video must stay frame-aligned with the session log."""

import csv

import cv2
import numpy as np

from airwrite_live.recorder import VideoRecorder


def _frame(i, w=320, h=240):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, str(i), (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    return img


def test_every_frame_written_in_order(tmp_path):
    rec = VideoRecorder(tmp_path / "session_x")
    times = [0.0, 0.041, 0.075, 0.120, 0.161, 0.199]    # an uneven camera clock
    for i in range(60):
        rec.write(_frame(i), frame_index=i + 1, timestamp_s=i * 0.04 + times[i % 6] / 100)
    rec.close()
    assert rec.error is None and rec.frames == 60

    cap = cv2.VideoCapture(str(rec.path))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == 60                    # video frame k  <->  log row k+1

    rows = list(csv.DictReader(open(rec.timestamps_path)))
    assert [int(r["frame_index"]) for r in rows] == list(range(1, 61))
    stamps = [int(r["timestamp_ms"]) for r in rows]
    assert stamps == sorted(stamps)


def test_size_change_stops_rather_than_misaligns(tmp_path):
    rec = VideoRecorder(tmp_path / "session_y")
    for i in range(5):
        rec.write(_frame(i), i + 1, i * 0.033)
    rec.write(_frame(5, w=640, h=480), 6, 0.2)
    rec.write(_frame(6), 7, 0.23)
    rec.close()
    assert rec.frames == 5 and "changed size" in rec.error
    assert len(list(csv.DictReader(open(rec.timestamps_path)))) == 5
