"""Unit tests for video_input and video_processor modules."""

import io
import os
import tempfile
import cv2
import numpy as np
import pytest

from modules.video_input import validate_video, get_video_metadata
from modules.video_processor import process_video_frames


class DummyUploadedFile:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getbuffer(self) -> memoryview:
        return memoryview(self._data)


def _create_sample_mp4_bytes(frames: int = 10) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        path = tmp.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, 10.0, (320, 240))
        for _ in range(frames):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            writer.write(frame)
        writer.release()
        with open(path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_validate_video_rejects_invalid_extension():
    bad_file = DummyUploadedFile("notes.txt", b"hello")
    ok, msg = validate_video(bad_file)
    assert not ok
    assert "Unsupported format" in msg


def test_validate_and_metadata_valid_mp4():
    data = _create_sample_mp4_bytes(frames=10)
    good_file = DummyUploadedFile("sample.mp4", data)
    ok, msg = validate_video(good_file)
    assert ok, msg
    meta = get_video_metadata(good_file)
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["frame_count"] == 10
