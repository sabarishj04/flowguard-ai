"""
FlowGuard AI - Video Processor Module
Sequential frame reader with configurable frame skipping.
"""

from typing import Callable
import cv2
import numpy as np


def open_video(video_path: str) -> cv2.VideoCapture:
    """Open a video file for sequential reading."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")
    return cap


def read_frame(cap: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
    """Read the next frame safely."""
    if cap is None or not cap.isOpened():
        return False, None
    ret, frame = cap.read()
    if not ret or frame is None:
        return False, None
    return True, frame


def release_video(cap: cv2.VideoCapture) -> None:
    """Release an open VideoCapture resource."""
    if cap is not None:
        cap.release()


def process_video_frames(
    video_path: str,
    callback: Callable[[int, np.ndarray], None],
    frame_skip: int = 2,
) -> int:
    """
    Process video frames sequentially without loading the entire video into memory.
    Returns the number of frames passed to callback.
    """
    cap = open_video(video_path)
    processed = 0
    frame_idx = 0
    step = max(1, int(frame_skip))
    try:
        while True:
            ret, frame = read_frame(cap)
            if not ret:
                break
            if frame_idx % step == 0:
                callback(frame_idx, frame)
                processed += 1
            frame_idx += 1
    finally:
        release_video(cap)
    return processed
