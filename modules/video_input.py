"""
FlowGuard AI - Video Input Module
Handles video upload saving, format/readability validation, and metadata extraction.
"""

import os
import tempfile
from pathlib import Path
import cv2
import config


def _save_temp_file(uploaded_file) -> str:
    """Save a Streamlit UploadedFile or file-like object to a temporary file."""
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


def validate_video(file) -> tuple[bool, str]:
    """
    Validate that the uploaded file is a supported, readable video with >= 1 frame.
    Returns (is_valid, message).
    """
    if file is None:
        return False, "No video file provided."

    ext = Path(file.name).suffix.lower()
    if ext not in config.SUPPORTED_VIDEO_EXTENSIONS:
        return False, f"Unsupported format '{ext}'. Supported: {', '.join(config.SUPPORTED_VIDEO_EXTENSIONS)}"

    tmp_path = None
    try:
        tmp_path = _save_temp_file(file)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return False, "Unable to open video stream. The file may be corrupted."
        ret, _ = cap.read()
        cap.release()
        if not ret:
            return False, "Video contains no readable frames."
        return True, "Video validated successfully."
    except Exception as exc:
        return False, f"Video validation failed: {exc}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_uploaded_video(file) -> str:
    """
    Validate and persist an uploaded video to a temporary path for processing.
    Raises ValueError if validation fails.
    """
    is_valid, msg = validate_video(file)
    if not is_valid:
        raise ValueError(msg)
    return _save_temp_file(file)


def get_video_metadata(file_or_path) -> dict:
    """
    Extract fps, width, height, frame_count, and duration_sec from a video path or UploadedFile.
    """
    cleanup = False
    if isinstance(file_or_path, (str, Path)):
        video_path = str(file_or_path)
    else:
        video_path = _save_temp_file(file_or_path)
        cleanup = True

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError("Cannot open video to extract metadata.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0
        return {
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
        }
    finally:
        if cleanup and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass
