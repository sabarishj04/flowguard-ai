"""
FlowGuard AI - Validation Script
Runs the vehicle detection, tracking, and counting pipeline on assets/sample_traffic.mp4.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from modules.video_processor import open_video, read_frame, release_video
from modules.video_input import get_video_metadata
from modules.vehicle_detection import load_detection_model, detect_and_track_vehicles
from modules.vehicle_tracking import initialize_tracker, track_detections
from modules.vehicle_counting import count_directional_crossings


def run_validation(video_path: Path, manual_gt: int | None = None, max_frames: int = 45) -> dict:
    model = load_detection_model()
    if getattr(model, "predictor", None) and getattr(model.predictor, "trackers", None):
        model.predictor.trackers[0].reset()
    meta = get_video_metadata(video_path)
    orig_fps = max(1.0, float(meta.get("fps", 25.0)))
    sample_step = max(1, round(orig_fps / 10.0))

    cap = open_video(str(video_path))
    tracker = initialize_tracker(processing_fps=10.0, min_frames=3)
    crossed_ids: set[int] = set()
    seen_ids: set[int] = set()
    unique_classes: dict[int, str] = {}
    dups_prevented = 0
    idx = 0
    processed = 0
    line_y = None

    while True:
        ret, frame = read_frame(cap)
        if not ret or frame is None or processed >= max_frames:
            break
        if line_y is None:
            line_y = int(frame.shape[0] * 0.6)
        if idx % sample_step == 0:
            dets = detect_and_track_vehicles(frame, model)
            dets, _ = track_detections(dets, frame, tracker, counted_ids=crossed_ids)
            _, step_dups = count_directional_crossings(
                dets, tracker.prev_objects, line_y, crossed_ids, "down", tracker.recently_lost_counted
            )
            dups_prevented += step_dups
            for d in dets:
                if not d.get("eligible", True):
                    continue
                vid = d.get("vehicle_id")
                if vid is not None:
                    seen_ids.add(vid)
                    unique_classes[vid] = d.get("class_name", "car")
            processed += 1
        idx += 1
    release_video(cap)

    class_counts = {c: 0 for c in config.SUPPORTED_VEHICLE_CATEGORIES}
    for c in unique_classes.values():
        if c in class_counts:
            class_counts[c] += 1

    total = len(seen_ids)
    print(f"Total Unique Tracked: {total}")
    print(f"Line-Crossed Counted: {len(crossed_ids)}")
    print(f"Count per Class: {class_counts}")
    print(f"Duplicates Prevented: {dups_prevented}")
    if manual_gt and manual_gt > 0:
        acc = max(0.0, (1.0 - abs(total - manual_gt) / manual_gt) * 100.0)
        print(f"Accuracy vs Manual ({manual_gt}): {acc:.2f}%")
    return {"total": total, "crossed": len(crossed_ids), "classes": class_counts, "dups_prevented": dups_prevented}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=str(config.ASSETS_DIR / "sample_traffic.mp4"))
    parser.add_argument("--manual", type=int, default=None)
    args = parser.parse_args()
    run_validation(Path(args.video), manual_gt=args.manual)
