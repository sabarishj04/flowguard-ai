"""
FlowGuard AI - Vehicle Tracking Module
Maintains persistent vehicle IDs across frames when tracking is available.
"""

import numpy as np


class SimpleCentroidTracker:
    """Lightweight fallback centroid tracker when external trackers are unavailable."""

    def __init__(self, max_distance: float = 60.0):
        self.next_id = 1
        self.objects: dict[int, tuple[float, float]] = {}
        self.max_distance = max_distance

    def update(self, detections: list[dict]) -> list[dict]:
        updated = []
        new_objects: dict[int, tuple[float, float]] = {}
        for det in detections:
            x1, y1, x2, y2 = det["bounding_box"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best_id = None
            best_dist = self.max_distance
            for oid, (ox, oy) in self.objects.items():
                dist = float(np.hypot(cx - ox, cy - oy))
                if dist < best_dist:
                    best_dist = dist
                    best_id = oid
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
            new_objects[best_id] = (cx, cy)
            det_copy = dict(det)
            det_copy["vehicle_id"] = best_id
            updated.append(det_copy)
        self.objects = new_objects
        return updated


def initialize_tracker() -> SimpleCentroidTracker | None:
    """Initialise vehicle tracker."""
    return SimpleCentroidTracker()


def track_detections(
    detections: list[dict],
    frame: np.ndarray | None = None,
    tracker: SimpleCentroidTracker | None = None,
) -> tuple[list[dict], bool]:
    """
    Attach persistent vehicle_id to detections.
    Returns (tracked_detections, is_tracking_active).
    If tracker is None, returns (detections, False) so callers label counts as observations.
    """
    if tracker is None:
        return detections, False
    return tracker.update(detections), True


def get_active_tracks(tracker: SimpleCentroidTracker | None) -> list[int]:
    """Return currently active track IDs."""
    if tracker is None:
        return []
    return list(tracker.objects.keys())
