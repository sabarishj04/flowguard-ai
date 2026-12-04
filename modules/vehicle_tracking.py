"""
FlowGuard AI - Vehicle Tracking Module
Maintains persistent vehicle IDs across frames with occlusion buffer and trajectories.
"""

import numpy as np


class SimpleCentroidTracker:
    """Persistent centroid tracker with occlusion buffer and trajectory history."""

    def __init__(self, max_distance: float = 75.0, max_age: int = 8):
        self.next_id = 1
        self.objects: dict[int, tuple[float, float]] = {}
        self.prev_objects: dict[int, tuple[float, float]] = {}
        self.missing_age: dict[int, int] = {}
        self.trajectories: dict[int, list[tuple[int, int]]] = {}
        self.max_distance = max_distance
        self.max_age = max_age

    def update(self, detections: list[dict]) -> list[dict]:
        updated = []
        matched_ids: set[int] = set()
        self.prev_objects = dict(self.objects)

        for det in detections:
            x1, y1, x2, y2 = det["bounding_box"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best_id = None
            best_dist = self.max_distance
            for oid, (ox, oy) in self.objects.items():
                if oid in matched_ids:
                    continue
                dist = float(np.hypot(cx - ox, cy - oy))
                if dist < best_dist:
                    best_dist = dist
                    best_id = oid

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1

            matched_ids.add(best_id)
            self.objects[best_id] = (cx, cy)
            self.missing_age[best_id] = 0
            traj = self.trajectories.setdefault(best_id, [])
            traj.append((int(cx), int(cy)))
            if len(traj) > 20:
                traj.pop(0)

            det_copy = dict(det)
            det_copy["vehicle_id"] = best_id
            updated.append(det_copy)

        # Age unmatched tracks and drop only after max_age
        for oid in list(self.objects.keys()):
            if oid not in matched_ids:
                self.missing_age[oid] = self.missing_age.get(oid, 0) + 1
                if self.missing_age[oid] > self.max_age:
                    del self.objects[oid]
                    del self.missing_age[oid]

        return updated


def initialize_tracker(max_distance: float = 75.0, max_age: int = 8) -> SimpleCentroidTracker:
    """Initialise persistent vehicle tracker."""
    return SimpleCentroidTracker(max_distance=max_distance, max_age=max_age)


def track_detections(
    detections: list[dict],
    frame: np.ndarray | None = None,
    tracker: SimpleCentroidTracker | None = None,
) -> tuple[list[dict], bool]:
    """Attach persistent vehicle_id to detections."""
    if tracker is None:
        return detections, False
    return tracker.update(detections), True


def get_active_tracks(tracker: SimpleCentroidTracker | None) -> list[int]:
    """Return currently active track IDs."""
    if tracker is None:
        return []
    return list(tracker.objects.keys())
