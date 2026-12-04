"""
FlowGuard AI - Vehicle Tracking Module
Manages persistent ByteTrack IDs, time-based track lifetime, min-3-frames rule,
confidence-weighted class voting, and bus-vs-car size sanity checks.
"""

import statistics
import numpy as np

# Named constants for bus-vs-car/truck size sanity check
BUS_MIN_CAR_AREA_RATIO = 1.8
CAR_SIMILAR_Y_BAND_PX = 80.0


class TrackStateManager:
    """Tracks persistent IDs, bottom-center points, trajectories, and class votes."""

    def __init__(self, processing_fps: float = 10.0, min_frames: int = 3):
        self.max_age = max(1, int(1.5 * max(1.0, processing_fps)))
        self.min_frames = min_frames
        self.objects: dict[int, tuple[float, float]] = {}
        self.prev_objects: dict[int, tuple[float, float]] = {}
        self.seen_frames: dict[int, int] = {}
        self.missing_age: dict[int, int] = {}
        self.trajectories: dict[int, list[tuple[int, int]]] = {}
        self.class_votes: dict[int, dict[str, float]] = {}
        self.car_areas_by_y: list[tuple[float, float]] = []
        self.recently_lost_counted: list[tuple[tuple[float, float], int]] = []
        self.frame_idx = 0

    def reset(self) -> None:
        self.__init__(processing_fps=max(1.0, self.max_age / 1.5), min_frames=self.min_frames)

    def update(self, detections: list[dict], counted_ids: set[int] | None = None) -> list[dict]:
        self.frame_idx += 1
        self.prev_objects = dict(self.objects)
        active_ids: set[int] = set()
        updated: list[dict] = []

        for det in detections:
            vid = det.get("vehicle_id")
            if vid is None:
                continue
            x1, y1, x2, y2 = det["bounding_box"]
            cx, by = (x1 + x2) / 2.0, float(y2)
            area = float(max(1, (x2 - x1) * (y2 - y1)))
            cls_name = det.get("class_name", "car")
            conf = float(det.get("confidence", 0.5))

            if cls_name == "car":
                self.car_areas_by_y.append((by, area))
                if len(self.car_areas_by_y) > 100:
                    self.car_areas_by_y.pop(0)

            active_ids.add(vid)
            self.objects[vid] = (cx, by)
            self.missing_age[vid] = 0
            self.seen_frames[vid] = self.seen_frames.get(vid, 0) + 1

            votes = self.class_votes.setdefault(vid, {})
            votes[cls_name] = votes.get(cls_name, 0.0) + conf

            traj = self.trajectories.setdefault(vid, [])
            traj.append((int(cx), int(by)))
            if len(traj) > 20:
                traj.pop(0)

            det_copy = dict(det)
            det_copy["class_name"] = self.get_majority_class(vid, area, by)
            det_copy["eligible"] = self.seen_frames[vid] >= self.min_frames
            updated.append(det_copy)

        for oid in list(self.objects.keys()):
            if oid not in active_ids:
                self.missing_age[oid] = self.missing_age.get(oid, 0) + 1
                if self.missing_age[oid] > self.max_age:
                    if counted_ids and oid in counted_ids:
                        self.recently_lost_counted.append((self.objects[oid], self.frame_idx))
                    del self.objects[oid]
                    del self.missing_age[oid]

        self.recently_lost_counted = [
            (pt, fidx) for pt, fidx in self.recently_lost_counted if (self.frame_idx - fidx) <= self.max_age
        ]
        return updated

    def get_majority_class(self, vid: int, box_area: float = 0.0, y_pos: float = 0.0) -> str:
        votes = self.class_votes.get(vid, {})
        if not votes:
            return "car"
        best_cls = max(votes, key=votes.get)
        if best_cls == "bus" and box_area > 0 and self.car_areas_by_y:
            nearby_cars = [a for y, a in self.car_areas_by_y if abs(y - y_pos) <= CAR_SIMILAR_Y_BAND_PX]
            if nearby_cars:
                med_car = statistics.median(nearby_cars)
                if box_area < BUS_MIN_CAR_AREA_RATIO * med_car:
                    return "truck" if votes.get("truck", 0.0) > 0 else "car"
        return best_cls


def initialize_tracker(processing_fps: float = 10.0, min_frames: int = 3) -> TrackStateManager:
    """Initialise TrackStateManager."""
    return TrackStateManager(processing_fps=processing_fps, min_frames=min_frames)


def track_detections(
    detections: list[dict],
    frame: np.ndarray | None = None,
    tracker: TrackStateManager | None = None,
    counted_ids: set[int] | None = None,
) -> tuple[list[dict], bool]:
    if tracker is None:
        return detections, False
    return tracker.update(detections, counted_ids=counted_ids), True


def get_active_tracks(tracker: TrackStateManager | None) -> list[int]:
    if tracker is None:
        return []
    return list(tracker.objects.keys())
