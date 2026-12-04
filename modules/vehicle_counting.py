"""
FlowGuard AI - Vehicle Counting Module
Aggregates detections into total, category-wise, and 4-lane ROI counts.
"""

import cv2
import numpy as np
import config


def count_vehicles(detections: list[dict]) -> int:
    """Return total number of detected vehicles."""
    return len(detections)


def count_by_category(detections: list[dict]) -> dict[str, int]:
    """Count detected vehicles by supported category (car, bus, truck, motorcycle, auto-rickshaw)."""
    counts = {name: 0 for name in config.SUPPORTED_VEHICLE_CATEGORIES}
    for det in detections:
        cls_name = det.get("class_name")
        if cls_name in counts:
            counts[cls_name] += 1
    return counts


def count_by_lane(
    detections: list[dict],
    lane_regions: dict[str, list[tuple[int, int]]] | None,
) -> dict[str, int]:
    """
    Count vehicles per configured lane polygon (North, South, East, West).
    If lane_regions is empty or None, returns {} without fabricating lane counts.
    """
    if not lane_regions:
        return {}

    lane_counts = {lane: 0 for lane in lane_regions}
    for det in detections:
        x1, y1, x2, y2 = det["bounding_box"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        for lane_name, polygon in lane_regions.items():
            pts = np.array(polygon, dtype=np.int32)
            if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                lane_counts[lane_name] += 1
                det["lane"] = lane_name
                break
    return lane_counts


def update_unique_vehicle_counts(tracks: list[dict], seen_ids: set[int]) -> int:
    """Update seen_ids set with tracked vehicle_ids and return total unique count."""
    for trk in tracks:
        vid = trk.get("vehicle_id")
        if vid is not None:
            seen_ids.add(vid)
    return len(seen_ids)


def count_line_crossings(
    tracks: list[dict],
    line_y: int,
    crossed_ids: set[int],
) -> int:
    """Count unique tracked vehicles whose centroid crosses or passes line_y."""
    for trk in tracks:
        vid = trk.get("vehicle_id")
        if vid is None or vid in crossed_ids:
            continue
        x1, y1, x2, y2 = trk["bounding_box"]
        cy = (y1 + y2) / 2.0
        if cy >= line_y:
            crossed_ids.add(vid)
    return len(crossed_ids)


def estimate_queue_length(vehicle_count: int, avg_vehicle_len_m: float = 4.5, gap_m: float = 1.5) -> float:
    """Estimate queue length in meters from vehicle count."""
    return round(max(0, vehicle_count) * (avg_vehicle_len_m + gap_m), 1)


def count_directional_crossings(
    tracks: list[dict],
    prev_centroids: dict[int, tuple[float, float]],
    line_y: int,
    crossed_ids: set[int],
    direction: str = "down",
    recently_lost_counted: list[tuple[tuple[float, float], int]] | None = None,
    dup_dist_px: float = 65.0,
) -> tuple[int, int]:
    """
    Count unique eligible vehicles crossing line_y using cross-product sign change.
    Returns (total_counted, duplicates_prevented_this_step).
    """
    dups_prevented = 0
    # Horizontal line from (0, line_y) to (1000, line_y)
    lx1, ly1, lx2, ly2 = 0.0, float(line_y), 1000.0, float(line_y)

    def _side(px: float, py: float) -> float:
        return (lx2 - lx1) * (py - ly1) - (ly2 - ly1) * (px - lx1)

    for trk in tracks:
        if not trk.get("eligible", True):
            continue
        vid = trk.get("vehicle_id")
        if vid is None or vid not in prev_centroids:
            continue
        x1, y1, x2, y2 = trk["bounding_box"]
        cx, by = (x1 + x2) / 2.0, float(y2)
        px, py = prev_centroids[vid]

        s_prev = _side(px, py)
        s_curr = _side(cx, by)
        crossed = (s_prev < 0 <= s_curr) if direction == "down" else (s_prev > 0 >= s_curr)
        if crossed:
            if vid in crossed_ids:
                dups_prevented += 1
            elif recently_lost_counted and any(
                float(np.hypot(cx - lx, by - ly)) < dup_dist_px for (lx, ly), _ in recently_lost_counted
            ):
                dups_prevented += 1
            else:
                crossed_ids.add(vid)
    return len(crossed_ids), dups_prevented
