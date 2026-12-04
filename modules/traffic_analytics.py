"""
FlowGuard AI - Traffic Analytics Module
Computes density, congestion level (prototype thresholds), and standardised Traffic Snapshots.
"""

from datetime import datetime, timezone
import config


def calculate_traffic_density(
    vehicle_count: int,
    region_area: float = config.DEFAULT_REGION_AREA,
) -> float:
    """Calculate normalised traffic density (prototype metric)."""
    return round(vehicle_count / max(float(region_area), 1.0), 3)


def calculate_congestion_level(density: float) -> str:
    """
    Classify congestion level using prototype thresholds in config.CONGESTION_THRESHOLDS.
    Note: Prototype thresholds require calibration for real-world deployment.
    """
    if density < config.CONGESTION_THRESHOLDS["LOW"]:
        return "LOW"
    if density < config.CONGESTION_THRESHOLDS["MODERATE"]:
        return "MODERATE"
    if density < config.CONGESTION_THRESHOLDS["HIGH"]:
        return "HIGH"
    return "CRITICAL"


def calculate_lane_statistics(
    lane_counts: dict[str, int],
    region_area: float = config.DEFAULT_REGION_AREA / 4.0,
) -> dict[str, dict]:
    """Compute per-lane count, density, and congestion level."""
    stats: dict[str, dict] = {}
    for lane, count in lane_counts.items():
        density = calculate_traffic_density(count, region_area)
        stats[lane] = {
            "count": count,
            "density": density,
            "congestion": calculate_congestion_level(density),
        }
    return stats


def generate_traffic_summary(
    total_count: int,
    categories: dict[str, int],
    lane_counts: dict[str, int] | None = None,
    source_type: str = "UPLOADED",
    junction_id: str = config.DEFAULT_JUNCTION_ID,
) -> dict:
    """Generate a standardised Traffic Snapshot dictionary."""
    density = calculate_traffic_density(total_count)
    lane_stats = calculate_lane_statistics(lane_counts) if lane_counts else {}
    return {
        "junction_id": junction_id,
        "source_type": source_type,
        "total_vehicle_count": total_count,
        "vehicle_categories": categories,
        "lane_statistics": lane_stats,
        "congestion_level": calculate_congestion_level(density),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
