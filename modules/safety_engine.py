"""
FlowGuard AI - Safety Engine
Deterministic safety rule validation for proposed traffic recommendations.
"""

from datetime import datetime, timezone
import config


def validate_recommendation(recommendation: dict, safety_rules: dict | None = None) -> dict:
    """
    Validate a proposed recommendation against deterministic safety rules.
    Returns APPROVED, REJECTED, or HUMAN_REVIEW.
    """
    rules = safety_rules or config.SAFETY_RULES
    rules_checked = []
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Missing traffic measurements check
    if recommendation.get("missing_metrics"):
        rules_checked.append("DATA_COMPLETENESS")
        return {
            "decision": "HUMAN_REVIEW",
            "reason": "Missing traffic measurements; operator review required.",
            "rules_checked": rules_checked,
            "timestamp": now_iso,
        }
    rules_checked.append("DATA_COMPLETENESS")

    # 2. Min/Max green duration check
    green_sec = recommendation.get("proposed_green_sec", 0)
    rules_checked.append("GREEN_TIMING_BOUNDS")
    if green_sec < rules["MIN_GREEN_SEC"] or green_sec > rules["MAX_GREEN_SEC"]:
        return {
            "decision": "REJECTED",
            "reason": f"Proposed green duration ({green_sec}s) outside [{rules['MIN_GREEN_SEC']}s, {rules['MAX_GREEN_SEC']}s].",
            "rules_checked": rules_checked,
            "timestamp": now_iso,
        }

    # 3. Minimum pedestrian crossing time check
    ped_sec = recommendation.get("pedestrian_clearance_sec", 0)
    rules_checked.append("PEDESTRIAN_SAFETY")
    if ped_sec < rules["MIN_PEDESTRIAN_SEC"]:
        return {
            "decision": "REJECTED",
            "reason": f"Pedestrian clearance ({ped_sec}s) below minimum ({rules['MIN_PEDESTRIAN_SEC']}s).",
            "rules_checked": rules_checked,
            "timestamp": now_iso,
        }

    # 4. Conflicting movements check
    rules_checked.append("CONFLICT_CHECK")
    if recommendation.get("conflicting_movements", False):
        return {
            "decision": "REJECTED",
            "reason": "Conflicting signal movements detected.",
            "rules_checked": rules_checked,
            "timestamp": now_iso,
        }

    # 5. Human approval requirement
    rules_checked.append("HUMAN_APPROVAL_REQUIRED")
    if rules.get("REQUIRE_HUMAN_APPROVAL", True):
        return {
            "decision": "SAFETY_PASSED_PENDING_HUMAN",
            "reason": "Safety constraints passed; awaiting human operator approval.",
            "rules_checked": rules_checked,
            "timestamp": now_iso,
        }
    return {
        "decision": "APPROVED",
        "reason": "All deterministic safety constraints satisfied.",
        "rules_checked": rules_checked,
        "timestamp": now_iso,
    }
