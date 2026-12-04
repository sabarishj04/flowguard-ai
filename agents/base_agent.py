"""
FlowGuard AI - Base Agent
All specialised agents inherit from BaseAgent and return standardised dicts.
"""

from datetime import datetime, timezone


class BaseAgent:
    def __init__(self, name: str):
        self.name = name

    def _build_output(
        self,
        status: str,
        findings: list[str],
        recommendations: list[str],
        evidence: dict,
        processing_logic: str = "Rule-based deterministic evaluation",
        explanation: str = "",
    ) -> dict:
        return {
            "agent_name": self.name,
            "status": status,
            "processing_logic": processing_logic,
            "findings": findings,
            "recommendations": recommendations,
            "explanation": explanation or (findings[0] if findings else ""),
            "evidence": evidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def analyze(self, traffic_data: dict) -> dict:
        raise NotImplementedError("Subclasses must implement analyze(traffic_data).")
