"""FlowGuard AI - Agent 5: Safety Agent."""

from agents.base_agent import BaseAgent
from modules.safety_engine import validate_recommendation


class SafetyAgent(BaseAgent):
    def __init__(self):
        super().__init__("SafetyAgent")

    def validate(self, recommendation: dict, safety_rules: dict | None = None) -> dict:
        verdict = validate_recommendation(recommendation, safety_rules)
        return self._build_output(
            verdict["decision"],
            [verdict["reason"]],
            [],
            verdict,
        )
