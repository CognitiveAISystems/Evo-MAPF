# Modified for Evo-MAPF.
from dataclasses import dataclass, field
from typing import Any, Dict, Union


@dataclass
class EvaluationResult:
    """
    Result of program evaluation containing both metrics and optional artifacts
    """

    metrics: Dict[str, float]
    artifacts: Dict[str, Union[str, bytes]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, metrics: Dict[str, float]) -> "EvaluationResult":
        raw_artifacts = metrics.get("artifacts", {}) if isinstance(metrics, dict) else {}
        artifacts = raw_artifacts if isinstance(raw_artifacts, dict) else {}
        numeric_metrics = {
            key: value
            for key, value in metrics.items()
            if key != "artifacts"
        }
        return cls(metrics=numeric_metrics, artifacts=artifacts)

    def to_dict(self) -> Dict[str, Any]:
        result = dict(self.metrics)
        if self.artifacts:
            result["artifacts"] = self.artifacts
        return result
