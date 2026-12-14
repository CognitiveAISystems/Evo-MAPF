"""Runtime execution for problem-local EvoMAPF agents."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional

from skydiscover.llm.llm_pool import LLMPool
from skydiscover.search.base_database import Program
from skydiscover.search.evomapf.agents import AgentRegistry, AgentSpec, AgentTrigger

logger = logging.getLogger(__name__)


class AgentExecutionError(RuntimeError):
    """Raised when a required agent must fail the current iteration."""


def is_terminal_quota_retry_error(exc: BaseException) -> bool:
    return bool(
        getattr(exc, "_skydiscover_quota_retry_exhausted", False)
        or getattr(exc, "_skydiscover_quota_retry_interrupted", False)
    )


@dataclass
class AgentContext:
    """Inputs available to a EvoMAPF agent trigger."""

    event: AgentTrigger
    child: Program
    parent: Optional[Program] = None
    code_diff: str = ""
    task_description: str = ""
    metrics_reference: str = ""
    metrics_specs: Optional[Dict[str, Dict[str, Any]]] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Result from one agent execution."""

    agent_name: str
    output_key: str
    output: Optional[Dict[str, Any]] = None
    prompt_log: Optional[Dict[str, str]] = None
    debug_log: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    failure_policy: str = "warn_and_continue"
    show_to: List[str] = field(default_factory=list)

    @property
    def failed_required(self) -> bool:
        return self.error is not None and self.failure_policy == "fail_iteration"


@dataclass(frozen=True)
class _MetricSpec:
    description: str
    decimals: int = 5
    is_primary: bool = False
    higher_is_better: bool = True
    unit: Optional[str] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    include_in_prompts: bool = True
    significant_change: Optional[float] = None
    sentinel_value: Optional[float] = None

    @classmethod
    def from_mapping(cls, data: Dict[str, Any]) -> "_MetricSpec":
        higher_is_better = bool(data.get("higher_is_better", True))
        sentinel = data.get("sentinel_value")
        if sentinel is None:
            sentinel = -100000.0 if higher_is_better else 100000.0
        return cls(
            description=str(data.get("description", "")),
            decimals=int(data.get("decimals", 5)),
            is_primary=bool(data.get("is_primary", False)),
            higher_is_better=higher_is_better,
            unit=data.get("unit"),
            lower_bound=_optional_float(data.get("lower_bound")),
            upper_bound=_optional_float(data.get("upper_bound")),
            include_in_prompts=bool(data.get("include_in_prompts", True)),
            significant_change=_optional_float(data.get("significant_change")),
            sentinel_value=_optional_float(sentinel),
        )

    def is_sentinel(self, value: float) -> bool:
        return self.sentinel_value is not None and abs(value - self.sentinel_value) < 1e-6


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


class _MetricsContext:
    """Small SkyDiscover-local equivalent of Evo-MAPF's MetricsContext."""

    def __init__(self, specs: Dict[str, _MetricSpec]):
        self.specs = specs

    @classmethod
    def from_specs_and_metrics(
        cls,
        specs: Optional[Dict[str, Dict[str, Any]]],
        *metric_maps: Optional[Dict[str, Any]],
    ) -> "_MetricsContext":
        parsed: Dict[str, _MetricSpec] = {}
        for key, data in (specs or {}).items():
            if isinstance(data, dict):
                parsed[str(key)] = _MetricSpec.from_mapping(data)

        if not parsed:
            keys: List[str] = []
            for metrics in metric_maps:
                if not metrics:
                    continue
                for key, value in metrics.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        keys.append(str(key))
            unique_keys = sorted(set(keys)) or ["combined_score"]
            primary = "combined_score" if "combined_score" in unique_keys else unique_keys[0]
            parsed = {
                key: _MetricSpec(
                    description="Task evaluation metric",
                    is_primary=(key == primary),
                    higher_is_better=True,
                    include_in_prompts=True,
                )
                for key in unique_keys
            }

        if not any(spec.is_primary for spec in parsed.values()):
            primary = "fitness" if "fitness" in parsed else "combined_score" if "combined_score" in parsed else next(iter(parsed))
            parsed[primary] = _MetricSpec(**{**parsed[primary].__dict__, "is_primary": True})
        return cls(parsed)

    def get_primary_key(self) -> str:
        for key, spec in self.specs.items():
            if spec.is_primary:
                return key
        return next(iter(self.specs))

    def prompt_keys(self) -> List[str]:
        primary_key = self.get_primary_key()
        remaining = [key for key in sorted(self.specs) if key != primary_key]
        return [key for key in [primary_key] + remaining if self.specs[key].include_in_prompts]

    def is_higher_better(self, key: str) -> bool:
        return self.specs[key].higher_is_better

    def get_description(self, key: str) -> str:
        return self.specs[key].description

    def get_bounds(self, key: str) -> Optional[tuple[float, float]]:
        spec = self.specs[key]
        if spec.lower_bound is None or spec.upper_bound is None:
            return None
        return (spec.lower_bound, spec.upper_bound)


class _MetricsFormatter:
    """Render metrics with the same shape as Evo-MAPF prompt formatting."""

    def __init__(self, context: _MetricsContext):
        self.context = context

    def _value(self, metrics: Optional[Dict[str, Any]], key: str) -> float:
        spec = self.context.specs[key]
        if metrics:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        if spec.sentinel_value is not None:
            return float(spec.sentinel_value)
        return 0.0

    def format_metrics_block(self, metrics: Optional[Dict[str, Any]]) -> str:
        if not metrics:
            return "No metrics available"

        lines: List[str] = []
        for key in self.context.prompt_keys():
            spec = self.context.specs[key]
            value = self._value(metrics, key)
            unit = spec.unit or ""
            unit_str = f" {unit}" if unit else ""
            orient = "↑" if spec.higher_is_better else "↓"
            sentinel = " [sentinel]" if spec.is_sentinel(value) and key != "is_valid" else ""
            lines.append(
                f"- {key} : {value:.{spec.decimals}f}{unit_str} "
                f"({spec.description}; {orient} better){sentinel}"
            )
        return "\n".join(lines)

    def format_delta_block(
        self,
        *,
        parent: Optional[Dict[str, Any]],
        child: Optional[Dict[str, Any]],
        include_primary: bool = False,
    ) -> str:
        primary = self.context.get_primary_key()
        keys = [key for key in self.context.prompt_keys() if include_primary or key != primary]
        rows = []

        for key in keys:
            spec = self.context.specs[key]
            parent_value = self._value(parent, key)
            child_value = self._value(child, key)
            delta = child_value - parent_value
            pct = (100.0 * delta / abs(parent_value)) if abs(parent_value) > 1e-12 else None
            higher_better = self.context.is_higher_better(key)
            orient = "↑" if higher_better else "↓"
            if delta == 0:
                impact = "no change"
            else:
                impact = "improved" if (delta > 0) == higher_better else "worsened"
            significant = float(spec.significant_change or 0.0)
            marker = "★" if significant and abs(delta) >= significant else ""
            unit = f" {spec.unit}" if spec.unit else ""
            pct_text = "—"
            if pct is not None:
                prefix = ">" if pct > 100 else "<" if pct < -100 else ""
                pct = min(max(pct, -100.0), 100.0)
                pct_text = f"{prefix}{pct:+.1f}%"
            rows.append(
                (
                    key,
                    f"{orient} better",
                    f"{parent_value:.{spec.decimals}f}{unit}",
                    f"{child_value:.{spec.decimals}f}{unit}",
                    f"{delta:+.{spec.decimals}f}{unit}",
                    pct_text,
                    f"{impact} {marker}".strip(),
                )
            )

        if not rows:
            return "N/A"

        header = (
            "| metric | direction | parent | child | Δ | %Δ | impact |\n"
            "|---|:--:|---:|---:|---:|---:|:--:|"
        )
        body = "\n".join(
            f"| {key} | {direction} | {parent_value} | {child_value} | "
            f"{delta} | {pct} | {impact} |"
            for key, direction, parent_value, child_value, delta, pct, impact in rows
        )
        return f"{header}\n{body}"

    def format_metrics_description(self) -> str:
        primary_key = self.context.get_primary_key()
        ordered_keys = [primary_key] + [key for key in self.context.prompt_keys() if key != primary_key]
        lines: List[str] = []
        for key in ordered_keys:
            spec = self.context.specs[key]
            orient = "↑" if self.context.is_higher_better(key) else "↓"
            parts = [f"{orient} better"]
            bounds = self.context.get_bounds(key)
            if bounds is not None:
                parts.append(f"[{bounds[0]}, {bounds[1]}] range")
            if spec.unit:
                parts.append(f'unit="{spec.unit}"')
            lines.append(f"- {key}: {spec.description} (" + "; ".join(parts) + ")")
        return "\n".join(lines)


class AgentRunner:
    """Dispatch one-call structured agents and validate their outputs."""

    def __init__(
        self,
        registry: AgentRegistry,
        llms: LLMPool,
        agent_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.registry = registry
        self.llms = llms
        self.agent_overrides = dict(agent_overrides or {})

    async def run_event(self, context: AgentContext) -> List[AgentResult]:
        results: List[AgentResult] = []
        for spec in self.registry.for_event(context.event, runnable_only=True):
            result = await self._run_one_call(spec, context)
            results.append(result)
            if result.failed_required:
                raise AgentExecutionError(result.error or f"Agent {spec.name} failed")
        return results

    async def _run_one_call(self, spec: AgentSpec, context: AgentContext) -> AgentResult:
        prompt: Optional[Dict[str, str]] = None
        attempts: List[Dict[str, Any]] = []
        schema: Optional[Dict[str, Any]] = None
        last_error: Optional[str] = None
        last_raw_response = ""

        try:
            inputs = self._build_inputs(spec, context)
            missing = [name for name in spec.required_inputs if not inputs.get(name)]
            if missing:
                raise ValueError(f"Missing required input(s): {', '.join(missing)}")

            prompt = self._build_prompt(spec, inputs, context)
            schema = self._load_output_schema(spec)
            if spec.structured_output_backend in {"auto", "openrouter_json_schema"}:
                output, raw_response = await self._attempt_llm_agent_call(
                    spec,
                    prompt,
                    schema,
                    mode="openrouter_json_schema",
                    attempts=attempts,
                )
                if output is not None:
                    return AgentResult(
                        agent_name=spec.name,
                        output_key=spec.output_key,
                        output=output,
                        prompt_log=prompt,
                        debug_log={"attempts": attempts},
                        failure_policy=spec.failure_policy,
                        show_to=list(spec.show_to),
                    )
                last_raw_response = raw_response
                last_error = attempts[-1].get("error") if attempts else None
                if spec.structured_output_backend == "openrouter_json_schema":
                    raise ValueError(last_error or "Native structured-output call failed")

            for retry_index in range(spec.schema_retries + 1):
                active_prompt = prompt
                if retry_index > 0 and schema is not None:
                    active_prompt = self._build_repair_prompt(
                        spec,
                        prompt,
                        schema,
                        error=last_error or "Unknown structured-output validation error",
                        raw_response=last_raw_response,
                    )
                output, raw_response = await self._attempt_llm_agent_call(
                    spec,
                    active_prompt,
                    schema,
                    mode="json_text",
                    attempts=attempts,
                )
                if output is not None:
                    return AgentResult(
                        agent_name=spec.name,
                        output_key=spec.output_key,
                        output=output,
                        prompt_log=prompt,
                        debug_log={"attempts": attempts},
                        failure_policy=spec.failure_policy,
                        show_to=list(spec.show_to),
                    )
                last_raw_response = raw_response
                last_error = attempts[-1].get("error") if attempts else None

            raise ValueError(last_error or "Agent did not produce valid structured output")
        except Exception as exc:
            if is_terminal_quota_retry_error(exc):
                raise
            message = f"{type(exc).__name__}: {exc}"
            logger.warning("EvoMAPF agent %s failed: %s", spec.name, message)
            return AgentResult(
                agent_name=spec.name,
                output_key=spec.output_key,
                prompt_log=prompt,
                debug_log={"attempts": attempts} if attempts else None,
                error=message,
                failure_policy=spec.failure_policy,
                show_to=list(spec.show_to),
            )

    def _build_inputs(self, spec: AgentSpec, context: AgentContext) -> Dict[str, Any]:
        parent = context.parent
        child = context.child
        allowed = set(spec.required_inputs) | set(spec.optional_inputs) | {
            "task_description",
            "metrics_reference",
            "metrics_specs",
        }

        child_metadata = child.metadata or {}
        parent_metadata = parent.metadata if parent else {}
        child_artifacts = self._decode_artifact_bundle(child.artifacts or {})
        parent_artifacts = self._decode_artifact_bundle((parent.artifacts or {}) if parent else {})
        mapping: Dict[str, Any] = {
            "child_program": child.solution,
            "child_metrics": child.metrics or {},
            "child_artifacts": child_artifacts,
            "child_agent_outputs": child_metadata.get("agent_outputs", {}) if isinstance(child_metadata, dict) else {},
            "parent_program": parent.solution if parent else None,
            "parent_metrics": (parent.metrics or {}) if parent else None,
            "parent_artifacts": parent_artifacts if parent else None,
            "parent_agent_outputs": parent_metadata.get("agent_outputs", {}) if isinstance(parent_metadata, dict) else {},
            "code_diff": context.code_diff,
            "evaluation_error": context.extras.get("evaluation_error"),
            "task_description": context.task_description,
            "metrics_reference": context.metrics_reference,
            "metrics_specs": context.metrics_specs,
        }
        if isinstance(child_artifacts, dict):
            mapping["map_descriptors"] = self._decode_artifact_json(child_artifacts.get("map_descriptors"))
        if isinstance(parent_artifacts, dict):
            mapping["parent_map_descriptors"] = self._decode_artifact_json(parent_artifacts.get("map_descriptors"))

        for key, value in context.extras.items():
            mapping.setdefault(key, value)

        return {key: value for key, value in mapping.items() if key in allowed and value is not None}

    @staticmethod
    def _decode_artifact_json(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return parsed

    def _decode_artifact_bundle(self, artifacts: Any) -> Any:
        if not isinstance(artifacts, dict):
            return artifacts
        decoded = dict(artifacts)
        if "map_descriptors" in decoded:
            decoded["map_descriptors"] = self._decode_artifact_json(decoded.get("map_descriptors"))
        return decoded

    def _build_prompt(
        self, spec: AgentSpec, inputs: Dict[str, Any], context: AgentContext
    ) -> Dict[str, str]:
        if spec.prompt_backend == "evomapf_insights":
            return self._build_evomapf_insights_prompt(spec, inputs, context)
        if spec.prompt_backend == "evomapf_lineage":
            return self._build_evomapf_lineage_prompt(spec, inputs, context)
        return self._build_generic_json_prompt(spec, inputs)

    def _build_generic_json_prompt(self, spec: AgentSpec, inputs: Dict[str, Any]) -> Dict[str, str]:
        system = spec.prompt_path("system").read_text()
        user_base = spec.prompt_path("user").read_text()
        payload = self._truncate_payload(inputs, spec.limits.max_prompt_chars)
        input_block = json.dumps(payload, indent=2, sort_keys=True)
        user = f"{user_base.rstrip()}\n\n# Agent Inputs\n```json\n{input_block}\n```"
        if len(user) > spec.limits.max_prompt_chars:
            user = user[: spec.limits.max_prompt_chars] + "\n... [truncated]"
        return {"system": system, "user": user}

    def _metrics_formatter(self, context: AgentContext) -> _MetricsFormatter:
        metrics_context = _MetricsContext.from_specs_and_metrics(
            context.metrics_specs,
            context.parent.metrics if context.parent else None,
            context.child.metrics,
        )
        return _MetricsFormatter(metrics_context)

    def _build_evomapf_insights_prompt(
        self, spec: AgentSpec, inputs: Dict[str, Any], context: AgentContext
    ) -> Dict[str, str]:
        formatter = self._metrics_formatter(context)
        system_template = spec.prompt_path("system").read_text().strip()
        user_template = spec.prompt_path("user").read_text().strip()
        max_insights = spec.limits.max_output_items
        system = system_template.format(
            task_description=context.task_description,
            max_insights=max_insights,
            metrics_description=formatter.format_metrics_description(),
        )
        error_section = self._format_errors(
            inputs.get("evaluation_error"), inputs.get("child_artifacts")
        )
        if error_section:
            error_section = f"**Error Analysis**: Focus on fixing or avoiding failure modes from stages:\n{error_section}"
        metrics = formatter.format_metrics_block(inputs.get("child_metrics"))
        raw_code = str(inputs.get("child_program", ""))
        fixed_user = user_template.format(
            code="",
            metrics=metrics,
            error_section=error_section,
            max_insights=max_insights,
        )
        code_budget = max(0, spec.limits.max_prompt_chars - len(fixed_user))
        user = user_template.format(
            code=self._truncate_code_for_prompt(raw_code, code_budget),
            metrics=metrics,
            error_section=error_section,
            max_insights=max_insights,
        )
        return self._enforce_prompt_limit(spec, {"system": system, "user": user})

    def _build_evomapf_lineage_prompt(
        self, spec: AgentSpec, inputs: Dict[str, Any], context: AgentContext
    ) -> Dict[str, str]:
        formatter = self._metrics_formatter(context)
        system = spec.prompt_path("system").read_text().strip()
        user_template = spec.prompt_path("user").read_text().strip()
        parent_code = str(inputs.get("parent_program", ""))
        child_code = str(inputs.get("child_program", ""))
        diff_blocks = self._compute_diff_blocks(parent_code, child_code)
        rendered_blocks = self._render_diff_blocks(diff_blocks)

        primary_key = formatter.context.get_primary_key()
        parent_metrics = inputs.get("parent_metrics") or {}
        child_metrics = inputs.get("child_metrics") or {}
        parent_value = formatter._value(parent_metrics, primary_key)
        child_value = formatter._value(child_metrics, primary_key)
        delta = child_value - parent_value
        higher_is_better = formatter.context.is_higher_better(primary_key)
        if abs(delta) <= 1e-12:
            delta_interpretation = "NO CHANGE"
        else:
            is_improvement = (delta > 0) == higher_is_better
            delta_interpretation = "IMPROVEMENT ✓" if is_improvement else "REGRESSION ✗"
        higher_is_better_text = "↑ higher is better" if higher_is_better else "↓ lower is better"

        user = user_template.format(
            task_description=context.task_description,
            metric_name=primary_key,
            metric_description=formatter.context.get_description(primary_key),
            delta=delta,
            higher_is_better_text=higher_is_better_text,
            delta_interpretation=delta_interpretation,
            parent_errors=self._format_errors(None, inputs.get("parent_artifacts")),
            child_errors=self._format_errors(
                inputs.get("evaluation_error"), inputs.get("child_artifacts")
            ),
            additional_metrics=formatter.format_delta_block(
                parent=parent_metrics, child=child_metrics, include_primary=False
            ),
            diff_blocks=rendered_blocks,
            parent_code=parent_code,
        )
        return self._enforce_prompt_limit(spec, {"system": system, "user": user})

    def _truncate_code_for_prompt(self, code: str, max_chars: int) -> str:
        if len(code) <= max_chars:
            return code
        if max_chars <= 0:
            return "\n... [code omitted to preserve metrics and errors] ..."

        marker = "\n... [code truncated to preserve metrics and errors] ...\n"
        if max_chars <= len(marker) + 2:
            return code[:max_chars]

        remaining = max_chars - len(marker)
        keep_head = max(1, remaining // 2)
        keep_tail = max(1, remaining - keep_head)
        return code[:keep_head].rstrip() + marker + code[-keep_tail:].lstrip()

    def _enforce_prompt_limit(self, spec: AgentSpec, prompt: Dict[str, str]) -> Dict[str, str]:
        user = prompt["user"]
        if len(user) > spec.limits.max_prompt_chars:
            prompt = dict(prompt)
            prompt["user"] = user[: spec.limits.max_prompt_chars] + "\n... [truncated]"
        return prompt

    def _format_errors(self, evaluation_error: Any, artifacts: Any) -> str:
        parts: List[str] = []
        if evaluation_error:
            parts.append(str(evaluation_error))
        if isinstance(artifacts, dict):
            for key in ("error", "errors", "traceback", "stderr"):
                value = artifacts.get(key)
                if value:
                    parts.append(f"{key}: {value}")
        return "\n".join(parts)

    def _compute_diff_blocks(self, parent_code: str, child_code: str) -> List[str]:
        if parent_code.strip() == child_code.strip():
            return []
        diff_lines = list(
            difflib.unified_diff(
                parent_code.strip().splitlines(),
                child_code.strip().splitlines(),
                lineterm="",
                n=3,
            )
        )
        content = [line for line in diff_lines if not line.startswith(("---", "+++"))]
        hunks: List[str] = []
        current_hunk: List[str] = []
        for line in content:
            if line.startswith("@@"):
                if current_hunk:
                    hunks.append("\n".join(current_hunk))
                current_hunk = [line]
            else:
                current_hunk.append(line)
        if current_hunk:
            hunks.append("\n".join(current_hunk))
        return hunks

    def _render_diff_blocks(self, diff_blocks: List[str]) -> str:
        if not diff_blocks:
            return "(No code differences detected)"
        return "\n\n".join(
            f"--- Block {index + 1} ---\n```diff\n{block}\n```"
            for index, block in enumerate(diff_blocks)
        )

    def _truncate_payload(self, payload: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
        # Keep prompts bounded before final formatting. Large code/artifact strings
        # are useful, but less useful than preserving every input key.
        per_string_limit = max(1000, max_chars // max(1, len(payload) * 2))
        return {key: self._truncate_value(value, per_string_limit) for key, value in payload.items()}

    def _truncate_value(self, value: Any, limit: int) -> Any:
        if isinstance(value, str):
            if len(value) <= limit:
                return value
            keep_head = max(1, limit // 2)
            keep_tail = max(1, limit - keep_head)
            return value[:keep_head] + "\n... [truncated] ...\n" + value[-keep_tail:]
        if isinstance(value, dict):
            return {str(k): self._truncate_value(v, limit) for k, v in value.items()}
        if isinstance(value, list):
            return [self._truncate_value(v, limit) for v in value[:20]]
        return value

    async def _attempt_llm_agent_call(
        self,
        spec: AgentSpec,
        prompt: Dict[str, str],
        schema: Dict[str, Any],
        *,
        mode: str,
        attempts: List[Dict[str, Any]],
    ) -> tuple[Optional[Dict[str, Any]], str]:
        call_kwargs: Dict[str, Any] = {}
        openrouter_require_parameters: Optional[bool] = None
        openrouter_sampling: Optional[str] = None
        if mode == "openrouter_json_schema":
            openrouter_require_parameters = self._openrouter_require_parameters(spec)
            openrouter_sampling = spec.openrouter_structured_output_sampling
            call_kwargs["response_format"] = self._openrouter_response_format(spec, schema)
            if openrouter_sampling == "omit":
                call_kwargs["temperature"] = None
                call_kwargs["top_p"] = None
            if openrouter_require_parameters:
                call_kwargs["extra_body"] = {"provider": {"require_parameters": True}}

        attempt_log: Dict[str, Any] = {
            "mode": mode,
            "attempt": len(attempts) + 1,
            "response_format": bool(call_kwargs.get("response_format")),
        }
        if mode == "openrouter_json_schema":
            attempt_log["openrouter_require_parameters"] = bool(openrouter_require_parameters)
            attempt_log["openrouter_structured_output_sampling"] = openrouter_sampling

        raw_response = ""
        try:
            response = await self.llms.generate(
                prompt["system"], [{"role": "user", "content": prompt["user"]}], **call_kwargs
            )
            raw_response = response.text or ""
            output = self._parse_json_response(raw_response)
            self._validate_output(spec, output, schema=schema)
            self._enforce_output_limits(spec, output)
            attempt_log["ok"] = True
            if spec.persist_raw_response_excerpt:
                attempt_log["raw_response_excerpt"] = self._raw_response_excerpt(raw_response)
            attempts.append(attempt_log)
            return output, raw_response
        except Exception as exc:
            attempt_log["ok"] = False
            attempt_log["error"] = f"{type(exc).__name__}: {exc}"
            if spec.persist_raw_response_excerpt and raw_response:
                attempt_log["raw_response_excerpt"] = self._raw_response_excerpt(raw_response)
            attempts.append(attempt_log)
            if is_terminal_quota_retry_error(exc):
                raise
            return None, raw_response

    def _openrouter_require_parameters(self, spec: AgentSpec) -> bool:
        override = self.agent_overrides.get("openrouter_require_parameters")
        if override is None:
            return spec.openrouter_require_parameters
        if not isinstance(override, bool):
            raise ValueError("search.evomapf_agent_overrides.openrouter_require_parameters must be a bool or null")
        return override

    def _openrouter_response_format(self, spec: AgentSpec, schema: Dict[str, Any]) -> Dict[str, Any]:
        schema_name = self._schema_name(spec.name)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": self._openrouter_compatible_schema(schema),
            },
        }

    @classmethod
    def _openrouter_compatible_schema(cls, schema: Any, *, in_schema_map: bool = False) -> Any:
        if isinstance(schema, dict):
            sanitized = {}
            for key, value in schema.items():
                if in_schema_map:
                    sanitized[key] = cls._openrouter_compatible_schema(value)
                    continue
                if key in {"maxItems", "minItems", "uniqueItems"}:
                    continue
                sanitized[key] = cls._openrouter_compatible_schema(
                    value, in_schema_map=(key in {"properties", "$defs", "definitions"})
                )
            return sanitized
        if isinstance(schema, list):
            return [cls._openrouter_compatible_schema(item) for item in schema]
        return schema

    @staticmethod
    def _schema_name(agent_name: str) -> str:
        raw_name = re.sub(r"[^A-Za-z0-9_-]+", "_", f"evomapf_{agent_name}_output").strip("_")
        if not raw_name:
            return "evomapf_agent_output"
        if len(raw_name) <= 64:
            return raw_name
        suffix = hashlib.sha1(raw_name.encode("utf-8")).hexdigest()[:8]
        prefix = raw_name[: 64 - len(suffix) - 1].rstrip("_-") or "evomapf"
        return f"{prefix}_{suffix}"

    def _build_repair_prompt(
        self,
        spec: AgentSpec,
        prompt: Dict[str, str],
        schema: Dict[str, Any],
        *,
        error: str,
        raw_response: str,
    ) -> Dict[str, str]:
        marker = "\n... [truncated for repair]\n"
        schema_text = json.dumps(schema, indent=2, sort_keys=True)
        response_excerpt = self._raw_response_excerpt(raw_response)
        suffix = self._format_repair_suffix(
            error=error,
            response_excerpt=response_excerpt,
            schema_text=schema_text,
        )
        if len(suffix) > spec.limits.max_prompt_chars:
            schema_budget = max(200, spec.limits.max_prompt_chars // 2)
            excerpt_budget = max(200, spec.limits.max_prompt_chars // 4)
            suffix = self._format_repair_suffix(
                error=error,
                response_excerpt=self._raw_response_excerpt(raw_response, limit=excerpt_budget),
                schema_text=self._raw_response_excerpt(schema_text, limit=schema_budget),
            )
        if len(suffix) > spec.limits.max_prompt_chars:
            suffix = suffix[-spec.limits.max_prompt_chars :]

        base_user = prompt["user"]
        if len(base_user) + len(suffix) > spec.limits.max_prompt_chars:
            keep = max(0, spec.limits.max_prompt_chars - len(suffix) - len(marker))
            base_user = base_user[:keep] + marker if keep else ""
        return {"system": prompt["system"], "user": base_user + suffix}

    @staticmethod
    def _format_repair_suffix(*, error: str, response_excerpt: str, schema_text: str) -> str:
        return (
            "\n\n# Previous Response Repair\n"
            "Your previous response did not match the required JSON schema. "
            "Return only corrected JSON, with no markdown fences or commentary.\n\n"
            f"Validation error:\n{error}\n\n"
            "Previous raw response excerpt:\n"
            f"```text\n{response_excerpt}\n```\n\n"
            "Required JSON schema:\n"
            f"```json\n{schema_text}\n```"
        )

    @staticmethod
    def _raw_response_excerpt(text: str, limit: int = 2000) -> str:
        if len(text) <= limit:
            return text
        keep_head = max(1, limit // 2)
        keep_tail = max(1, limit - keep_head)
        return text[:keep_head] + "\n... [truncated] ...\n" + text[-keep_tail:]

    @staticmethod
    def _parse_json_response(text: str) -> Dict[str, Any]:
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()

        parsed = AgentRunner._loads_json_fragment(stripped)
        if isinstance(parsed, list):
            return {"insights": parsed}
        if not isinstance(parsed, dict):
            raise ValueError("Agent response JSON must be an object or array")
        return parsed

    @staticmethod
    def _loads_json_fragment(text: str) -> Any:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        starts = [(idx, char) for char in ("{", "[") if (idx := text.find(char)) != -1]
        if not starts:
            raise ValueError("No JSON object or array found in agent response")
        start, opener = min(starts, key=lambda item: item[0])
        closer = "}" if opener == "{" else "]"
        end = text.rfind(closer)
        if end == -1 or end < start:
            raise ValueError("No complete JSON object or array found in agent response")
        return json.loads(text[start : end + 1])

    def _load_output_schema(self, spec: AgentSpec) -> Dict[str, Any]:
        return json.loads(spec.schema_path("output").read_text())

    def _validate_output(
        self, spec: AgentSpec, output: Dict[str, Any], *, schema: Optional[Dict[str, Any]] = None
    ) -> None:
        self._validate_schema(output, schema or self._load_output_schema(spec), path="output")

    def _validate_schema(self, value: Any, schema: Dict[str, Any], path: str) -> None:
        expected_type = schema.get("type")
        if expected_type == "object":
            if not isinstance(value, dict):
                raise ValueError(f"{path} must be an object")
            required = schema.get("required", [])
            missing = [key for key in required if key not in value]
            if missing:
                raise ValueError(f"{path} missing required field(s): {', '.join(missing)}")
            properties = schema.get("properties", {})
            if schema.get("additionalProperties") is False:
                extra = sorted(set(value) - set(properties))
                if extra:
                    raise ValueError(f"{path} has unexpected field(s): {', '.join(extra)}")
            for key, child_schema in properties.items():
                if key in value:
                    self._validate_schema(value[key], child_schema, f"{path}.{key}")
        elif expected_type == "array":
            if not isinstance(value, list):
                raise ValueError(f"{path} must be an array")
            min_items = schema.get("minItems")
            if isinstance(min_items, int) and len(value) < min_items:
                raise ValueError(f"{path} must contain at least {min_items} item(s)")
            max_items = schema.get("maxItems")
            if isinstance(max_items, int) and len(value) > max_items:
                raise ValueError(f"{path} must contain at most {max_items} item(s)")
            if schema.get("uniqueItems") is True:
                seen_items = set()
                for item in value:
                    item_marker = self._json_schema_unique_marker(item)
                    if item_marker in seen_items:
                        raise ValueError(f"{path} must contain unique items")
                    seen_items.add(item_marker)
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(value):
                    self._validate_schema(item, item_schema, f"{path}[{index}]")
        elif expected_type == "string":
            if not isinstance(value, str):
                raise ValueError(f"{path} must be a string")
            enum = schema.get("enum")
            if enum is not None and value not in enum:
                raise ValueError(f"{path} must be one of: {', '.join(enum)}")
        elif expected_type == "number":
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{path} must be a number")
        elif expected_type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{path} must be an integer")
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{path} must be a boolean")

    @classmethod
    def _json_schema_unique_marker(cls, value: Any) -> Any:
        if value is None:
            return ("null", None)
        if isinstance(value, bool):
            return ("boolean", value)
        if isinstance(value, (int, float)):
            return ("number", Decimal(str(value)).normalize())
        if isinstance(value, str):
            return ("string", value)
        if isinstance(value, list):
            return ("array", tuple(cls._json_schema_unique_marker(item) for item in value))
        if isinstance(value, dict):
            return (
                "object",
                tuple(
                    sorted(
                        (str(key), cls._json_schema_unique_marker(item))
                        for key, item in value.items()
                    )
                ),
            )
        return ("other", repr(value))

    def _enforce_output_limits(self, spec: AgentSpec, output: Dict[str, Any]) -> None:
        encoded = json.dumps(output, sort_keys=True)
        if len(encoded) > spec.limits.max_output_chars:
            raise ValueError(
                f"Output exceeds max_output_chars ({len(encoded)} > {spec.limits.max_output_chars})"
            )
        insights = output.get("insights")
        if isinstance(insights, list) and len(insights) > spec.limits.max_output_items:
            raise ValueError(
                f"Output exceeds max_output_items ({len(insights)} > {spec.limits.max_output_items})"
            )


def attach_agent_results(program_dict: Dict[str, Any], results: List[AgentResult]) -> None:
    """Attach agent outputs/errors to a serialized Program dictionary."""

    metadata = program_dict.setdefault("metadata", {})
    outputs = metadata.setdefault("agent_outputs", {})
    errors = metadata.setdefault("agent_errors", [])
    prompt_logs = metadata.setdefault("agent_prompt_logs", {})
    debug_logs = metadata.setdefault("agent_debug_logs", {})
    output_audiences = metadata.setdefault("agent_output_audiences", {})

    for result in results:
        if result.output is not None:
            outputs[result.output_key] = result.output
            output_audiences[result.output_key] = list(result.show_to)
        if result.error is not None:
            errors.append({"agent": result.agent_name, "output_key": result.output_key, "error": result.error})
        if result.prompt_log is not None:
            prompt_logs[result.agent_name] = result.prompt_log
        if result.debug_log is not None:
            debug_logs[result.agent_name] = result.debug_log

    stage_summary = build_stage_summary(outputs, output_audiences)
    if stage_summary:
        outputs["stage_summary"] = stage_summary
    else:
        outputs.pop("stage_summary", None)

    if not errors:
        metadata.pop("agent_errors", None)
    if not prompt_logs:
        metadata.pop("agent_prompt_logs", None)
    if not debug_logs:
        metadata.pop("agent_debug_logs", None)


def build_stage_summary(
    agent_outputs: Dict[str, Any], agent_output_audiences: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Build a compact generator-visible advisory summary from stage-aware outputs."""

    audiences = agent_output_audiences or {}
    recommendations: List[Dict[str, Any]] = []
    highlights: List[str] = []
    for output_key, output in sorted(agent_outputs.items()):
        if output_key == "stage_summary" or not isinstance(output, dict):
            continue
        show_to = audiences.get(output_key, [])
        if "generator" not in show_to:
            continue
        stage = str(output.get("stage") or output_key)
        summary = output.get("summary") or output.get("rationale")
        if isinstance(summary, str) and summary.strip():
            highlights.append(f"{stage}: {summary.strip()}")

        is_stage_output = "stage" in output or "recommend_proceed" in output
        if not is_stage_output:
            continue

        recommendation = {
            "agent_output_key": output_key,
            "stage": stage,
            "recommend_proceed": output.get("recommend_proceed"),
            "confidence": output.get("confidence"),
            "rationale": output.get("rationale", ""),
        }
        recommendations.append(recommendation)

    if not recommendations and not highlights:
        return {}

    return {
        "schema_version": 1,
        "mode": "advisory_only",
        "recommendations": recommendations[:8],
        "highlights": highlights[:8],
    }
