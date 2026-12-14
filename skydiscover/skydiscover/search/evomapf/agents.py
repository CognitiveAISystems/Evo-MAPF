"""Problem-local agent manifest contract for EvoMAPF.

This module is intentionally small: it loads and validates agent.yaml files so
future EvoMAPF controller work has a stable contract to depend on. It does not
execute LLM calls or generated analysis code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal

import yaml

AgentAudience = Literal[
    "generator",
    "meta_agent",
    "search_strategy",
    "evaluator",
    "report",
    "debug_log",
]
AgentMode = Literal["one_call_structured"]
AgentTrigger = Literal["after_candidate_evaluation", "after_parent_child_linked"]
FailurePolicy = Literal["warn_and_continue", "fail_iteration"]
AgentPromptBackend = Literal["generic_json", "evomapf_insights", "evomapf_lineage"]
AgentStructuredOutputBackend = Literal["auto", "openrouter_json_schema", "json_text"]
AgentStructuredOutputSampling = Literal["omit", "inherit"]

_ALLOWED_AUDIENCES = {
    "generator",
    "meta_agent",
    "search_strategy",
    "evaluator",
    "report",
    "debug_log",
}
_ALLOWED_MODES = {"one_call_structured"}
_ALLOWED_TRIGGERS = {"after_candidate_evaluation", "after_parent_child_linked"}
_ALLOWED_FAILURE_POLICIES = {"warn_and_continue", "fail_iteration"}
_ALLOWED_PROMPT_BACKENDS = {"generic_json", "evomapf_insights", "evomapf_lineage"}
_ALLOWED_STRUCTURED_OUTPUT_BACKENDS = {"auto", "openrouter_json_schema", "json_text"}
_ALLOWED_STRUCTURED_OUTPUT_SAMPLING = {"omit", "inherit"}
_RESERVED_OUTPUT_KEYS = {"stage_summary"}


class AgentManifestError(ValueError):
    """Raised when an agent manifest is missing or invalid."""


@dataclass(frozen=True)
class AgentLimits:
    """Prompt and output limits declared by an agent manifest."""

    max_output_items: int
    max_prompt_chars: int
    max_output_chars: int


@dataclass(frozen=True)
class AgentSpec:
    """Validated agent manifest used by EvoMAPF runners."""

    name: str
    version: int
    enabled: bool
    mode: AgentMode
    trigger: AgentTrigger
    required_inputs: List[str]
    optional_inputs: List[str]
    output_key: str
    show_to: List[AgentAudience]
    limits: AgentLimits
    failure_policy: FailurePolicy
    prompts: Dict[str, str]
    schemas: Dict[str, str]
    prompt_backend: AgentPromptBackend = "generic_json"
    structured_output_backend: AgentStructuredOutputBackend = "auto"
    schema_retries: int = 1
    openrouter_require_parameters: bool = False
    openrouter_structured_output_sampling: AgentStructuredOutputSampling = "omit"
    persist_raw_response_excerpt: bool = True
    agent_dir: Path = field(compare=False, default_factory=Path)

    @property
    def runnable_in_v1(self) -> bool:
        """Whether the first EvoMAPF milestone should execute this agent."""

        return self.mode == "one_call_structured"

    def prompt_path(self, key: str) -> Path:
        return self.agent_dir / self.prompts[key]

    def schema_path(self, key: str) -> Path:
        return self.agent_dir / self.schemas[key]


class AgentRegistry:
    """Load and query problem-local EvoMAPF agent manifests."""

    def __init__(self, agents_dir: str | Path):
        self.agents_dir = Path(agents_dir)
        self.specs: List[AgentSpec] = []

    def load(self) -> None:
        """Load all enabled and disabled agent manifests from child folders."""

        self.specs = []
        if not self.agents_dir.exists():
            raise AgentManifestError(f"Agents directory does not exist: {self.agents_dir}")
        if not self.agents_dir.is_dir():
            raise AgentManifestError(f"Agents path is not a directory: {self.agents_dir}")

        manifest_paths = sorted(self.agents_dir.glob("*/agent.yaml"))
        specs = [self._load_manifest(manifest_path) for manifest_path in manifest_paths]
        self._validate_unique_specs(specs)
        self.specs = specs

    def enabled(self, *, runnable_only: bool = False) -> List[AgentSpec]:
        specs = [spec for spec in self.specs if spec.enabled]
        if runnable_only:
            specs = [spec for spec in specs if spec.runnable_in_v1]
        return specs

    def for_event(self, event: AgentTrigger, *, runnable_only: bool = False) -> List[AgentSpec]:
        """Return enabled agents matching an event."""

        return [spec for spec in self.enabled(runnable_only=runnable_only) if spec.trigger == event]

    def for_audience(
        self,
        audience: AgentAudience,
        *,
        event: AgentTrigger | None = None,
        runnable_only: bool = False,
    ) -> List[AgentSpec]:
        """Return enabled agents whose outputs should be shown to an audience."""

        if audience not in _ALLOWED_AUDIENCES:
            allowed = ", ".join(sorted(_ALLOWED_AUDIENCES))
            raise AgentManifestError(f"Unknown audience {audience!r}; expected one of: {allowed}")

        specs = self.enabled(runnable_only=runnable_only)
        if event is not None:
            specs = [spec for spec in specs if spec.trigger == event]
        return [spec for spec in specs if audience in spec.show_to]

    def _load_manifest(self, manifest_path: Path) -> AgentSpec:
        try:
            with manifest_path.open("r") as f:
                raw = yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            raise AgentManifestError(f"Invalid YAML in {manifest_path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise AgentManifestError(f"Manifest must be a mapping: {manifest_path}")

        agent_dir = manifest_path.parent
        self._require_fields(
            raw,
            manifest_path,
            [
                "name",
                "version",
                "enabled",
                "mode",
                "trigger",
                "required_inputs",
                "optional_inputs",
                "output_key",
                "show_to",
                "limits",
                "failure_policy",
                "prompts",
                "schemas",
            ],
        )

        name = self._validate_str(raw["name"], "name", manifest_path)
        if name != agent_dir.name:
            raise AgentManifestError(
                f"Manifest {manifest_path} field name={name!r} must match directory name {agent_dir.name!r}"
            )

        mode = self._validate_choice(raw["mode"], _ALLOWED_MODES, "mode", manifest_path)
        trigger = self._validate_choice(raw["trigger"], _ALLOWED_TRIGGERS, "trigger", manifest_path)
        failure_policy = self._validate_choice(
            raw["failure_policy"], _ALLOWED_FAILURE_POLICIES, "failure_policy", manifest_path
        )
        prompt_backend = self._validate_choice(
            raw.get("prompt_backend", "generic_json"),
            _ALLOWED_PROMPT_BACKENDS,
            "prompt_backend",
            manifest_path,
        )
        structured_output_backend = self._validate_choice(
            raw.get("structured_output_backend", "auto"),
            _ALLOWED_STRUCTURED_OUTPUT_BACKENDS,
            "structured_output_backend",
            manifest_path,
        )
        schema_retries = self._validate_non_negative_int(
            raw.get("schema_retries", 1), "schema_retries", manifest_path
        )
        openrouter_require_parameters = self._validate_bool(
            raw.get("openrouter_require_parameters", False),
            "openrouter_require_parameters",
            manifest_path,
        )
        openrouter_structured_output_sampling = self._validate_choice(
            raw.get("openrouter_structured_output_sampling", "omit"),
            _ALLOWED_STRUCTURED_OUTPUT_SAMPLING,
            "openrouter_structured_output_sampling",
            manifest_path,
        )
        persist_raw_response_excerpt = self._validate_bool(
            raw.get("persist_raw_response_excerpt", True),
            "persist_raw_response_excerpt",
            manifest_path,
        )

        limits = self._load_limits(raw["limits"], manifest_path)
        prompts = self._load_path_mapping(raw["prompts"], ["system", "user"], agent_dir, manifest_path)
        schemas = self._load_path_mapping(raw["schemas"], ["output"], agent_dir, manifest_path)
        self._validate_json_file(agent_dir / schemas["output"], manifest_path)

        return AgentSpec(
            name=name,
            version=self._validate_int(raw["version"], "version", manifest_path),
            enabled=self._validate_bool(raw["enabled"], "enabled", manifest_path),
            mode=mode,  # type: ignore[arg-type]
            trigger=trigger,  # type: ignore[arg-type]
            required_inputs=self._validate_str_list(
                raw["required_inputs"], "required_inputs", manifest_path
            ),
            optional_inputs=self._validate_str_list(
                raw["optional_inputs"], "optional_inputs", manifest_path
            ),
            output_key=self._validate_str(raw["output_key"], "output_key", manifest_path),
            show_to=self._validate_audience_list(raw["show_to"], manifest_path),
            limits=limits,
            failure_policy=failure_policy,  # type: ignore[arg-type]
            prompts=prompts,
            schemas=schemas,
            prompt_backend=prompt_backend,  # type: ignore[arg-type]
            structured_output_backend=structured_output_backend,  # type: ignore[arg-type]
            schema_retries=schema_retries,
            openrouter_require_parameters=openrouter_require_parameters,
            openrouter_structured_output_sampling=openrouter_structured_output_sampling,  # type: ignore[arg-type]
            persist_raw_response_excerpt=persist_raw_response_excerpt,
            agent_dir=agent_dir,
        )

    @staticmethod
    def _validate_unique_specs(specs: List[AgentSpec]) -> None:
        seen_names: dict[str, Path] = {}
        seen_output_keys: dict[str, Path] = {}
        for spec in specs:
            if spec.name in seen_names:
                raise AgentManifestError(
                    f"Duplicate agent name {spec.name!r}: {seen_names[spec.name]} and {spec.agent_dir}"
                )
            seen_names[spec.name] = spec.agent_dir

            if spec.output_key in _RESERVED_OUTPUT_KEYS:
                raise AgentManifestError(
                    f"Agent {spec.name!r} uses reserved output_key {spec.output_key!r}"
                )
            if spec.output_key in seen_output_keys:
                raise AgentManifestError(
                    f"Duplicate agent output_key {spec.output_key!r}: "
                    f"{seen_output_keys[spec.output_key]} and {spec.agent_dir}"
                )
            seen_output_keys[spec.output_key] = spec.agent_dir

    @staticmethod
    def _require_fields(raw: Dict[str, Any], manifest_path: Path, fields: List[str]) -> None:
        missing = [field for field in fields if field not in raw]
        if missing:
            raise AgentManifestError(
                f"Manifest {manifest_path} missing required field(s): {', '.join(missing)}"
            )

    @staticmethod
    def _validate_choice(value: Any, allowed: set[str], field_name: str, manifest_path: Path) -> str:
        if not isinstance(value, str) or value not in allowed:
            allowed_text = ", ".join(sorted(allowed))
            raise AgentManifestError(
                f"Manifest {manifest_path} has invalid {field_name}={value!r}; "
                f"expected one of: {allowed_text}"
            )
        return value

    @staticmethod
    def _validate_str(value: Any, field_name: str, manifest_path: Path) -> str:
        if not isinstance(value, str) or not value:
            raise AgentManifestError(f"Manifest {manifest_path} field {field_name} must be a string")
        return value

    @staticmethod
    def _validate_bool(value: Any, field_name: str, manifest_path: Path) -> bool:
        if not isinstance(value, bool):
            raise AgentManifestError(f"Manifest {manifest_path} field {field_name} must be a bool")
        return value

    @staticmethod
    def _validate_int(value: Any, field_name: str, manifest_path: Path) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise AgentManifestError(f"Manifest {manifest_path} field {field_name} must be an int")
        return value

    @classmethod
    def _validate_positive_int(cls, value: Any, field_name: str, manifest_path: Path) -> int:
        parsed = cls._validate_int(value, field_name, manifest_path)
        if parsed <= 0:
            raise AgentManifestError(f"Manifest {manifest_path} field {field_name} must be > 0")
        return parsed

    @classmethod
    def _validate_non_negative_int(cls, value: Any, field_name: str, manifest_path: Path) -> int:
        parsed = cls._validate_int(value, field_name, manifest_path)
        if parsed < 0:
            raise AgentManifestError(f"Manifest {manifest_path} field {field_name} must be >= 0")
        return parsed

    @staticmethod
    def _validate_str_list(value: Any, field_name: str, manifest_path: Path) -> List[str]:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise AgentManifestError(
                f"Manifest {manifest_path} field {field_name} must be a list of strings"
            )
        return list(value)

    @classmethod
    def _validate_audience_list(cls, value: Any, manifest_path: Path) -> List[AgentAudience]:
        audiences = cls._validate_str_list(value, "show_to", manifest_path)
        if not audiences:
            raise AgentManifestError(f"Manifest {manifest_path} field show_to must not be empty")
        duplicate_audiences = sorted({item for item in audiences if audiences.count(item) > 1})
        if duplicate_audiences:
            raise AgentManifestError(
                f"Manifest {manifest_path} field show_to contains duplicates: {', '.join(duplicate_audiences)}"
            )
        unknown = sorted(set(audiences) - _ALLOWED_AUDIENCES)
        if unknown:
            allowed_text = ", ".join(sorted(_ALLOWED_AUDIENCES))
            raise AgentManifestError(
                f"Manifest {manifest_path} field show_to has unknown audience(s): {', '.join(unknown)}; "
                f"expected one of: {allowed_text}"
            )
        return audiences  # type: ignore[return-value]

    @classmethod
    def _load_limits(cls, value: Any, manifest_path: Path) -> AgentLimits:
        if not isinstance(value, dict):
            raise AgentManifestError(f"Manifest {manifest_path} field limits must be a mapping")
        cls._require_fields(
            value,
            manifest_path,
            ["max_output_items", "max_prompt_chars", "max_output_chars"],
        )
        return AgentLimits(
            max_output_items=cls._validate_positive_int(
                value["max_output_items"], "limits.max_output_items", manifest_path
            ),
            max_prompt_chars=cls._validate_positive_int(
                value["max_prompt_chars"], "limits.max_prompt_chars", manifest_path
            ),
            max_output_chars=cls._validate_positive_int(
                value["max_output_chars"], "limits.max_output_chars", manifest_path
            ),
        )

    @classmethod
    def _load_path_mapping(
        cls,
        value: Any,
        required_keys: List[str],
        agent_dir: Path,
        manifest_path: Path,
    ) -> Dict[str, str]:
        if not isinstance(value, dict):
            raise AgentManifestError(f"Manifest {manifest_path} path mapping must be a mapping")
        cls._require_fields(value, manifest_path, required_keys)

        paths: Dict[str, str] = {}
        for key in required_keys:
            rel_path = cls._validate_str(value[key], key, manifest_path)
            if Path(rel_path).is_absolute():
                raise AgentManifestError(
                    f"Manifest {manifest_path} path for {key} must be relative: {rel_path}"
                )
            full_path = agent_dir / rel_path
            if not full_path.is_file():
                raise AgentManifestError(
                    f"Manifest {manifest_path} references missing file for {key}: {rel_path}"
                )
            paths[key] = rel_path
        return paths

    @staticmethod
    def _validate_json_file(path: Path, manifest_path: Path) -> None:
        try:
            with path.open("r") as f:
                json.load(f)
        except json.JSONDecodeError as exc:
            raise AgentManifestError(
                f"Manifest {manifest_path} references invalid JSON schema {path}: {exc}"
            ) from exc
