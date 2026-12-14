"""EvoMAPF controller: EvoX co-evolution plus insight agents."""

from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

from skydiscover.context_builder.evomapf import EvoMAPFContextBuilder
from skydiscover.search.base_database import Program
from skydiscover.search.default_discovery_controller import DiscoveryControllerInput
from skydiscover.search.evox.controller import CoEvolutionController
from skydiscover.search.evomapf.agents import AgentManifestError, AgentRegistry
from skydiscover.search.evomapf.runner import (
    AgentContext,
    AgentExecutionError,
    AgentResult,
    AgentRunner,
    attach_agent_results,
    is_terminal_quota_retry_error,
)
from skydiscover.search.utils.discovery_utils import SerializableResult

logger = logging.getLogger(__name__)


class EvoMAPFController(CoEvolutionController):
    """Sequential EvoX controller with post-evaluation insight agents."""

    def __init__(self, controller_input: DiscoveryControllerInput):
        super().__init__(controller_input)
        self.agent_registry = AgentRegistry(self._agents_dir())
        self._task_description_cache: Optional[str] = None
        self._metrics_specs_cache: Optional[Dict[str, Dict[str, Any]]] = None
        try:
            self.agent_registry.load()
            self._apply_agent_selection()
        except AgentManifestError as exc:
            logger.warning("EvoMAPF agents disabled: %s", exc)
            self.agent_registry.specs = []
        self.agent_runner = AgentRunner(
            self.agent_registry,
            self.llms,
            agent_overrides=getattr(self.config.search, "evomapf_agent_overrides", {}),
        )
        logger.info(
            "EvoMAPF initialized with %d runnable agent(s)",
            len(self.agent_registry.enabled(runnable_only=True)),
        )

    def _init_context_builder(self) -> None:
        self.context_builder = EvoMAPFContextBuilder(self.config)

    def _apply_agent_selection(self) -> None:
        """Apply optional search.evomapf_enabled_agents allowlist."""

        selected_names = self._selected_agent_names()
        if selected_names is None:
            return

        known_names = {spec.name for spec in self.agent_registry.specs}
        unknown_names = sorted(selected_names - known_names)
        if unknown_names:
            logger.warning(
                "Ignoring unknown EvoMAPF agent name(s) from evomapf_enabled_agents: %s",
                ", ".join(unknown_names),
            )
        self.agent_registry.specs = [
            spec for spec in self.agent_registry.specs if spec.name in selected_names
        ]

    def _selected_agent_names(self) -> Optional[Set[str]]:
        value = getattr(self.config.search, "evomapf_enabled_agents", None)
        if value is None:
            return None
        if isinstance(value, str):
            return {value}
        try:
            return {str(item) for item in value}
        except TypeError as exc:
            raise AgentManifestError(
                "search.evomapf_enabled_agents must be a list of agent names"
            ) from exc

    def _agents_dir(self) -> Path:
        if self.evaluation_file:
            return Path(self.evaluation_file).resolve().parent / "agents"
        return Path("agents")

    def _problem_dir(self) -> Optional[Path]:
        if not self.evaluation_file:
            return None

        evaluation_path = Path(self.evaluation_file).resolve()
        start = evaluation_path if evaluation_path.is_dir() else evaluation_path.parent
        for candidate in (start, *start.parents):
            if (candidate / "task_description.txt").is_file() or (
                candidate / "metrics.yaml"
            ).is_file():
                return candidate
        return start

    def _task_description(self) -> str:
        if self._task_description_cache is not None:
            return self._task_description_cache

        problem_dir = self._problem_dir()
        task_description_path = problem_dir / "task_description.txt" if problem_dir else None
        if task_description_path and task_description_path.is_file():
            self._task_description_cache = task_description_path.read_text().strip()
        else:
            self._task_description_cache = self.config.context_builder.system_message or ""
        return self._task_description_cache

    def _metrics_specs(self) -> Optional[Dict[str, Dict[str, Any]]]:
        if self._metrics_specs_cache is not None:
            return self._metrics_specs_cache

        problem_dir = self._problem_dir()
        metrics_path = problem_dir / "metrics.yaml" if problem_dir else None
        if not metrics_path or not metrics_path.is_file():
            return None

        try:
            loaded = yaml.safe_load(metrics_path.read_text()) or {}
        except yaml.YAMLError as exc:
            logger.warning("Failed to load EvoMAPF metrics spec from %s: %s", metrics_path, exc)
            return None

        specs = loaded.get("specs") if isinstance(loaded, dict) else None
        if not isinstance(specs, dict):
            return None

        self._metrics_specs_cache = {
            str(key): dict(value) for key, value in specs.items() if isinstance(value, dict)
        }
        return self._metrics_specs_cache

    async def run_initial_program_agents(self, program: Program) -> Program:
        """Run configured program-insight agents for a freshly evaluated seed."""

        agent_results = await self.agent_runner.run_event(
            AgentContext(
                event="after_candidate_evaluation",
                child=program,
                parent=None,
                code_diff="Initial seed program evaluation",
                task_description=self._task_description(),
                metrics_specs=self._metrics_specs(),
            )
        )
        if not agent_results:
            return program

        program_dict = program.to_dict()
        attach_agent_results(program_dict, agent_results)
        self._persist_agent_artifacts(program_dict)
        return program.__class__.from_dict(program_dict)

    async def _run_iteration(self, iteration: int, retry_times: int = 1) -> SerializableResult:
        result = await super()._run_iteration(iteration, retry_times=retry_times)
        if result.error or not result.child_program_dict:
            return result

        try:
            agent_results = await self._run_candidate_agents(result)
            attach_agent_results(result.child_program_dict, agent_results)
            self._persist_agent_artifacts(result.child_program_dict)
        except AgentExecutionError as exc:
            result.error = str(exc)
        except Exception as exc:
            if is_terminal_quota_retry_error(exc):
                raise
            logger.warning("EvoMAPF agent execution failed unexpectedly: %s", exc, exc_info=True)
            result.child_program_dict.setdefault("metadata", {}).setdefault("agent_errors", []).append(
                {"agent": "evomapf", "error": f"{type(exc).__name__}: {exc}"}
            )
        return result

    async def _run_candidate_agents(self, result: SerializableResult) -> List[AgentResult]:
        child = Program.from_dict(result.child_program_dict)
        parent = self.database.get(result.parent_id) if result.parent_id else None
        code_diff = result.llm_response or child.metadata.get("changes", "") or ""
        task_description = self._task_description()
        metrics_specs = self._metrics_specs()

        outputs: List[AgentResult] = []
        outputs.extend(
            await self.agent_runner.run_event(
                AgentContext(
                    event="after_candidate_evaluation",
                    child=child,
                    parent=parent,
                    code_diff=code_diff,
                    task_description=task_description,
                    metrics_specs=metrics_specs,
                )
            )
        )

        if parent is not None:
            # Rebuild the child so lineage agents can see outputs from the program agent.
            temp_child_dict = deepcopy(result.child_program_dict)
            attach_agent_results(temp_child_dict, outputs)
            child_with_outputs = Program.from_dict(temp_child_dict)
            outputs.extend(
                await self.agent_runner.run_event(
                    AgentContext(
                        event="after_parent_child_linked",
                        child=child_with_outputs,
                        parent=parent,
                        code_diff=code_diff,
                        task_description=task_description,
                        metrics_specs=metrics_specs,
                    )
                )
            )
        return outputs

    def _persist_agent_artifacts(self, child_program_dict: Dict[str, Any]) -> None:
        """Persist EvoMAPF agent outputs next to LC-MAPF code_id artifacts when available."""

        artifacts = child_program_dict.get("artifacts", {})
        if not isinstance(artifacts, dict):
            return

        code_id = artifacts.get("lc_mapf_code_id")
        if not isinstance(code_id, str) or not code_id:
            return

        metadata = child_program_dict.get("metadata", {})
        if not isinstance(metadata, dict):
            return

        agent_outputs = metadata.get("agent_outputs", {})
        agent_prompt_logs = metadata.get("agent_prompt_logs", {})
        agent_debug_logs = metadata.get("agent_debug_logs", {})
        agent_errors = metadata.get("agent_errors", [])
        if not agent_outputs and not agent_prompt_logs and not agent_debug_logs and not agent_errors:
            return

        code_dir = self._lc_mapf_code_dir(code_id)
        if code_dir is None:
            logger.warning("Cannot persist EvoMAPF agent artifacts; missing LC-MAPF code_id dir: %s", code_id)
            return

        artifact_dir = code_dir / "agent_artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        base_payload = {
            "program_id": child_program_dict.get("id"),
            "iteration": child_program_dict.get("iteration_found"),
            "parent_id": child_program_dict.get("parent_id"),
            "lc_mapf_code_id": code_id,
        }

        if agent_outputs:
            self._write_agent_artifact(
                artifact_dir / "agent_outputs.json",
                {**base_payload, "agent_outputs": agent_outputs},
            )
        if agent_prompt_logs:
            self._write_agent_artifact(
                artifact_dir / "agent_prompt_logs.json",
                {**base_payload, "agent_prompt_logs": agent_prompt_logs},
            )
        if agent_debug_logs:
            self._write_agent_artifact(
                artifact_dir / "agent_debug_logs.json",
                {**base_payload, "agent_debug_logs": agent_debug_logs},
            )
        if agent_errors:
            self._write_agent_artifact(
                artifact_dir / "agent_errors.json",
                {**base_payload, "agent_errors": agent_errors},
            )

    def _lc_mapf_code_dir(self, code_id: str) -> Optional[Path]:
        candidates: List[Path] = []
        for env_name in ("LC_MAPF_RESULTS_ALL_DIR", "LC_MAPF_RESULTS_DIR"):
            value = os.environ.get(env_name)
            if value:
                candidates.append(Path(value).expanduser() / code_id)

        project_root = os.environ.get("PROJECT_ROOT")
        if project_root:
            root = Path(project_root).expanduser()
            candidates.extend([root / "results_all" / code_id, root / "results" / code_id])

        seen = set()
        for candidate in candidates:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _write_agent_artifact(path: Path, payload: Dict[str, Any]) -> None:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
