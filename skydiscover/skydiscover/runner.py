# Modified for Evo-MAPF.
import hashlib
import json
import logging
import os
import signal
import sys
import time
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from skydiscover.config import Config, build_output_dir, load_config
from skydiscover.search.base_database import Program
from skydiscover.search.default_discovery_controller import (
    DiscoveryController,
    DiscoveryControllerInput,
)
from skydiscover.search.registry import create_database, get_program
from skydiscover.search.route import get_discovery_controller
from skydiscover.search.utils.logging_utils import setup_search_logging
from skydiscover.utils.code_utils import extract_solution_language
from skydiscover.utils.metrics import format_metrics, get_score

logger = logging.getLogger(__name__)


def _is_terminal_quota_retry_error(exc: BaseException) -> bool:
    return bool(
        getattr(exc, "_skydiscover_quota_retry_exhausted", False)
        or getattr(exc, "_skydiscover_quota_retry_interrupted", False)
    )


class Runner:
    """Top-level entry point for a discovery run.

    Loads config, creates the database and discovery controller, runs the
    search loop, and saves checkpoints + best program.

    Args:
        initial_program_path: path to the starting solution file.
        evaluation_file: path to the user's evaluator script (must define evaluate()).
        config_path: optional YAML config file (ignored if config is provided).
        config: optional pre-built Config object (takes priority over config_path).
        output_dir: where to write logs, checkpoints, and best program.
            Auto-generated from search type + problem name if omitted.
    """

    def __init__(
        self,
        evaluation_file: str,
        initial_program_path: Optional[str] = None,
        config_path: Optional[str] = None,
        config: Optional[Config] = None,
        output_dir: Optional[str] = None,
        initial_programs_dir: Optional[str] = None,
        initial_program_metrics_cache: Optional[str] = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        self.name = self.config.search.type
        self.output_dir = output_dir or build_output_dir(
            self.name, initial_program_path or "scratch"
        )
        os.makedirs(self.output_dir, exist_ok=True)
        if self.config.llm.quota_retry_enabled:
            previous_auto_signal_dir = getattr(
                self.config.llm, "_auto_quota_retry_signal_dir", None
            )
            should_auto_signal_dir = (
                not self.config.llm.quota_retry_signal_dir
                or self.config.llm.quota_retry_signal_dir == previous_auto_signal_dir
            )
            if should_auto_signal_dir:
                all_models = (
                    self.config.llm.models
                    + self.config.llm.evaluator_models
                    + self.config.llm.guide_models
                )
                for model in all_models:
                    model_signal_dir = getattr(model, "quota_retry_signal_dir", None)
                    if not model_signal_dir or model_signal_dir == previous_auto_signal_dir:
                        model.quota_retry_signal_dir = self.output_dir
                self.config.llm.quota_retry_signal_dir = self.output_dir
                self.config.llm._auto_quota_retry_signal_dir = self.output_dir
        os.environ["SKYDISCOVER_OUTPUT_DIR"] = os.fspath(self.output_dir)
        self._setup_logging()

        self.initial_programs_dir = initial_programs_dir
        self.initial_program_metrics_cache = (
            Path(initial_program_metrics_cache) if initial_program_metrics_cache else None
        )
        self._initial_metrics_cache_manifest = self._load_initial_metrics_cache_manifest()

        # Load the initial program (can be optional)
        self.initial_program_path = initial_program_path
        self.initial_program_solution = (
            self._load_initial_program() if initial_program_path else None
        )
        if self.initial_program_solution and not self.config.language:
            self.config.language = extract_solution_language(self.initial_program_solution)
        if not self.config.language:
            self.config.language = "python"

        # Set the file extension
        ext = os.path.splitext(initial_program_path)[1] if initial_program_path else ".py"
        ext = ext or ".py"
        self.file_extension = ext if ext.startswith(".") else f".{ext}"
        if self.config.file_suffix == ".py":
            self.config.file_suffix = self.file_extension

        # Create the database
        self.database = create_database(self.config.search.type, self.config.search.database)
        self.database.language = self.config.language or "python"
        self.evaluation_file = evaluation_file

        # Initialize the discovery controller
        self.discovery_controller: Optional[DiscoveryController] = None

        logger.info(f"Runner ready: search={self.name}, program={self.initial_program_path}")

    @property
    def initial_score(self) -> Optional[float]:
        """Score of the seed program, or None if unavailable."""
        if not self.database or not self.database.programs or not self.initial_program_solution:
            return None

        seed_solution = self.initial_program_solution
        seed_prog = None
        for prog in self.database.programs.values():
            if prog.solution == seed_solution:
                seed_prog = prog
                break
        if seed_prog is None:
            for prog in self.database.programs.values():
                if prog.iteration_found == 0:
                    seed_prog = prog
                    break

        if seed_prog and seed_prog.metrics:
            return get_score(seed_prog.metrics)
        return None

    async def run(
        self,
        iterations: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """Entrypoint for the discovery process.

        Args:
            iterations: max iterations (uses config.max_iterations if None).
            checkpoint_path: resume from this checkpoint directory if provided.

        Returns:
            Best Program found, or None if no valid programs were produced.
        """
        max_iterations = iterations if iterations is not None else self.config.max_iterations

        start_iteration = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            self._load_checkpoint(checkpoint_path)
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from iteration {start_iteration}")
        else:
            start_iteration = self.database.last_iteration

        # Create the discovery controller input
        controller_input = DiscoveryControllerInput(
            config=self.config,
            evaluation_file=self.evaluation_file,
            database=self.database,
            file_suffix=self.config.file_suffix,
            output_dir=self.output_dir,
        )

        # Get the discovery controller
        self.discovery_controller = get_discovery_controller(controller_input)

        # Add initial program(s) to database if not resuming
        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
        )

        try:
            if should_add_initial and self.initial_programs_dir:
                await self._add_initial_programs_from_dir(start_iteration)
            elif should_add_initial and self.initial_program_solution is not None:
                await self._add_initial_program(start_iteration)
            else:
                logger.info(
                    f"Resuming from iteration {start_iteration} with {len(self.database.programs)} programs"
                )
        except Exception as e:
            if not _is_terminal_quota_retry_error(e):
                raise
            self.discovery_controller._stop_after_terminal_quota_retry(
                e, context="Initial program evaluation"
            )
            self._sync_database()
            if self.database.programs:
                database_last_iteration = getattr(self.database, "last_iteration", start_iteration)
                checkpoint_iteration = (
                    database_last_iteration
                    if isinstance(database_last_iteration, int)
                    else start_iteration
                )
                self._save_checkpoint(max(checkpoint_iteration, 0))
            best_program = self._get_best_program()
            if best_program:
                self._save_best_program(best_program)
            self.discovery_controller.close()
            return best_program

        # Start the monitor
        monitor_server = None
        try:
            monitor_server = self._start_monitor(max_iterations)
            self._setup_human_feedback(monitor_server)
            self._setup_monitor_summary(monitor_server)
            self._push_existing_to_monitor()
            self._install_signal_handlers()

            if should_add_initial and self.initial_programs_dir:
                discovery_start = start_iteration + len(self.database.programs)
            elif should_add_initial and self.initial_program_solution is not None:
                discovery_start = start_iteration + 1
            else:
                discovery_start = start_iteration
            self.database.log_status()
            last_checkpoint_iteration: Optional[int] = None

            def checkpoint_cb(iteration: int) -> None:
                nonlocal last_checkpoint_iteration
                self._sync_database()
                self._save_checkpoint(iteration)
                last_checkpoint_iteration = iteration

            # MAIN LOOP: Run the discovery. max_iterations=0 is a supported
            # seed/cache preparation mode: initial programs are loaded and
            # checkpointed, but no solution or search-strategy evolution runs.
            if max_iterations <= 0:
                logger.info(
                    "No discovery iterations requested; saving initial database only"
                )
                self._sync_database()
                checkpoint_iteration = max(discovery_start - 1, 0)
                self._save_checkpoint(checkpoint_iteration)
            else:
                await self.discovery_controller.run_discovery(
                    discovery_start,
                    max_iterations,
                    checkpoint_callback=checkpoint_cb,
                )

                self._sync_database()
                if self.discovery_controller.shutdown_event.is_set():
                    completed_iterations = []
                    if isinstance(last_checkpoint_iteration, int):
                        completed_iterations.append(last_checkpoint_iteration)
                    database_last_iteration = getattr(self.database, "last_iteration", None)
                    if isinstance(database_last_iteration, int):
                        completed_iterations.append(database_last_iteration)
                    final_iteration = (
                        max(completed_iterations)
                        if completed_iterations
                        else max(discovery_start - 1, 0)
                    )
                else:
                    final_iteration = discovery_start + max_iterations - 1
                if final_iteration >= 0:
                    self._save_checkpoint(final_iteration)

            # Re-evaluate best program in test mode (authoritative score).
            best = self._get_best_program()
            quota_retry_stopped = bool(
                self.discovery_controller is not None
                and getattr(self.discovery_controller, "terminal_quota_retry_stop", False)
            )
            if (
                max_iterations > 0
                and best
                and not quota_retry_stopped
                and not self.config.evaluator.skip_test_reeval
            ):
                try:
                    test_result = await self.discovery_controller.evaluator.evaluate_program(
                        best.solution, best.id, mode="test"
                    )
                    for k, v in test_result.metrics.items():
                        best.metrics[f"test_{k}"] = v
                    logger.info(
                        f"Test evaluation for best program: {format_metrics(test_result.metrics)}"
                    )
                    # Persist test metrics to disk so they survive the run.
                    self._save_best_program(best)
                except Exception as e:
                    if _is_terminal_quota_retry_error(e):
                        self.discovery_controller._stop_after_terminal_quota_retry(
                            e, context="Test-mode re-evaluation"
                        )
                        logger.warning(
                            "Test-mode re-evaluation stopped by terminal quota condition; "
                            "keeping existing best metrics"
                        )
                    else:
                        logger.warning(f"Test-mode re-evaluation failed: {e}")

        finally:
            # Stop the monitor
            early_stopped = (
                self.discovery_controller is not None
                and self.discovery_controller.early_stopping_triggered
            )
            if self.discovery_controller is not None:
                self.discovery_controller.close()
            self.discovery_controller = None

            if monitor_server:
                try:
                    reason = "early_stopping" if early_stopped else "completed"
                    monitor_server.push_event({"type": "discovery_complete", "reason": reason})
                    time.sleep(0.5)
                    monitor_server.stop()
                except Exception:
                    logger.debug("Failed to stop monitor server", exc_info=True)

        # Get the best program
        best_program = self._get_best_program()
        if best_program:
            status = "early stopping" if early_stopped else "completed"
            logger.info(f"Discovery {status}. Best: {format_metrics(best_program.metrics)}")
            self._save_best_program(best_program)
            return best_program

        logger.warning("No valid programs found")
        return None

    # ------------------------------------------------------------------
    # Initial program
    # ------------------------------------------------------------------

    async def _add_initial_program(self, start_iteration: int) -> None:
        logger.info("Adding initial program to database")
        program_id = str(uuid.uuid4())

        initial_image_path = None
        if self.config.language == "image":
            logger.info("Generating initial image from seed text...")
            img_dir = os.path.join(self.output_dir, "generated_images")
            try:
                result = await self.discovery_controller.llms.generate(
                    system_message="Generate an image based on the following description. Also provide brief reasoning about your creative choices.",
                    messages=[{"role": "user", "content": self.initial_program_solution}],
                    image_output=True,
                    output_dir=img_dir,
                    program_id=program_id,
                )
                initial_image_path = result.image_path
                logger.info(f"Initial image: {initial_image_path}")
            except Exception as e:
                if _is_terminal_quota_retry_error(e):
                    raise
                logger.warning(f"Failed to generate initial image: {e}")

        eval_input = (
            initial_image_path
            if self.config.language == "image" and initial_image_path
            else self.initial_program_solution
        )
        eval_result = await self.discovery_controller.evaluator.evaluate_program(
            eval_input, program_id
        )
        metrics = eval_result.metrics

        if not initial_image_path and isinstance(metrics.get("image_path"), str):
            initial_image_path = metrics.pop("image_path")

        program = get_program(
            self.config, self.initial_program_solution, program_id, metrics, start_iteration
        )
        program.artifacts = eval_result.artifacts

        if initial_image_path:
            program.metadata = program.metadata or {}
            program.metadata["image_path"] = initial_image_path

        if self._should_run_initial_program_agents(program):
            program = await self._run_initial_program_agents(program)

        self.database.add(program)
        try:
            self.database.initial_program_id = program.id
            self.database.initial_program_score = get_score(program.metrics or {})
        except Exception as e:
            logger.warning(f"Failed to set initial program score: {e}")

    def _load_initial_metrics_cache_manifest(self) -> Dict[str, Any]:
        if self.initial_program_metrics_cache is None:
            return {}

        manifest_path = self.initial_program_metrics_cache / "manifest.json"
        if not manifest_path.exists():
            logger.info(
                "Initial program metrics cache enabled at %s (no manifest.json found)",
                self.initial_program_metrics_cache,
            )
            return {}

        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            entries = manifest.get("entries", {})
            logger.info(
                "Initial program metrics cache enabled at %s with %d manifest entries",
                self.initial_program_metrics_cache,
                len(entries) if isinstance(entries, dict) else 0,
            )
            return manifest if isinstance(manifest, dict) else {}
        except Exception as exc:
            logger.warning("Failed to load initial program metrics cache manifest: %s", exc)
            return {}

    def _initial_program_cache_key(self, solution: str) -> str:
        return hashlib.sha256(solution.encode("utf-8")).hexdigest()

    def _initial_metrics_cache_entry_dir(self, source_hash: str) -> Optional[Path]:
        if self.initial_program_metrics_cache is None:
            return None
        return self.initial_program_metrics_cache / "by_sha256" / source_hash

    def _initial_metrics_cache_manifest_entry(self, source_hash: str) -> Optional[Dict[str, Any]]:
        if not self._initial_metrics_cache_manifest:
            return None
        entries = self._initial_metrics_cache_manifest.get("entries", {})
        if not isinstance(entries, dict):
            return None
        entry = entries.get(source_hash)
        return entry if isinstance(entry, dict) else None

    def _cached_initial_agent_outputs(self, source_hash: str) -> Dict[str, Any]:
        cache_entry_dir = self._initial_metrics_cache_entry_dir(source_hash)
        if cache_entry_dir is None:
            return {}
        agent_outputs_path = cache_entry_dir / "agent_artifacts" / "agent_outputs.json"
        if not agent_outputs_path.exists():
            return {}
        try:
            with open(agent_outputs_path, "r") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning(
                "Initial metrics cache agent outputs read failed: sha256=%s path=%s error=%s",
                source_hash[:12],
                agent_outputs_path,
                exc,
            )
            return {}
        agent_outputs = payload.get("agent_outputs") if isinstance(payload, dict) else None
        if not isinstance(agent_outputs, dict):
            logger.warning(
                "Initial metrics cache ignored malformed agent outputs: sha256=%s path=%s",
                source_hash[:12],
                agent_outputs_path,
            )
            return {}
        return agent_outputs

    def _cached_initial_artifacts(self, source_hash: str) -> Dict[str, Any]:
        cache_entry_dir = self._initial_metrics_cache_entry_dir(source_hash)
        if cache_entry_dir is None:
            return {}
        payload: Dict[str, Any] = {}
        artifacts_path = cache_entry_dir / "artifacts.json"
        if artifacts_path.exists():
            try:
                with open(artifacts_path, "r") as f:
                    raw_payload = json.load(f)
            except Exception as exc:
                logger.warning(
                    "Initial metrics cache artifacts read failed: sha256=%s path=%s error=%s",
                    source_hash[:12],
                    artifacts_path,
                    exc,
                )
            else:
                if isinstance(raw_payload, dict):
                    payload.update(raw_payload)
                else:
                    logger.warning(
                        "Initial metrics cache ignored malformed artifacts: sha256=%s path=%s",
                        source_hash[:12],
                        artifacts_path,
                    )

        descriptors_path = cache_entry_dir / "map_descriptors.json"
        if "map_descriptors" not in payload and descriptors_path.exists():
            try:
                with open(descriptors_path, "r") as f:
                    descriptors = json.load(f)
            except Exception as exc:
                logger.warning(
                    "Initial metrics cache map descriptors read failed: sha256=%s path=%s error=%s",
                    source_hash[:12],
                    descriptors_path,
                    exc,
                )
            else:
                if isinstance(descriptors, dict):
                    payload["map_descriptors"] = descriptors
                else:
                    logger.warning(
                        "Initial metrics cache ignored malformed map descriptors: sha256=%s path=%s",
                        source_hash[:12],
                        descriptors_path,
                    )
        return payload

    def _backfill_initial_agent_artifacts_to_cache(self, source_hash: str, program: Program) -> None:
        cache_entry_dir = self._initial_metrics_cache_entry_dir(source_hash)
        if cache_entry_dir is None:
            return
        metadata = program.metadata if isinstance(program.metadata, dict) else {}
        artifacts = program.artifacts if isinstance(program.artifacts, dict) else {}
        artifact_payloads = (
            ("agent_outputs.json", "agent_outputs"),
            ("agent_prompt_logs.json", "agent_prompt_logs"),
            ("agent_debug_logs.json", "agent_debug_logs"),
            ("agent_errors.json", "agent_errors"),
        )
        present_payloads = [(filename, key) for filename, key in artifact_payloads if metadata.get(key)]
        if not present_payloads:
            return

        artifact_dir = cache_entry_dir / "agent_artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        base_payload = {
            "program_id": program.id,
            "iteration": program.iteration_found,
            "parent_id": program.parent_id,
            "lc_mapf_code_id": artifacts.get("lc_mapf_code_id"),
        }
        for filename, key in present_payloads:
            with open(artifact_dir / filename, "w") as f:
                json.dump({**base_payload, key: metadata[key]}, f, indent=2, sort_keys=True, default=str)
                f.write("\n")
        logger.info(
            "Backfilled initial metrics cache agent artifacts: sha256=%s path=%s",
            source_hash[:12],
            artifact_dir,
        )

    def _initial_results_all_dir(self) -> Optional[Path]:
        run_results_all = os.environ.get("LC_MAPF_RESULTS_ALL_DIR")
        if run_results_all:
            return Path(run_results_all).expanduser()
        project_root = os.environ.get("PROJECT_ROOT")
        if project_root:
            return Path(project_root) / "results_all"
        return None

    def _manifest_copied_artifacts(self, source_hash: str) -> list[str]:
        manifest_entry = self._initial_metrics_cache_manifest_entry(source_hash)
        if not isinstance(manifest_entry, dict):
            return []
        copied = manifest_entry.get("copied_artifacts")
        if not isinstance(copied, list):
            return []
        return [str(item) for item in copied if isinstance(item, str) and item]

    def _path_contains_symlink(self, path: Path, *, stop_at: Path) -> bool:
        current = path
        while True:
            if current == stop_at:
                return False
            if current.is_symlink():
                return True
            parent = current.parent
            if parent == current:
                return False
            current = parent

    def _cache_entry_dir_is_safe(self, cache_entry_dir: Path, *, source_hash: str) -> bool:
        cache_root = self.initial_program_metrics_cache
        if cache_root is None:
            return False
        if self._path_contains_symlink(cache_entry_dir, stop_at=cache_root):
            logger.warning(
                "Initial metrics cache entry rejected because its path contains a symlink: sha256=%s path=%s",
                source_hash[:12],
                cache_entry_dir,
            )
            return False
        if not cache_entry_dir.is_dir():
            logger.warning(
                "Initial metrics cache entry rejected because it is not a directory: sha256=%s path=%s",
                source_hash[:12],
                cache_entry_dir,
            )
            return False
        try:
            cache_entry_dir.resolve(strict=True).relative_to(cache_root.resolve(strict=True))
        except (FileNotFoundError, RuntimeError, ValueError):
            logger.warning(
                "Initial metrics cache entry rejected because it resolves outside the cache root: sha256=%s path=%s",
                source_hash[:12],
                cache_entry_dir,
            )
            return False
        return True

    def _destination_run_dir_is_safe(
        self,
        *,
        results_all_dir: Path,
        dst_run_dir: Path,
        source_hash: str,
    ) -> bool:
        if self._path_contains_symlink(dst_run_dir, stop_at=results_all_dir):
            logger.warning(
                "Initial metrics cache materialization rejected because the destination run path contains a symlink: sha256=%s path=%s",
                source_hash[:12],
                dst_run_dir,
            )
            return False
        if dst_run_dir.exists() and not dst_run_dir.is_dir():
            logger.warning(
                "Initial metrics cache materialization rejected because the destination run path is not a directory: sha256=%s path=%s",
                source_hash[:12],
                dst_run_dir,
            )
            return False
        try:
            dst_run_dir.resolve(strict=False).relative_to(results_all_dir.resolve(strict=False))
        except (RuntimeError, ValueError):
            logger.warning(
                "Initial metrics cache materialization rejected because the destination run path resolves outside results_all: sha256=%s path=%s",
                source_hash[:12],
                dst_run_dir,
            )
            return False
        return True

    def _copy_cached_artifact_rel(
        self,
        *,
        cache_entry_dir: Path,
        dst_run_dir: Path,
        rel: str,
        source_hash: str,
    ) -> None:
        rel_path = Path(rel.rstrip("/"))
        if rel_path.is_absolute() or ".." in rel_path.parts or str(rel_path) in {"", "."}:
            logger.warning(
                "Initial metrics cache ignored unsafe copied_artifacts entry: sha256=%s rel=%s",
                source_hash[:12],
                rel,
            )
            return
        if rel_path.parts and rel_path.parts[0] == "signals":
            logger.warning(
                "Initial metrics cache ignored runtime-owned copied_artifacts entry: sha256=%s rel=%s",
                source_hash[:12],
                rel,
            )
            return

        src = cache_entry_dir / rel_path
        dst = dst_run_dir / rel_path
        if self._path_contains_symlink(dst, stop_at=dst_run_dir):
            logger.warning(
                "Initial metrics cache ignored copied_artifacts destination symlink: sha256=%s rel=%s",
                source_hash[:12],
                rel,
            )
            return

        if self._path_contains_symlink(src, stop_at=cache_entry_dir):
            logger.warning(
                "Initial metrics cache ignored symlinked copied_artifacts entry: sha256=%s rel=%s",
                source_hash[:12],
                rel,
            )
            return

        try:
            cache_root = cache_entry_dir.resolve(strict=True)
            src_resolved = src.resolve(strict=True)
            src_resolved.relative_to(cache_root)
        except (FileNotFoundError, RuntimeError):
            return
        except ValueError:
            logger.warning(
                "Initial metrics cache ignored copied_artifacts symlink escape: sha256=%s rel=%s",
                source_hash[:12],
                rel,
            )
            return

        if src.is_dir():
            if dst.exists() and not dst.is_dir():
                logger.warning(
                    "Initial metrics cache ignored copied_artifacts directory because destination is not a directory: sha256=%s rel=%s",
                    source_hash[:12],
                    rel,
                )
                return
            if any(child.is_symlink() for child in src.rglob("*")):
                logger.warning(
                    "Initial metrics cache ignored copied_artifacts directory containing symlinks: sha256=%s rel=%s",
                    source_hash[:12],
                    rel,
                )
                return
            if dst.exists() and any(child.is_symlink() for child in dst.rglob("*")):
                logger.warning(
                    "Initial metrics cache ignored copied_artifacts directory with symlinked destination children: sha256=%s rel=%s",
                    source_hash[:12],
                    rel,
                )
                return
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            if dst.exists():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def _materialize_cached_initial_program_results_all(
        self,
        *,
        program_name: str,
        source_hash: str,
        metrics: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Copy cached artifacts into results_all/<source_code_id> and write DONE/DONE_END.

        This makes cache hits indistinguishable from freshly validated programs
        for downstream analysis tooling that consumes results_all.
        """
        manifest_entry = self._initial_metrics_cache_manifest_entry(source_hash)
        source_code_id = (
            manifest_entry.get("source_code_id")
            if isinstance(manifest_entry, dict)
            else None
        )
        if not isinstance(source_code_id, str) or not source_code_id:
            logger.warning(
                "Initial metrics cache hit but no source_code_id in manifest: program=%s sha256=%s",
                program_name,
                source_hash[:12],
            )
            return None

        results_all_dir = self._initial_results_all_dir()
        if results_all_dir is None:
            logger.warning(
                "No results_all directory configured; cannot materialize cached results_all for program=%s sha256=%s",
                program_name,
                source_hash[:12],
            )
            return None

        cache_entry_dir = self._initial_metrics_cache_entry_dir(source_hash)
        if cache_entry_dir is None or not cache_entry_dir.exists():
            logger.warning(
                "Initial metrics cache entry dir missing: program=%s sha256=%s path=%s",
                program_name,
                source_hash[:12],
                cache_entry_dir,
            )
            return None
        if not self._cache_entry_dir_is_safe(cache_entry_dir, source_hash=source_hash):
            return None

        dst_run_dir = results_all_dir / source_code_id
        results_all_dir.mkdir(parents=True, exist_ok=True)
        if not self._destination_run_dir_is_safe(
            results_all_dir=results_all_dir,
            dst_run_dir=dst_run_dir,
            source_hash=source_hash,
        ):
            return None
        dst_run_dir.mkdir(parents=True, exist_ok=True)

        # Copy validated-run artifacts. Always ensure code.py and results.json exist.
        for rel in ("code.py", "results.json"):
            self._copy_cached_artifact_rel(
                cache_entry_dir=cache_entry_dir,
                dst_run_dir=dst_run_dir,
                rel=rel,
                source_hash=source_hash,
            )

        # Preserve legacy LC-MAPF artifacts even when schema-v4 manifests list
        # only additional custom artifacts.
        for rel in (
            "map_descriptors.json",
            "validate_results/",
            "eval_results/",
            "dataset/",
            "train_dir/",
            "agent_artifacts/",
            "custom_map.pickle",
        ):
            self._copy_cached_artifact_rel(
                cache_entry_dir=cache_entry_dir,
                dst_run_dir=dst_run_dir,
                rel=rel,
                source_hash=source_hash,
            )

        for rel in self._manifest_copied_artifacts(source_hash):
            self._copy_cached_artifact_rel(
                cache_entry_dir=cache_entry_dir,
                dst_run_dir=dst_run_dir,
                rel=rel,
                source_hash=source_hash,
            )

        # Signals are runtime-owned: ignore cached signals and generate current ones.
        signals_dir = dst_run_dir / "signals"
        done_path = signals_dir / ".DONE"
        done_end_path = signals_dir / ".DONE_END"
        for signal_path in (signals_dir, done_path, done_end_path):
            if self._path_contains_symlink(signal_path, stop_at=dst_run_dir):
                logger.warning(
                    "Initial metrics cache materialization rejected because signal path contains a symlink: sha256=%s path=%s",
                    source_hash[:12],
                    signal_path,
                )
                return None
        signals_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        done_path.write_text(timestamp + "\n")

        best_source = metrics.get("best_generator")
        if best_source is None and isinstance(manifest_entry, dict):
            best_source = manifest_entry.get("best_generator")
        best = int(best_source or 0) == 1
        done_end_path.write_text(("True\n" if best else "False\n") + timestamp + "\n")

        return {
            "source_code_id": source_code_id,
            "cache_entry_dir": str(cache_entry_dir),
            "results_all_dir": str(dst_run_dir),
        }

    def _load_cached_initial_metrics(
        self,
        *,
        program_name: str,
        solution: str,
    ) -> Optional[Dict[str, Any]]:
        if self.initial_program_metrics_cache is None:
            return None

        source_hash = self._initial_program_cache_key(solution)
        metrics_path = self.initial_program_metrics_cache / "by_sha256" / source_hash / "results.json"
        if not metrics_path.exists():
            logger.info(
                "Initial metrics cache miss: program=%s sha256=%s",
                program_name,
                source_hash[:12],
            )
            return None

        try:
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
        except Exception as exc:
            logger.warning(
                "Initial metrics cache read failed: program=%s sha256=%s path=%s error=%s",
                program_name,
                source_hash[:12],
                metrics_path,
                exc,
            )
            return None

        if not isinstance(metrics, dict):
            logger.warning(
                "Initial metrics cache ignored non-object results: program=%s path=%s",
                program_name,
                metrics_path,
            )
            return None

        if "combined_score" not in metrics and "fitness" in metrics:
            metrics["combined_score"] = metrics["fitness"]

        manifest_entry = (
            self._initial_metrics_cache_manifest.get("entries", {}).get(source_hash)
            if self._initial_metrics_cache_manifest
            else None
        )
        source_code_id = (
            manifest_entry.get("source_code_id")
            if isinstance(manifest_entry, dict)
            else None
        )
        logger.info(
            "Initial metrics cache hit: program=%s sha256=%s source_code_id=%s metrics=%s",
            program_name,
            source_hash[:12],
            source_code_id or "unknown",
            format_metrics(metrics),
        )

        # Materialize cached artifacts under results_all/ to imitate validation output.
        try:
            self._materialize_cached_initial_program_results_all(
                program_name=program_name,
                source_hash=source_hash,
                metrics=metrics,
            )
        except Exception as exc:
            logger.warning(
                "Failed to materialize cached results_all entry: program=%s sha256=%s error=%s",
                program_name,
                source_hash[:12],
                exc,
            )

        return metrics

    async def _add_initial_programs_from_dir(self, start_iteration: int) -> None:
        """Load, evaluate, and add all .py files from a directory as initial programs."""
        programs_dir = Path(self.initial_programs_dir)
        py_files = sorted(programs_dir.glob("*.py"))
        if not py_files:
            logger.warning(f"No .py files found in {programs_dir}")
            return

        logger.info(f"Loading {len(py_files)} initial programs from {programs_dir}")
        if self.initial_program_metrics_cache is not None:
            logger.info(
                "Initial program metrics cache path: %s",
                self.initial_program_metrics_cache,
            )

        first_program = None
        cache_hits = 0
        cache_misses = 0
        cached_best_candidates: list[tuple[float, str]] = []
        for i, py_file in enumerate(py_files):
            solution = py_file.read_text()
            program_id = str(uuid.uuid4())

            cached_metrics = self._load_cached_initial_metrics(
                program_name=py_file.stem,
                solution=solution,
            )
            eval_artifacts = {}
            if cached_metrics is not None:
                cache_hits += 1
                metrics = cached_metrics
            else:
                if self.initial_program_metrics_cache is not None:
                    cache_misses += 1
                eval_result = await self.discovery_controller.evaluator.evaluate_program(
                    solution, program_id
                )
                metrics = eval_result.metrics
                eval_artifacts = eval_result.artifacts

            program = get_program(
                self.config, solution, program_id, metrics, start_iteration
            )
            source_hash = self._initial_program_cache_key(solution)
            manifest_entry = self._initial_metrics_cache_manifest_entry(source_hash)
            program.metadata = {
                "source": "initial_program",
                "strategy_name": py_file.stem,
                "metrics_source": "cache" if cached_metrics is not None else "evaluation",
            }
            cached_agent_outputs: Dict[str, Any] = {}
            if cached_metrics is not None:
                cached_agent_outputs = self._cached_initial_agent_outputs(source_hash)
                if cached_agent_outputs:
                    program.metadata["agent_outputs"] = cached_agent_outputs
                    logger.info(
                        "Loaded cached initial agent outputs: program=%s sha256=%s agents=%s",
                        py_file.stem,
                        source_hash[:12],
                        sorted(cached_agent_outputs),
                    )
                cache_entry_dir = self._initial_metrics_cache_entry_dir(source_hash)
                eval_artifacts = self._cached_initial_artifacts(source_hash)
                eval_artifacts["cache_entry_dir"] = str(cache_entry_dir) if cache_entry_dir else None
            if isinstance(manifest_entry, dict) and isinstance(manifest_entry.get("source_code_id"), str):
                source_code_id = str(manifest_entry.get("source_code_id"))
                program.metadata["source_code_id"] = source_code_id
                if cached_metrics is not None:
                    results_all_dir = self._initial_results_all_dir()
                    eval_artifacts["results_all_dir"] = (
                        str(results_all_dir / source_code_id)
                        if results_all_dir
                        else None
                    )
                    eval_artifacts["lc_mapf_code_id"] = source_code_id
                    try:
                        best_flag = int(manifest_entry.get("best_generator", 0) or 0)
                    except Exception:
                        best_flag = 0
                    if best_flag == 1:
                        cached_best_candidates.append((float(get_score(metrics)), source_code_id))
            program.artifacts = eval_artifacts

            if self._should_run_initial_program_agents(program):
                program = await self._run_initial_program_agents(program)
                if cached_metrics is not None and not cached_agent_outputs:
                    self._backfill_initial_agent_artifacts_to_cache(source_hash, program)

            self.database.add(program)

            score = get_score(metrics)
            logger.info(
                f"Added initial program {i + 1}/{len(py_files)}: "
                f"{py_file.stem} (score={score:.2f}, "
                f"metrics_source={program.metadata['metrics_source']})"
            )

            if first_program is None:
                first_program = program

        if first_program is not None:
            try:
                self.database.initial_program_id = first_program.id
                self.database.initial_program_score = get_score(first_program.metrics or {})
            except Exception as e:
                logger.warning(f"Failed to set initial program score: {e}")

        # Replay at most one cached seed's best side effects using current-run scores.
        if cached_best_candidates:
            if len(cached_best_candidates) > 1:
                logger.warning(
                    "Multiple cached seeds were historically marked best; replaying only the highest-score seed: %s",
                    cached_best_candidates,
                )
            _, best_source_code_id = max(cached_best_candidates, key=lambda item: item[0])
            try:
                self._replay_cached_best_side_effects([best_source_code_id])
            except Exception as exc:
                logger.warning("Failed to replay cached best side effects: %s", exc)

        if self.initial_program_metrics_cache is not None:
            logger.info(
                "Initial metrics cache summary: hits=%d misses=%d total=%d",
                cache_hits,
                cache_misses,
                len(py_files),
            )

    def _should_run_initial_program_agents(self, program: Program) -> bool:
        if not bool(getattr(self.config.search, "evomapf_initial_agents", False)):
            return False
        if program.metadata.get("agent_outputs"):
            return False
        return hasattr(self.discovery_controller, "run_initial_program_agents")

    async def _run_initial_program_agents(self, program: Program) -> Program:
        runner = getattr(self.discovery_controller, "run_initial_program_agents")
        updated = await runner(program)
        return updated if isinstance(updated, Program) else program

    def _replay_cached_best_side_effects(self, source_code_ids: list[str]) -> None:
        """Replay best checkpoint/dataset side effects for cached seed runs.

        This is LC-MAPF specific; it's invoked only when an initial-program metrics
        cache is enabled and the cache manifest contains best_generator=1 entries.
        """
        project_root = os.environ.get("PROJECT_ROOT")
        if not project_root:
            logger.warning("PROJECT_ROOT not set; cannot replay cached best side effects")
            return

        try:
            problem_dir = str(Path(self.evaluation_file).resolve().parent)
        except Exception as exc:
            logger.warning(
                "Cannot derive problem_dir from evaluation file %s; skipping cached best replay (error=%s)",
                self.evaluation_file,
                exc,
            )
            return

        import sys

        if problem_dir not in sys.path:
            sys.path.insert(0, problem_dir)

        try:
            from validate import apply_best_side_effects_from_results_all  # type: ignore
        except Exception as exc:
            logger.warning(
                "Cached best replay skipped: could not import apply_best_side_effects_from_results_all from %s (error=%s)",
                problem_dir,
                exc,
            )
            return

        results_all_dir = self._initial_results_all_dir()
        if results_all_dir is None:
            logger.warning("No results_all directory configured; cannot replay cached best side effects")
            return

        root_path = Path(project_root)
        previous_results_all = os.environ.get("LC_MAPF_RESULTS_ALL_DIR")
        os.environ["LC_MAPF_RESULTS_ALL_DIR"] = str(results_all_dir)
        try:
            for code_id in source_code_ids:
                logger.info(
                    "Replaying cached best side effects: source_code_id=%s results_all_dir=%s",
                    code_id,
                    results_all_dir,
                )
                apply_best_side_effects_from_results_all(root_path, code_id)
        finally:
            if previous_results_all is None:
                os.environ.pop("LC_MAPF_RESULTS_ALL_DIR", None)
            else:
                os.environ["LC_MAPF_RESULTS_ALL_DIR"] = previous_results_all

    # ------------------------------------------------------------------
    # Monitor and feedback setup
    # ------------------------------------------------------------------

    def _start_monitor(self, max_iterations: int):
        if not self.config.monitor.enabled:
            return None
        try:
            from skydiscover.extras.monitor import MonitorServer, create_monitor_callback

            server = MonitorServer(
                host=self.config.monitor.host,
                port=self.config.monitor.port,
                max_solution_length=self.config.monitor.max_solution_length,
            )
            server.set_config_summary(f"{self.name} | max_iter={max_iterations}")
            server.start()

            callback = create_monitor_callback(server, self.database, time.time())
            self.discovery_controller.monitor_callback = callback

            url = f"http://localhost:{server.port}/"
            print(f"\n  Live monitor: {url}\n", flush=True)
            logger.info(f"Live monitor: {url}")
            return server
        except Exception as e:
            logger.warning(f"Failed to start monitor: {e}")
            return None

    def _setup_human_feedback(self, monitor_server) -> None:
        if not (self.config.human_feedback_enabled or monitor_server):
            return
        try:
            from skydiscover.context_builder import HumanFeedbackReader

            path = self.config.human_feedback_file or os.path.join(
                self.output_dir, "human_feedback.md"
            )
            mode = getattr(self.config, "human_feedback_mode", "append")
            reader = HumanFeedbackReader(path, mode=mode)
            self.discovery_controller.feedback_reader = reader
            if monitor_server:
                monitor_server.set_feedback_reader(reader)
            logger.info(f"Human feedback: {path}")
        except Exception as e:
            logger.warning(f"Failed to set up human feedback: {e}")

    def _setup_monitor_summary(self, monitor_server) -> None:
        if not (monitor_server and self.config.monitor.summary_model):
            return
        try:
            monitor_server.configure_summary(
                model=self.config.monitor.summary_model,
                api_key=self.config.monitor.summary_api_key or "",
                api_base=self.config.monitor.summary_api_base,
                top_k=self.config.monitor.summary_top_k,
                interval=self.config.monitor.summary_interval,
            )
        except Exception as e:
            logger.warning(f"Failed to configure AI summary: {e}")

    def _push_existing_to_monitor(self) -> None:
        if not (self.discovery_controller.monitor_callback and self.database.programs):
            return
        for prog in self.database.programs.values():
            try:
                self.discovery_controller.monitor_callback(
                    prog, getattr(prog, "iteration_found", 0)
                )
            except Exception:
                logger.debug("Monitor callback failed for program %s", prog.id, exc_info=True)
        logger.info(f"Pushed {len(self.database.programs)} existing program(s) to monitor")

    def _install_signal_handlers(self) -> None:
        def on_signal(signum, frame):
            logger.info(f"Signal {signum} received, shutting down...")
            if self.discovery_controller is not None:
                self.discovery_controller.request_shutdown()

            def force_exit(signum, frame):
                sys.exit(128 + signum)

            # After the first termination signal, ensure subsequent SIGINT/SIGTERM
            # cause an immediate exit instead of re-running the soft handler.
            signal.signal(signal.SIGINT, force_exit)
            signal.signal(signal.SIGTERM, force_exit)

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

    # ------------------------------------------------------------------
    # Checkpointing and saving
    # ------------------------------------------------------------------

    def _sync_database(self) -> None:
        """Ensure we have the controller's latest database"""
        db = getattr(self.discovery_controller, "database", None)
        if db is not None and db is not self.database:
            self.database = db

    def _setup_logging(self) -> None:
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        setup_search_logging(log_level=self.config.log_level, log_dir=log_dir, name=self.name)

    def _load_initial_program(self) -> str:
        with open(self.initial_program_path, "r") as f:
            return f.read()

    def _save_checkpoint(self, iteration: int) -> None:
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        self.database.save(checkpoint_path, iteration)

        best = self._get_best_program()
        if best:
            with open(
                os.path.join(checkpoint_path, f"best_program{self.file_extension}"), "w"
            ) as f:
                f.write(best.solution)
            with open(os.path.join(checkpoint_path, "best_program_info.json"), "w") as f:
                from skydiscover.search.utils.checkpoint_manager import SafeJSONEncoder

                json.dump(
                    {
                        "id": best.id,
                        "generation": best.generation,
                        "iteration": best.iteration_found,
                        "current_iteration": iteration,
                        "metrics": best.metrics,
                        "language": best.language,
                        "timestamp": best.timestamp,
                        "saved_at": time.time(),
                    },
                    f,
                    indent=2,
                    cls=SafeJSONEncoder,
                )
            logger.info(f"Checkpoint {iteration}: best={format_metrics(best.metrics)}")

        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.database.load(checkpoint_path)
        logger.info(f"Loaded checkpoint (iteration {self.database.last_iteration})")

    def _get_best_program(self) -> Optional[Program]:
        if self.database.best_program_id:
            prog = self.database.get(self.database.best_program_id)
            if prog:
                return prog
        return self.database.get_best_program()

    def _save_best_program(self, program: Program) -> None:
        best_dir = os.path.join(self.output_dir, "best")
        os.makedirs(best_dir, exist_ok=True)

        code_path = os.path.join(best_dir, f"best_program{self.file_extension}")
        with open(code_path, "w") as f:
            f.write(program.solution)

        info_path = os.path.join(best_dir, "best_program_info.json")
        with open(info_path, "w") as f:
            from skydiscover.search.utils.checkpoint_manager import SafeJSONEncoder

            json.dump(
                {
                    "id": program.id,
                    "generation": program.generation,
                    "iteration": program.iteration_found,
                    "timestamp": program.timestamp,
                    "parent_id": program.parent_id,
                    "metrics": program.metrics,
                    "language": program.language,
                    "saved_at": time.time(),
                },
                f,
                indent=2,
                cls=SafeJSONEncoder,
            )

        if self.config.language == "image" and program.metadata:
            img = program.metadata.get("image_path")
            if img and os.path.exists(img):
                import shutil

                shutil.copy2(img, os.path.join(best_dir, "best_image" + os.path.splitext(img)[1]))

        logger.info(f"Best program saved to {best_dir}")
