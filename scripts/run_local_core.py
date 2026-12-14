#!/usr/bin/env python3
"""Single-node supervisor for the supplementary EvoMAPF LC-MAPF pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = "state.json"
LOCK_FILE = ".supervisor.lock"


class ReleaseError(RuntimeError):
    pass


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ReleaseError(f"Expected a YAML mapping: {path}")
    return value


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def config_digest(profile: dict[str, Any]) -> str:
    payload = yaml.safe_dump(profile, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ReleaseError(f"Configuration section '{key}' must be a mapping")
    return value


def load_profile(path: Path) -> dict[str, Any]:
    profile = read_yaml(path)
    experiment = require_mapping(profile, "experiment")
    search = require_mapping(profile, "search")
    resources = require_mapping(profile, "resources")
    data = require_mapping(profile, "data")
    require_mapping(profile, "runtime")
    for section, keys in (
        (experiment, ("name", "runs_root", "initial_checkpoint")),
        (search, ("evaluator", "config", "initial_programs_dir", "initial_program_files", "iterations")),
        (resources, ("validation_gpu", "training_gpus")),
        (data, ("base_datasets",)),
    ):
        missing = [key for key in keys if key not in section]
        if missing:
            raise ReleaseError(f"Missing configuration fields: {', '.join(missing)}")
    programs = search["initial_program_files"]
    if not isinstance(programs, list) or not programs or not all(isinstance(item, str) for item in programs):
        raise ReleaseError("search.initial_program_files must be a non-empty list of file names")
    if int(search["iterations"]) <= 0:
        raise ReleaseError("search.iterations must be positive")
    training_gpus = resources["training_gpus"]
    if not isinstance(training_gpus, list) or not training_gpus:
        raise ReleaseError("resources.training_gpus must be a non-empty list")
    gpu_ids = [int(resources["validation_gpu"]), *(int(value) for value in training_gpus)]
    if any(value < 0 for value in gpu_ids):
        raise ReleaseError("GPU indices must be non-negative")
    return profile


def available_gpus() -> list[int]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise ReleaseError("nvidia-smi is unavailable; an NVIDIA CUDA host is required") from exc
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def preflight(
    profile: dict[str, Any], *, check_api: bool, check_gpus: bool, check_data: bool = True
) -> list[str]:
    errors: list[str] = []
    search = profile["search"]
    experiment = profile["experiment"]
    resources = profile["resources"]
    required_files = [
        resolve_path(experiment["initial_checkpoint"]),
        resolve_path(search["evaluator"]),
        resolve_path(search["config"]),
        ROOT / "LC-MAPF" / "lacam" / "liblacam.so",
    ]
    for path in required_files:
        if not path.is_file():
            errors.append(f"missing required file: {path}")
    initial_dir = resolve_path(search["initial_programs_dir"])
    for name in search["initial_program_files"]:
        if not (initial_dir / name).is_file():
            errors.append(f"missing initial generator: {initial_dir / name}")
    base = require_mapping(profile["data"], "base_datasets")
    for key in ("mazes", "house", "random"):
        if key not in base:
            errors.append(f"missing data.base_datasets.{key}")
            continue
        if check_data:
            path = resolve_path(base[key])
            if not path.is_dir() or not any(path.iterdir()):
                errors.append(f"base replay corpus is missing or empty: {path}")
    for executable in ("uv", "cmake", "make"):
        if shutil.which(executable) is None:
            errors.append(f"required executable is not on PATH: {executable}")
    if check_api:
        if not os.environ.get("OPENAI_API_KEY"):
            errors.append("OPENAI_API_KEY is not set")
        if not (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")):
            errors.append("OPENAI_BASE_URL or OPENAI_API_BASE is not set")
    if check_gpus:
        try:
            present = set(available_gpus())
            requested = {int(resources["validation_gpu"]), *(int(v) for v in resources["training_gpus"])}
            missing = sorted(requested - present)
            if missing:
                errors.append(f"requested GPU indices unavailable: {missing}; available={sorted(present)}")
        except ReleaseError as exc:
            errors.append(str(exc))
    return errors


def runtime_environment(profile: dict[str, Any]) -> dict[str, str]:
    sys.path.insert(0, str(ROOT))
    from problems.evomapf.runtime_config import RuntimeConfig, _apply_overrides
    runtime = _apply_overrides(RuntimeConfig(), profile["runtime"])
    values = runtime.as_env()
    base = profile["data"]["base_datasets"]
    values.update({
        "LC_MAPF_BASE_DATA_MAZES": str(resolve_path(base["mazes"])),
        "LC_MAPF_BASE_DATA_HOUSE": str(resolve_path(base["house"])),
        "LC_MAPF_BASE_DATA_RANDOM": str(resolve_path(base["random"])),
        "LC_MAPF_LIVE_OVERRIDES": "0",
    })
    return values


def write_shell_environment(path: Path, values: dict[str, str]) -> None:
    lines = [f"export {key}={shlex.quote(str(value))}" for key, value in sorted(values.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_state(run_dir: Path, state: dict[str, Any]) -> None:
    temporary = run_dir / f"{STATE_FILE}.tmp"
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(run_dir / STATE_FILE)


def read_state(run_dir: Path) -> dict[str, Any]:
    path = run_dir / STATE_FILE
    if not path.is_file():
        raise ReleaseError(f"Run state not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    if not isinstance(state, dict):
        raise ReleaseError(f"Invalid run state: {path}")
    return state


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def acquire_lock(run_dir: Path) -> int:
    lock = run_dir / LOCK_FILE
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        try:
            old_pid = int(lock.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = None
        if process_alive(old_pid):
            raise ReleaseError(f"Another supervisor owns this run (pid={old_pid})") from exc
        raise ReleaseError(f"Stale supervisor lock found: {lock}; inspect before removing it") from exc
    os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    return fd


def make_run(profile: dict[str, Any], profile_path: Path) -> tuple[Path, dict[str, Any]]:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = resolve_path(profile["experiment"]["runs_root"]) / f"{profile['experiment']['name']}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("results", "results_all", "lacam_failed", "logs", "worker_ready", "search"):
        (run_dir / name).mkdir()
    (run_dir / "results" / "best_results").mkdir()
    (run_dir / "results" / "best_dataset").mkdir()
    checkpoint = resolve_path(profile["experiment"]["initial_checkpoint"])
    shutil.copy2(checkpoint, run_dir / "results" / "best_results" / "best_checkpoint.pt")
    staged = run_dir / "initial_programs"
    staged.mkdir()
    source_dir = resolve_path(profile["search"]["initial_programs_dir"])
    for name in profile["search"]["initial_program_files"]:
        shutil.copy2(source_dir / name, staged / name)
    frozen_profile = run_dir / "profile.yaml"
    shutil.copy2(profile_path, frozen_profile)
    shutil.copy2(resolve_path(profile["search"]["config"]), run_dir / "skydiscover.yaml")
    state = {
        "schema_version": 1, "status": "prepared",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "profile_path": str(frozen_profile), "config_sha256": config_digest(profile),
        "initial_program_count": len(profile["search"]["initial_program_files"]),
        "target_iterations": int(profile["search"]["iterations"]),
        "search_output": str(run_dir / "search"), "pids": {},
    }
    write_state(run_dir, state)
    return run_dir, state

def build_environment(profile: dict[str, Any], run_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(runtime_environment(profile))
    env.update({
        "PROJECT_ROOT": str(ROOT),
        "RESULTS_DIR": str(run_dir / "results"),
        "LC_MAPF_RESULTS_DIR": str(run_dir / "results"),
        "LC_MAPF_RESULTS_ALL_DIR": str(run_dir / "results_all"),
        "LC_MAPF_LACAM_FAILED_DIR": str(run_dir / "lacam_failed"),
        "PYTHONUNBUFFERED": "1",
    })
    run_env = run_dir / "results" / ".lc_evomapf_env"
    active = run_dir / "results" / ".lc_evomapf_active"
    env["LC_MAPF_EVOMAPF_RUN_ENV_FILE"] = str(run_env)
    env["LC_MAPF_EVOMAPF_RUN_ACTIVE_FILE"] = str(active)
    write_shell_environment(run_env, {
        key: value for key, value in env.items()
        if key.startswith("LC_MAPF_") or key in {"PROJECT_ROOT", "RESULTS_DIR"}
    })
    active.write_text("active\n", encoding="utf-8")
    return env


def spawn(name: str, command: list[str], run_dir: Path, env: dict[str, str]) -> subprocess.Popen[Any]:
    log_path = run_dir / "logs" / f"{name}.log"
    log_handle = log_path.open("ab", buffering=0)
    process = subprocess.Popen(
        command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
        stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
    )
    log_handle.close()
    return process


def stop_process(process: subprocess.Popen[Any], timeout: int) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=timeout)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=30)


def wait_for_ready(paths: list[Path], children: dict[str, subprocess.Popen[Any]], timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        dead = [name for name, process in children.items() if process.poll() is not None]
        if dead:
            raise ReleaseError(f"Child process exited before readiness: {dead}")
        if all(path.is_file() for path in paths):
            return
        time.sleep(0.5)
    missing = [str(path) for path in paths if not path.is_file()]
    raise ReleaseError(f"Timed out waiting for worker readiness: {missing}")


def dirty_boundary_reasons(run_dir: Path) -> list[str]:
    reasons: list[str] = []
    for signals in (run_dir / "results").glob("*/signals"):
        for prefix in ("LC_MAPF_VALIDATE", "TRAIN_AND_BENCHMARK"):
            started = (signals / f".{prefix}_START").exists() or (signals / f".{prefix}_CLAIM").exists()
            finished = (signals / f".{prefix}_END").exists() or (signals / f".{prefix}_ERROR").exists()
            if started and not finished:
                reasons.append(f"unfinished {prefix} request: {signals.parent.name}")
        if (signals / ".DONE").exists() and not (signals / ".DONE_END").exists():
            reasons.append(f"unfinished promotion decision: {signals.parent.name}")
    return reasons


def latest_checkpoint(search_dir: Path) -> tuple[int, Path] | None:
    values: list[tuple[int, Path]] = []
    for path in (search_dir / "checkpoints").glob("checkpoint_*"):
        if not path.is_dir():
            continue
        try:
            iteration = int(path.name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        values.append((iteration, path))
    return max(values, default=None, key=lambda item: item[0])


def supervise(profile: dict[str, Any], run_dir: Path, state: dict[str, Any], *, resume: bool) -> int:
    lock_fd = acquire_lock(run_dir)
    resources = profile["resources"]
    env = build_environment(profile, run_dir)
    children: dict[str, subprocess.Popen[Any]] = {}
    stopping = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    previous_int = signal.signal(signal.SIGINT, request_stop)
    previous_term = signal.signal(signal.SIGTERM, request_stop)
    try:
        children["done_monitor"] = spawn(
            "done_monitor",
            ["uv", "run", "python", "run_scripts/done_monitor.py",
             "--poll-interval", str(int(resources.get("done_poll_seconds", 5))),
             "--results-dir", str(run_dir / "results")],
            run_dir, env.copy(),
        )
        validate_env = env.copy()
        validate_env["CUDA_VISIBLE_DEVICES"] = str(int(resources["validation_gpu"]))
        validate_ready = run_dir / "worker_ready" / "validate.ready"
        validate_env["LC_MAPF_WORKER_READY_FILE"] = str(validate_ready)
        children["validate_worker"] = spawn(
            "validate_worker",
            ["bash", "run_scripts/lc_mapf_signal_worker.sh", "validate",
             str(int(resources.get("validation_poll_seconds", 5)))],
            run_dir, validate_env,
        )
        training_ids = [int(value) for value in resources["training_gpus"]]
        train_env = env.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(value) for value in training_ids)
        train_env["LC_MAPF_TRAIN_GPUS"] = str(len(training_ids))
        train_ready = run_dir / "worker_ready" / "train.ready"
        train_env["LC_MAPF_WORKER_READY_FILE"] = str(train_ready)
        children["train_worker"] = spawn(
            "train_worker",
            ["bash", "run_scripts/lc_mapf_signal_worker.sh", "train",
             str(int(resources.get("training_poll_seconds", 5)))],
            run_dir, train_env,
        )
        wait_for_ready(
            [validate_ready, train_ready], children,
            int(resources.get("startup_timeout_seconds", 120)),
        )
        command = [
            "uv", "run", "skydiscover-run",
            str(resolve_path(profile["search"]["evaluator"])),
            "--config", str(run_dir / "skydiscover.yaml"),
            "--initial-programs-dir", str(run_dir / "initial_programs"),
            "--output", str(run_dir / "search"),
        ]
        api_base = env.get("OPENAI_API_BASE") or env.get("OPENAI_BASE_URL")
        if api_base:
            command.extend(["--api-base", api_base])
        model_override = env.get("EVOMAPF_MODEL")
        if model_override:
            # Select the OpenAI-compatible client while preserving the endpoint's
            # literal model IDs, including OpenRouter's vendor/model prefixes.
            models = ",".join(f"openai/{name.strip()}" for name in model_override.split(","))
            command.extend(["--model", models])
        if resume:
            checkpoint = latest_checkpoint(run_dir / "search")
            if checkpoint is None:
                raise ReleaseError("No SkyDiscover checkpoint is available for resume")
            completed, checkpoint_path = checkpoint
            remaining = int(state["target_iterations"]) - completed
            if remaining <= 0:
                raise ReleaseError("The requested iteration budget is already complete")
            command.extend(["--checkpoint", str(checkpoint_path), "--iterations", str(remaining)])
        else:
            command.extend(["--iterations", str(int(profile["search"]["iterations"]))])
        evolution_env = env.copy()
        evolution_env["CUDA_VISIBLE_DEVICES"] = ""
        children["evolution"] = spawn("evolution", command, run_dir, evolution_env)
        state.update({
            "status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "supervisor_pid": os.getpid(),
            "pids": {name: process.pid for name, process in children.items()},
        })
        write_state(run_dir, state)
        print(f"Run directory: {run_dir}", flush=True)
        print(f"Evolution log: {run_dir / 'logs' / 'evolution.log'}", flush=True)
        while True:
            if stopping:
                state["status"] = "stopping"
                write_state(run_dir, state)
                break
            evolution_status = children["evolution"].poll()
            if evolution_status is not None:
                if evolution_status == 0:
                    state.update({
                        "status": "completed",
                        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    })
                    write_state(run_dir, state)
                    return 0
                raise ReleaseError(f"SkyDiscover exited with status {evolution_status}")
            dead = [name for name, process in children.items()
                    if name != "evolution" and process.poll() is not None]
            if dead:
                raise ReleaseError(f"Critical child process exited unexpectedly: {dead}")
            time.sleep(1)
        state.update({"status": "stopped", "stopped_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        write_state(run_dir, state)
        return 130
    except Exception as exc:
        state.update({
            "status": "failed", "error": str(exc),
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        write_state(run_dir, state)
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        timeout = int(resources.get("shutdown_timeout_seconds", 300))
        if "evolution" in children:
            stop_process(children["evolution"], timeout)
        for name in ("validate_worker", "train_worker", "done_monitor"):
            if name in children:
                stop_process(children[name], min(timeout, 60))
        (run_dir / "results" / ".lc_evomapf_active").unlink(missing_ok=True)
        os.close(lock_fd)
        (run_dir / LOCK_FILE).unlink(missing_ok=True)
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)

def command_check(args: argparse.Namespace) -> int:
    profile_path = resolve_path(args.config)
    profile = load_profile(profile_path)
    errors = preflight(
        profile,
        check_api=not args.skip_api_check,
        check_gpus=not args.skip_gpu_check,
        check_data=not args.skip_data_check,
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Preflight passed: {profile_path}")
    return 0


def command_start(args: argparse.Namespace) -> int:
    profile_path = resolve_path(args.config)
    profile = load_profile(profile_path)
    errors = preflight(profile, check_api=True, check_gpus=True)
    if errors:
        raise ReleaseError("Preflight failed:\n  - " + "\n  - ".join(errors))
    run_dir, state = make_run(profile, profile_path)
    return supervise(profile, run_dir, state, resume=False)


def command_resume(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = read_state(run_dir)
    profile = load_profile(run_dir / "profile.yaml")
    if config_digest(profile) != state.get("config_sha256"):
        raise ReleaseError("Frozen run configuration does not match the recorded digest")
    reasons = dirty_boundary_reasons(run_dir)
    if reasons:
        raise ReleaseError("Resume is allowed only at a completed boundary:\n  - " + "\n  - ".join(reasons))
    errors = preflight(profile, check_api=True, check_gpus=True)
    if errors:
        raise ReleaseError("Preflight failed:\n  - " + "\n  - ".join(errors))
    return supervise(profile, run_dir, state, resume=True)

