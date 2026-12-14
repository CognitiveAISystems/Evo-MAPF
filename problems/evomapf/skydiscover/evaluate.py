"""
SkyDiscover evaluator adapter for LC-MAPF map evolution.

Bridges SkyDiscover's evaluate(program_path) contract to the existing
validate(generator, code_str) pipeline. All heavy lifting (gates,
signal-file orchestration, GPU finetuning) is delegated to validate.py.
"""

from importlib import import_module
from pathlib import Path
import sys

PROBLEM_PACKAGE = "problems.evomapf"


def _ensure_import_paths() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    problem_dir = Path(__file__).resolve().parents[1]
    for path in (repo_root, problem_dir):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _load_validate_module():
    _ensure_import_paths()
    return import_module(f"{PROBLEM_PACKAGE}.validate")


def evaluate(program_path: str) -> dict:
    """Evaluate a candidate map generator program.

    Args:
        program_path: Path to a temp file containing the candidate source code.
            The code must define ``entrypoint()`` returning a ``generate_map`` callable.

    Returns:
        Dict of metrics including ``combined_score`` (= ``fitness``).
    """
    _ensure_import_paths()

    with open(program_path, "r") as f:
        code_str = f.read()

    namespace: dict = {}
    exec(compile(code_str, program_path, "exec"), namespace)

    if "entrypoint" not in namespace:
        return {"combined_score": -5001.0, "fitness": -5001.0, "is_valid": -1}

    generator = namespace["entrypoint"]()
    validate_module = _load_validate_module()
    outcome = validate_module._validate_with_code_id(generator, code_str)
    results = dict(outcome.metrics)

    results["combined_score"] = results.get("fitness", -5001.0)
    if outcome.code_id:
        results["artifacts"] = {"lc_mapf_code_id": outcome.code_id}
    return results
