from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = sorted((ROOT / "problems" / "evomapf" / "initial_programs").glob("*.py"))


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", PROGRAMS, ids=lambda path: path.stem)
def test_initial_generator_contract(path: Path) -> None:
    generate = load(path).entrypoint()
    first = generate(7, width=24, height=24)
    assert first == generate(7, width=24, height=24)
    rows = first.splitlines()
    # Preserve the exact paper seed programs, including maze_generator.py's
    # historical 25x25 output for a requested 24x24 map.
    expected_size = 25 if path.name == "maze_generator.py" else 24
    assert len(rows) == expected_size
    assert all(len(row) == expected_size for row in rows)
    assert set(first) <= {".", "#", "\n"}
    assert any("." in row for row in rows)
    assert any("#" in row for row in rows)
