"""Print LC-MAPF runtime configuration as shell exports."""

from __future__ import annotations

from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems.evomapf.runtime_config import load_runtime_config


def main() -> int:
    config = load_runtime_config()
    for key, value in config.as_env().items():
        print(f"export {key}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
