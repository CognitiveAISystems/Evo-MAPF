"""Run the paper-evidence builder from the repository root."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "paper_artifacts"
    sys.path.insert(0, str(directory))
    runpy.run_path(str(directory / "build.py"), run_name="__main__")
