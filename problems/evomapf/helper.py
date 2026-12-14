"""Backwards-compatibility shim for legacy `from helper import ...` imports."""

try:
    from .problem_utils import *  # type: ignore  # noqa: F403,F401
    from .stages import *  # type: ignore  # noqa: F403,F401
except ImportError:
    from problem_utils import *  # type: ignore  # noqa: F403,F401
    from stages import *  # type: ignore  # noqa: F403,F401
