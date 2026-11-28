"""Filesystem layout shared by the GTEP and IMS workflows.

Set the environment variables before starting a workflow. Absolute paths and
paths relative to the repository root are both supported.
"""

import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parent


def configured_path(variable: str, default: Path) -> Path:
    value = Path(os.environ.get(variable) or default).expanduser()
    return (REPOSITORY_ROOT / value).resolve()


DATA_ROOT = configured_path("PAPER_DATA_ROOT", REPOSITORY_ROOT / "data")
RESULTS_ROOT = configured_path("PAPER_RESULTS_ROOT", REPOSITORY_ROOT / "results")
