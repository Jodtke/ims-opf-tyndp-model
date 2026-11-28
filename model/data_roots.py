"""Storage layout used by the maintenance model and the network data pipeline."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

# The matrix drivers also run directly from the model directory.
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from paper_paths import DATA_ROOT, RESULTS_ROOT

PROJECT_ROOT = DATA_ROOT / "network"
RAW_DATA_ROOT = DATA_ROOT / "raw"
EXTERNAL_DATA_ROOT = DATA_ROOT / "external"
MAINTENANCE_ROOT = DATA_ROOT
PAPER_FIGURES_DIRECTORY = "figures"
MAINTENANCE_INPUT_ROOT = DATA_ROOT / "inputs" / "paper"
CEP_INPUT_ROOT = DATA_ROOT / "inputs" / "cep"
MAINTENANCE_OUTPUT_ROOT = RESULTS_ROOT
ENTSOE_RAW_ROOT = EXTERNAL_DATA_ROOT / "ENTSOE" / "ftp_server" / "Raw"

NETWORK_FAMILIES = {
    "fcrucopf_res_ward_without_A3_128k": "fcuc",
    "res_ward_without_A3_128k": "paper128",
    "res_ward_without_A3_256k": "paper256",
}


def network_family(input_model_name: str) -> str:
    """Keep other reduction methods distinct; never infer identity from k alone."""
    if input_model_name in NETWORK_FAMILIES:
        return NETWORK_FAMILIES[input_model_name]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", input_model_name):
        raise ValueError(f"Invalid network model directory name: {input_model_name!r}")
    return input_model_name


def scenario_root(root: Path, scenario) -> Path:
    """Locate a case by exact network identity, target year and model calendar."""
    profile = str(scenario.maintenance_year_profile)
    if profile not in {"jan_dec", "w17_w16"}:
        raise ValueError(f"Unknown maintenance year profile: {profile!r}")
    return Path(root) / network_family(scenario.input_model_name) / str(int(scenario.year)) / profile


def file_sha256(path: Path) -> str:
    """Hash a file in binary mode so its provenance is independent of CSV or text decoding."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
