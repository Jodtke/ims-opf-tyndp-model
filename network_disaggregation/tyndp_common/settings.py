"""Data locations shared by the allocation stages and GTEP configuration files."""

import sys
from pathlib import Path, PurePath

# The domain CLIs can also be invoked directly from their component directory.
repository = str(Path(__file__).resolve().parents[2])
if repository not in sys.path:
    sys.path.insert(0, repository)
from paper_paths import DATA_ROOT, REPOSITORY_ROOT, RESULTS_ROOT, configured_path

PROJECT_ROOT = DATA_ROOT / "network"
RAW_DATA_ROOT = DATA_ROOT / "raw"
MAINTENANCE_INPUT_ROOT = DATA_ROOT / "inputs" / "paper"
MAINTENANCE_RESULTS_ROOT = RESULTS_ROOT
ATLITE_PROFILE_DIR = PROJECT_ROOT / "renewables" / "atlite_copy" / "corine_luisa_wdpa_onoff_acdc"
EXTERNAL_DATA_ROOT = DATA_ROOT / "external"
CUTOUT_ROOT = DATA_ROOT / "cutouts"
FCUC_REPO = configured_path("PAPER_FCUC_REPO", EXTERNAL_DATA_ROOT / "fc-ruc-dcopf")
IMS_2025_RUNS = {
    f"IMS_2025_K{budget}": str(configured_path(
        f"PAPER_IMS_2025_K{budget}", RESULTS_ROOT / f"paper{budget}/2025/w17_w16/ims_2025"
    ))
    for budget in (128, 256)
}


def root_variables(data_root: PurePath | None = None) -> dict[str, str]:
    """Supply the dataset and code locations referenced by YAML templates."""
    root = DATA_ROOT if data_root is None else data_root
    return {
        **IMS_2025_RUNS,
        "DATA_ROOT": str(root),
        "PROJECT_ROOT": str(root / "network"),
        "RAW_DATA_ROOT": str(root / "raw"),
        "MAINTENANCE_INPUT_ROOT": str(root / "inputs" / "paper"),
        "EXTERNAL_DATA_ROOT": str(root / "external"),
        "CUTOUT_ROOT": str(root / "cutouts"),
        "RESULTS_ROOT": str(RESULTS_ROOT),
        "FCUC_REPO": str(FCUC_REPO),
        "MAINTENANCE_REPO": str(REPOSITORY_ROOT / "maintenance_model"),
    }
