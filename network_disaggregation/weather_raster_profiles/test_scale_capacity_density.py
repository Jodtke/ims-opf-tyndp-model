from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def test_scale_capacity_density_preserves_other_variables(tmp_path):
    profile = tmp_path / "availability_offshore.nc"
    manifest = tmp_path / "density_adjustment.json"
    script = Path(__file__).with_name("scale_capacity_density.py")

    with Dataset(profile, "w") as dataset:
        dataset.createDimension("cell", 3)
        capacity = dataset.createVariable("p_nom_max_offwind", "f4", ("cell",))
        protected = dataset.createVariable("availability_offwind", "f4", ("cell",))
        capacity[:] = np.array([1.0, 2.5, 0.0], dtype=np.float32)
        protected[:] = np.array([0.2, 0.4, 0.8], dtype=np.float32)
        dataset.setncattr("capacity_per_sqkm_offwind", "5.0")

    subprocess.run(
        [
            sys.executable,
            script,
            "--input",
            str(profile),
            "--resource",
            "offwind",
            "--old-density",
            "5",
            "--new-density",
            "20",
            "--manifest",
            str(manifest),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with Dataset(profile) as dataset:
        np.testing.assert_array_equal(
            dataset.variables["p_nom_max_offwind"][:],
            np.array([4.0, 10.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            dataset.variables["availability_offwind"][:],
            np.array([0.2, 0.4, 0.8], dtype=np.float32),
        )
        assert float(dataset.getncattr("capacity_per_sqkm_offwind")) == 20.0

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["scale_factor"] == 4.0
    assert payload["old_p_nom_max_sum_mw"] == 3.5
    assert payload["new_p_nom_max_sum_mw"] == 14.0
