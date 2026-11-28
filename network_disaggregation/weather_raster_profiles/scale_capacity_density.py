"""Atomically rescale a raster-profile capacity-density variable."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--resource", choices=("pv", "onwind", "offwind"), required=True)
    parser.add_argument("--old-density", type=float, required=True)
    parser.add_argument("--new-density", type=float, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main() -> None:
    args = parse_args()
    path = args.input.absolute()
    if args.old_density <= 0.0 or args.new_density <= 0.0:
        raise ValueError("Capacity densities must be positive.")
    if not path.is_file():
        raise FileNotFoundError(path)

    capacity_variable = f"p_nom_max_{args.resource}"
    density_attribute = f"capacity_per_sqkm_{args.resource}"
    temporary = path.with_name(f"{path.name}.density.tmp")
    before_sha256 = file_hash(path)

    with Dataset(path, "r") as dataset:
        dataset.set_auto_mask(False)
        if capacity_variable not in dataset.variables:
            raise KeyError(f"Missing {capacity_variable} in {path}")
        observed_density = float(dataset.getncattr(density_attribute))
        if not np.isclose(observed_density, args.old_density, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"Expected {density_attribute}={args.old_density}, observed {observed_density}."
            )
        old_capacity = np.asarray(dataset.variables[capacity_variable][:]).copy()
        protected_hashes = {
            name: array_hash(np.asarray(variable[:]))
            for name, variable in dataset.variables.items()
            if name != capacity_variable
        }

    temporary.unlink(missing_ok=True)
    shutil.copy2(path, temporary)
    scale = np.float32(args.new_density / args.old_density)
    try:
        with Dataset(temporary, "r+") as dataset:
            dataset.set_auto_mask(False)
            dataset.variables[capacity_variable][:] = old_capacity * scale
            dataset.setncattr(density_attribute, str(float(args.new_density)))

        with Dataset(temporary, "r") as dataset:
            dataset.set_auto_mask(False)
            new_capacity = np.asarray(dataset.variables[capacity_variable][:]).copy()
            expected_capacity = old_capacity * scale
            if not np.array_equal(new_capacity, expected_capacity):
                raise RuntimeError(f"{capacity_variable} did not scale exactly by {float(scale)}.")
            for name, expected_hash in protected_hashes.items():
                observed_hash = array_hash(np.asarray(dataset.variables[name][:]))
                if observed_hash != expected_hash:
                    raise RuntimeError(f"Unexpected change in protected variable {name}.")
            updated_density = float(dataset.getncattr(density_attribute))
            if not np.isclose(updated_density, args.new_density, rtol=0.0, atol=1e-12):
                raise RuntimeError(f"Failed to update {density_attribute}.")

        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    payload = {
        "file": str(path),
        "capacity_variable": capacity_variable,
        "density_attribute": density_attribute,
        "old_density_mw_per_sqkm": float(args.old_density),
        "new_density_mw_per_sqkm": float(args.new_density),
        "scale_factor": float(scale),
        "old_p_nom_max_sum_mw": float(np.sum(old_capacity, dtype=np.float64)),
        "new_p_nom_max_sum_mw": float(np.sum(new_capacity, dtype=np.float64)),
        "before_sha256": before_sha256,
        "after_sha256": file_hash(path),
        "protected_variable_sha256": protected_hashes,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
