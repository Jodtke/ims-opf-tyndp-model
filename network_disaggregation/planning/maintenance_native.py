"""Run the unchanged maintenance supervisor with a bounded exact-evaluation pool.

Only the native common-command token --exact-evaluation-workers 48 is changed.
The original supervisor still owns all scientific options and execution order.
"""

from __future__ import annotations
import argparse
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def evaluation_workers(native, workers: int):
    """Temporarily limit exact-evaluation parallelism without changing the model.

    Match the native command token and default exactly before replacing it.
    A changed upstream interface raises an error rather than modifying an
    unintended argument; both patched functions are restored even on failure.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 48:
        raise ValueError("evaluation workers must be between 1 and the native default 48")
    original_command = native._common_command
    original_status = native._initial_status

    def command(**kwargs):
        result = list(original_command(**kwargs))
        if result.count("--exact-evaluation-workers") != 1:
            raise RuntimeError(
                "Native exact-evaluation command changed; review the resource wrapper"
            )
        position = result.index("--exact-evaluation-workers") + 1
        if position >= len(result) or result[position] != "48":
            raise RuntimeError(
                "Native exact-evaluation default changed; review the resource wrapper"
            )
        result[position] = str(workers)
        return result

    def status(args, steps):
        result = original_status(args, steps)
        result["configuration"]["exact_evaluation_workers_per_profile"] = workers
        result["resource_wrapper"] = {
            "path": str(Path(__file__).resolve()),
            "scientific_options_unchanged": True,
            "only_command_change": f"--exact-evaluation-workers 48 -> {workers}",
        }
        return result

    native._common_command = command
    native._initial_status = status
    try:
        yield
    finally:
        native._common_command = original_command
        native._initial_status = original_status


def main(argv=None):
    """Forward native arguments under the resource wrapper, then restore imports."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--maintenance-repo", type=Path, required=True)
    parser.add_argument("--evaluation-workers", type=int, default=24)
    args, native_args = parser.parse_known_args(argv)
    repo = args.maintenance_repo.resolve()
    script = repo / "run_maintenance_pipeline.py"
    if not script.is_file():
        parser.error(f"Native supervisor does not exist: {script}")
    if not 1 <= args.evaluation_workers <= 48:
        parser.error("--evaluation-workers must be 1..48")
    previous_argv = sys.argv[:]
    previous_path = sys.path[:]
    name = "_cep_maintenance_native_supervisor"
    previous_module = sys.modules.get(name)
    try:
        # Direct script execution puts planning/ on sys.path. Its model.py
        # would shadow maintenance's namespace package model/data_roots.py.
        planning_directory = Path(__file__).resolve().parent
        sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != planning_directory]
        sys.path.insert(0, str(repo))
        spec = importlib.util.spec_from_file_location(name, script)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import {script}")
        native = importlib.util.module_from_spec(spec)
        sys.modules[name] = native
        spec.loader.exec_module(native)
        sys.argv = [str(script), *native_args]
        with evaluation_workers(native, args.evaluation_workers):
            return native.main()
    finally:
        sys.argv = previous_argv
        sys.path[:] = previous_path
        if previous_module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous_module


if __name__ == "__main__":
    raise SystemExit(main())
