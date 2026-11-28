from pathlib import Path
import subprocess
import sys


def test_absolute_wrapper_script_resolves_maintenance_model_namespace(tmp_path):
    repo = tmp_path / "maintenance"
    (repo / "model").mkdir(parents=True)
    (repo / "model/data_roots.py").write_text("VALUE = 42\n")
    (repo / "run_maintenance_pipeline.py").write_text(
        "from model.data_roots import VALUE\n"
        "def _common_command(**kwargs): return ['--exact-evaluation-workers', '48']\n"
        "def _initial_status(args, steps): return {'configuration': {}}\n"
        "def main():\n    assert VALUE == 42\n    return 0\n"
    )
    wrapper = Path(__file__).resolve().parents[1] / "maintenance_native.py"
    result = subprocess.run([sys.executable, "-B", str(wrapper), "--maintenance-repo", str(repo)],
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
