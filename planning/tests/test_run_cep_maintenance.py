"""Synthetic lifecycle tests: no real CEP data, optimization or external commands."""
from __future__ import annotations
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from planning import maintenance_native as native
from planning import run_cep_maintenance as runner


def write(path, text="fixture\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class Adapter:
    def __init__(self):
        self.calls = []
        self.ready = True

    def inspect_inputs(self, config, destination, **kwargs):
        self.calls.append(("inspect", config, destination, kwargs))
        return {"ready": self.ready, "status": "ready" if self.ready else "not_ready",
                "errors": [] if self.ready else ["CEP export audit has not passed"]}

    def prepare_inputs(self, config, destination, **kwargs):
        self.calls.append(("prepare", config, destination, kwargs))
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError("isolated destination is not empty")
        runner.write_json(destination / runner.MANIFEST,
                          {"status": "prepared", "source_variant": "cep", "ready": True,
                           "config_sha256": runner.sha256(config)})
        return {"status": "prepared", "source_variant": "cep"}

    def validate_prepared_inputs(self, config, destination, **kwargs):
        self.calls.append(("validate", config, destination, kwargs))
        manifest = runner.read_json(destination / runner.MANIFEST)
        return {"ready": manifest.get("source_variant") == "cep" and manifest.get("status") == "prepared",
                "errors": ["prepared manifest is not CEP"]}


class Commands:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []
        self.fail = None
        self.audit_passes = True
        self.foreign_weather = False

    def weather(self, year, profile):
        root = self.plan.input_root
        source = root / "weather_source"
        load, res, peak = [source / group / "tyndp2024" / f"{group}_{year}.csv"
                           for group in ("load", "res", "residual_load")]
        for path in (load, res, peak):
            write(path)
        directory = root / "weather_year_reduction"
        directory = directory / f"target_year_{year}" if profile == "jan_dec" else directory / "scenarios" / profile / f"target_year_{year}"
        weights, weeks = directory / "weather_year_weights.csv", directory / "maintenance_year_week_schedule.csv"
        write(weights, "Year;weight\n1982;1\n")
        write(weeks)
        runner.write_json(directory / "weather_year_weights_manifest.json", {
            "target_year": year, "maintenance_year_profile": profile, "system_inputs": True,
            "input_files": {"load": str(load), "res": str(res), "source_peak_schedule": str(peak)}})
        selection = directory / "k07" / f"weather_year_selection_target_year_{year}_k07.csv"
        write(selection)
        runner.write_json(directory / "k07" / f"weather_year_reduction_manifest_target_year_{year}_k07.json", {
            "target_year": year, "maintenance_year_profile": profile, "grid_token": self.plan.case,
            "n_representative_years_requested": 7, "n_representative_years_used": 7, "num_weeks": 52,
            "input_files": {"load": None, "res": None, "weather_weights": str(weights), "week_schedule": str(weeks)},
            "output_files": {"selection": str(selection)}})
        if self.foreign_weather:
            document = runner.read_json(directory / "weather_year_weights_manifest.json")
            foreign = root.parent / "normal_res.csv"
            write(foreign)
            document["input_files"]["res"] = str(foreign)
            runner.write_json(directory / "weather_year_weights_manifest.json", document)

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        script = Path(command[2]).name
        if self.fail and self.fail in script:
            return SimpleNamespace(returncode=7)
        if script == "weather_year_reduction.py":
            year = int(command[command.index("--target-year") + 1])
            profile = command[command.index("--maintenance-year-profile") + 1]
            self.weather(year, profile)
        elif script == "maintenance_native.py":
            dry = "--dry-run" in command
            runner.write_json(self.plan.run_dir / ("native_dry_run" if dry else "native") / "status.json",
                              {"state": "completed", "dry_run": dry,
                               "run_tag": self.plan.run_tag + ("_dry" if dry else "")})
        elif script == "maintenance_audit.py":
            target = self.plan.run_dir / "audit"
            runner.write_json(target / "maintenance_audit.json", {"status": "passed" if self.audit_passes else "failed"})
            write(target / "maintenance_audit_results.csv")
            runner.write_json(target / "maintenance_frs_handoff.json", {"status": "passed"})
        return SimpleNamespace(returncode=0)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="cep_maintenance_test_")
        self.root = Path(self.directory.name)
        project = self.root / "data/opf"
        static = self.root / "data/maintenance_optimisation/inputs/paper"
        repo = self.root / "repo/network_disaggregation"
        maint_repo = self.root / "repo/maintenance_model"
        config, audit = self.root / "config.yaml", self.root / "cep_audit.json"
        write(config, "fixture: true\n")
        runner.write_json(audit, {"status": "passed"})
        for path in (maint_repo / "run_maintenance_pipeline.py", repo / "planning/maintenance_native.py",
                     repo / "planning/maintenance_audit.py",
                     repo / "weather_year_weights/weather_year_probabilities_generation.py",
                     repo / "weather_year_weights/weather_year_reduction.py"):
            write(path)
        python = Path(__file__).resolve()
        self.plan = runner.Plan(config=config, cep_audit=audit, project=project, case=runner.CASE,
            input_root=static.parent / "input_fcrucopf_cep", static_root=static,
            output_root=static.parent / "output/fcrucopf_cep", run_dir=self.root / "runs/cep_fixture",
            run_tag="cep_fixture", python=python, maintenance_python=python, maintenance_repo=maint_repo, repo=repo)
        self.adapter = Adapter()
        self.commands = Commands(self.plan)
        self.run = runner.Runner(self.plan, self.adapter, self.commands, runtime_probe=lambda python, modules: {"python": str(python), "missing": []})

    def tearDown(self):
        self.directory.cleanup()

    def test_default_plan_and_check_do_not_create_outputs_or_start_commands(self):
        before = set(self.root.rglob("*"))
        description = self.plan.description()
        report = self.run.check()
        self.assertFalse(description["writes_files"])
        self.assertFalse(report["starts_jobs"])
        self.assertEqual([], self.commands.calls)
        self.assertEqual(before, set(self.root.rglob("*")))
        self.assertEqual(["inspect"], [call[0] for call in self.adapter.calls])

    def test_paper_cases_select_native_size_and_preserve_exact_grid_identity(self):
        for budget in (128, 256):
            case = f"res_ward_without_A3_{budget}k"
            plan = replace(self.plan, case=case)
            plan.validate_isolation()
            command = plan.maintenance_command()
            alias = f"k{budget}"
            self.assertEqual(alias, command[command.index("--models") + 1])
            self.assertEqual(case, command[command.index(f"--model-name-{alias}") + 1])
            self.assertEqual(alias, command[command.index("--national-resource-model") + 1])
            self.assertEqual(case, plan.audit_command()[plan.audit_command().index("--case-name") + 1])
            for _, weather in plan.weather_commands():
                self.assertEqual(case, weather[weather.index("--grid-token") + 1])
        with self.assertRaisesRegex(ValueError, "Unsupported CEP maintenance network"):
            replace(self.plan, case="res_ward_without_A3_512k").validate_isolation()

    def test_prepare_is_explicit_and_only_runs_weather_and_native_dry_run(self):
        state = self.run.prepare()
        scripts = [Path(command[2]).name for command, _ in self.commands.calls]
        self.assertEqual(9, len(scripts))
        self.assertEqual(4, scripts.count("weather_year_probabilities_generation.py"))
        self.assertEqual(4, scripts.count("weather_year_reduction.py"))
        self.assertEqual("maintenance_native.py", scripts[-1])
        dry = self.commands.calls[-1][0]
        self.assertIn("--dry-run", dry)
        self.assertEqual("0.7", dry[dry.index("--line-max-loading-factor") + 1])
        self.assertEqual("prepared", state["status"])
        self.assertEqual("not_run", state["scientific_audit"])
        self.assertFalse((self.plan.run_dir / "native/status.json").exists())
        self.assertFalse((self.plan.run_dir / "audit").exists())
        for command, _ in self.commands.calls[:8:2]:
            self.assertEqual(str(self.plan.input_root / "weather_source"), command[command.index("--data-root") + 1])
            self.assertIn("--system-inputs", command)

    def test_execute_requires_preparation_and_passed_source_audit(self):
        with self.assertRaisesRegex(RuntimeError, "No prepared run state"):
            self.run.execute()
        self.adapter.ready = False
        with self.assertRaisesRegex(RuntimeError, "audit has not passed"):
            self.run.prepare()
        self.assertEqual([], self.commands.calls)
        self.assertFalse(self.plan.run_dir.exists())

    def test_single_year_selection_survives_prepare_and_execute(self):
        plan = replace(self.plan, years=(2030,), profiles=("w17_w16",),
                       guards=("export_guard",), phases=("tyndp_opf",))
        commands = Commands(plan)
        operation = runner.Runner(plan, self.adapter, commands,
                                 runtime_probe=lambda python, modules: {"missing": []})
        state = operation.prepare()
        self.assertEqual([2030], state["identity"]["years"])
        self.assertEqual(["tyndp_opf"], state["identity"]["phases"])
        self.assertEqual(3, len(commands.calls))
        self.assertFalse((plan.input_root / "weather_year_reduction/target_year_2040").exists())
        self.assertEqual((2030,), self.adapter.calls[0][3]["years"])
        self.assertEqual("completed", operation.execute()["status"])
        for command, _ in commands.calls[-2:]:
            self.assertEqual(["2030"], command[command.index("--years") + 1:command.index("--profiles")])
            self.assertEqual(["w17_w16"], command[command.index("--profiles") + 1:command.index("--guards")])
            self.assertEqual(["export_guard"], command[command.index("--guards") + 1:command.index("--phases")])

    def test_cli_subset_is_validated_against_configured_horizons(self):
        args = runner.parse_args(["--config", str(self.plan.config), "--years", "2030",
                                  "--profiles", "w17_w16", "--guards", "export_guard", "--phases", "tyndp_opf"])
        settings = {"variant_suffix": "_cep", "horizons": [2030],
                    "project_root": str(self.plan.project), "network_case": runner.CASE}
        plan = runner.make_plan(args, settings)
        self.assertEqual((2030,), plan.years)
        self.assertEqual(("tyndp_opf",), plan.phases)
        with self.assertRaisesRegex(ValueError, "selected horizons"):
            runner.make_plan(args, {**settings, "horizons": [2040]})

    def test_selection_change_and_export_root_overlap_are_rejected(self):
        self.run.prepare()
        changed = runner.Runner(replace(self.plan, years=(2030,)), self.adapter, self.commands,
                                runtime_probe=lambda python, modules: {"missing": []})
        with self.assertRaisesRegex(RuntimeError, "Preparation identity changed"):
            changed.execute()
        with self.assertRaisesRegex(ValueError, "overlaps source"):
            replace(self.plan, export_root=self.plan.input_root.parent).validate_isolation()

    def test_shared_results_allow_separate_maintenance_but_protect_sources(self):
        project = self.plan.project
        shared = project / "planning_cep"
        plan = replace(self.plan, export_root=shared / "source2030", source_input_root=shared / "inputs",
                       output_root=shared / "maintenance/output/fcrucopf_cep", run_dir=shared / "maintenance/run")
        plan.validate_isolation()
        for forbidden in (project, project.parent, project / "grid", shared, shared / "inputs/new",
                          shared / "source2030", shared / "source2030/nested"):
            with self.subTest(forbidden=forbidden), self.assertRaisesRegex(ValueError, "overlaps source"):
                replace(plan, run_dir=forbidden).validate_isolation()

    def test_standalone_defaults_follow_study_share_and_never_repo_pipeline_runs(self):
        from planning.common import load_settings, output_dir
        for name in ("cep_maintenance_paper_k128", "cep_maintenance_paper_k256"):
            config = runner.REPO / "planning/configs" / f"{name}.yaml"
            args = runner.parse_args(["--config", str(config), "--years", "2030"])
            settings = load_settings(config)
            plan = runner.make_plan(args, settings)
            from tyndp_common.settings import DATA_ROOT, RESULTS_ROOT
            self.assertEqual(RESULTS_ROOT / "reports/runs" / args.run_tag, plan.run_dir)
            self.assertEqual(RESULTS_ROOT / "coupling", plan.output_root)
            self.assertTrue(plan.input_root.is_relative_to(DATA_ROOT / "inputs/cep"))
            plan.validate_isolation()

    def test_execute_preserves_science_isolation_and_calls_audit_handoff(self):
        self.run.prepare()
        self.commands.calls.clear()
        result = self.run.execute()
        self.assertEqual("completed", result["status"])
        self.assertEqual("passed", result["scientific_audit"])
        maintenance, audit = [call[0] for call in self.commands.calls]
        self.assertNotIn("--dry-run", maintenance)
        self.assertEqual("24", maintenance[maintenance.index("--evaluation-workers") + 1])
        self.assertEqual("0.7", maintenance[maintenance.index("--line-max-loading-factor") + 1])
        self.assertEqual(["tyndp_opf", "tyndp_ed_national"], maintenance[maintenance.index("--phases") + 1:maintenance.index("--run-tag")])
        self.assertEqual(str(self.plan.output_root), maintenance[maintenance.index("--output-root") + 1])
        self.assertIn("--case-name", audit)
        self.assertEqual("maintenance_audit.py", Path(audit[2]).name)
        self.assertEqual("gms_tms", audit[audit.index("--sequential-order") + 1])
        self.assertEqual("gms_tms", self.plan.identity()["sequential_order"])
        self.assertEqual(str(self.plan.run_dir / "audit"), audit[audit.index("--report-dir") + 1])
        self.assertTrue(Path(result["frs_handoff"]).is_file())

    def test_shared_normal_roots_and_controller_directory_are_rejected(self):
        for plan in (replace(self.plan, input_root=self.plan.static_root),
                     replace(self.plan, output_root=self.plan.input_root / "results"),
                     replace(self.plan, run_tag="normal_fixture")):
            with self.assertRaises(ValueError):
                plan.validate_isolation()
        write(self.plan.run_dir / "chain_state.json", "{}")
        with self.assertRaisesRegex(ValueError, "existing controllers"):
            self.plan.validate_isolation()
        self.assertEqual([], self.commands.calls)

    def test_changed_config_or_weather_blocks_execute_before_optimization(self):
        self.run.prepare()
        self.commands.calls.clear()
        write(self.plan.config, "changed: true\n")
        with self.assertRaisesRegex(RuntimeError, "Preparation identity changed"):
            self.run.execute()
        self.assertEqual([], self.commands.calls)
        write(self.plan.config, "fixture: true\n")
        path = next((self.plan.input_root / "weather_year_reduction").rglob("weather_year_weights.csv"))
        write(path, "tampered\n")
        with self.assertRaisesRegex(RuntimeError, "weather artifacts changed"):
            self.run.execute()
        self.assertEqual([], self.commands.calls)

    def test_foreign_normal_weather_source_blocks_prepared_state(self):
        self.commands.foreign_weather = True
        with self.assertRaisesRegex(RuntimeError, "escaped the isolated CEP family"):
            self.run.prepare()
        self.assertEqual("preparation_failed", runner.read_json(self.run.state_path)["status"])
        self.assertFalse(any(Path(command[2]).name == "maintenance_native.py" for command, _ in self.commands.calls))

    def test_week_schedule_reduction_accepts_null_direct_load_and_res(self):
        state = self.run.prepare()
        self.assertEqual("prepared", state["status"])
        self.assertTrue(state["weather_sha256"])
        for path in (self.plan.input_root / "weather_year_reduction").rglob("weather_year_reduction_manifest*.json"):
            inputs = runner.read_json(path)["input_files"]
            self.assertIsNone(inputs["load"])
            self.assertIsNone(inputs["res"])
            self.assertEqual("maintenance_year_week_schedule.csv", Path(inputs["week_schedule"]).name)

    def test_week_schedule_reduction_requires_its_own_weights_and_schedule(self):
        self.run.prepare()
        path = next((self.plan.input_root / "weather_year_reduction").rglob("weather_year_reduction_manifest*.json"))
        original = runner.read_json(path)
        for role in ("weather_weights", "week_schedule"):
            with self.subTest(role=role, case="missing"):
                manifest = json.loads(json.dumps(original))
                manifest["input_files"][role] = None
                runner.write_json(path, manifest)
                with self.assertRaisesRegex(RuntimeError, f"Missing CEP reduction source {role}"):
                    self.run._weather_evidence()
            with self.subTest(role=role, case="other profile"):
                manifest = json.loads(json.dumps(original))
                foreign = self.plan.input_root / "weather_year_reduction" / "other_profile" / f"{role}.csv"
                write(foreign)
                manifest["input_files"][role] = str(foreign)
                runner.write_json(path, manifest)
                with self.assertRaisesRegex(RuntimeError, f"CEP reduction source {role} belongs to another year/profile"):
                    self.run._weather_evidence()
            runner.write_json(path, original)

    def test_failed_weather_command_stops_before_any_maintenance(self):
        self.commands.fail = "weather_year_probabilities_generation"
        with self.assertRaisesRegex(RuntimeError, "exit code 7"):
            self.run.prepare()
        self.assertEqual(1, len(self.commands.calls))
        self.assertEqual("preparation_failed", runner.read_json(self.run.state_path)["status"])

    def test_failed_audit_never_marks_result_complete_or_allows_duplicate_run(self):
        self.run.prepare()
        self.commands.audit_passes = False
        with self.assertRaisesRegex(RuntimeError, "audit did not pass"):
            self.run.execute()
        self.assertEqual("execution_failed", runner.read_json(self.run.state_path)["status"])
        count = len(self.commands.calls)
        with self.assertRaisesRegex(RuntimeError, "Refusing to repeat"):
            self.run.execute()
        self.assertEqual(count, len(self.commands.calls))

    def test_busy_run_lock_refuses_duplicate_launch(self):
        write(self.plan.run_dir / "cep_maintenance_runner.lock", "existing operation")
        with self.assertRaises(FileExistsError):
            self.run.prepare()
        self.assertEqual([], self.commands.calls)
        self.assertFalse(self.plan.input_root.exists())

    def test_family_lock_blocks_different_run_tags_sharing_warm_start(self):
        second_plan = replace(self.plan, run_tag="cep_second", run_dir=self.root / "runs/cep_second")
        second_commands = Commands(second_plan)
        second = runner.Runner(second_plan, Adapter(), second_commands, runtime_probe=lambda python, modules: {"missing": []})
        with self.run._exclusive():
            with self.assertRaises(FileExistsError):
                second.prepare()
            self.assertFalse(second_plan.run_dir.exists())
            # Read-only inspection remains available while the family is locked.
            self.assertEqual("ready", second.check()["status"])
        self.assertEqual([], second_commands.calls)
        self.assertFalse(self.plan.input_root.exists())

    def test_unowned_stale_family_lock_is_preserved(self):
        lock = self.plan.input_root.parent / ".input_fcrucopf_cep.lock"
        write(lock, "stale operation needs review")
        with self.assertRaises(FileExistsError):
            self.run.prepare()
        self.assertEqual("stale operation needs review", lock.read_text())
        self.assertEqual([], self.commands.calls)

    def test_preexisting_native_output_tag_blocks_execution(self):
        self.run.prepare()
        self.commands.calls.clear()
        directory = self.plan.output_root / "jan_dec/2030"
        directory = directory / "k128_k07_mip_ens_cep_fixture_tyndp_opf_jd_eg_acv1"
        directory.mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError, "already use this run tag"):
            self.run.execute()
        self.assertEqual([], self.commands.calls)
        self.assertEqual("prepared", runner.read_json(self.run.state_path)["status"])

    def test_missing_weather_runtime_fails_before_staging_and_no_plot_dependency(self):
        calls = []
        def probe(python, modules):
            calls.append(modules)
            return {"missing": ["pandas"]}
        self.run.runtime_probe = probe
        with self.assertRaisesRegex(RuntimeError, "missing pandas"):
            self.run.prepare()
        self.assertEqual([("numpy", "pandas")], calls)
        self.assertNotIn("matplotlib", calls[0])
        self.assertNotIn("seaborn", calls[0])
        self.assertEqual([], self.commands.calls)
        self.assertFalse(self.plan.run_dir.exists())
        self.assertFalse(self.plan.input_root.exists())

    def test_check_existing_prepared_family_validates_inputs_without_mutation(self):
        self.run.prepare()
        self.commands.calls.clear()
        self.adapter.calls.clear()
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        result = self.run.check()
        self.assertEqual("ready", result["status"])
        self.assertTrue(result["ready_to_execute"])
        self.assertTrue(result["prepared_inputs_checked"])
        self.assertEqual(["validate"], [call[0] for call in self.adapter.calls])
        self.assertEqual([], self.commands.calls)
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})
        weather = next((self.plan.input_root / "weather_year_reduction").rglob("weather_year_weights.csv"))
        write(weather, "changed")
        with self.assertRaisesRegex(RuntimeError, "weather artifacts changed"):
            self.run.check()

    def test_mode_arguments_require_explicit_authorization(self):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                runner.parse_args(["--config", str(self.plan.config), "--prepare", "--cep-audit", str(self.plan.cep_audit)])
            with self.assertRaises(SystemExit):
                runner.parse_args(["--config", str(self.plan.config), "--execute", "--run-tag", "cep_new"])
            with self.assertRaises(SystemExit):
                runner.parse_args(["--config", str(self.plan.config), "--check", "--prepare",
                                   "--cep-audit", str(self.plan.cep_audit), "--run-tag", "cep_new"])


class NativeResourceTests(unittest.TestCase):
    def fake_native(self, original="48"):
        def command(**kwargs):
            return ["native", "--gurobi-threads", "12", "--gurobi-time-limit-s", "14400",
                    "--gurobi-param", "MIP_GAP=0.005", "--exact-evaluation-workers", original]
        def status(args, steps):
            return {"configuration": {"threads_per_solve": 12, "time_limit_s_per_solve": 14400}}
        return SimpleNamespace(_common_command=command, _initial_status=status)

    def test_only_exact_evaluation_worker_token_changes_and_functions_restore(self):
        module = self.fake_native()
        original_command, original_status = module._common_command, module._initial_status
        before = module._common_command()
        with native.evaluation_workers(module, 24):
            after = module._common_command()
            self.assertEqual(before[:-1] + ["24"], after)
            value = module._initial_status(None, None)
            self.assertEqual(24, value["configuration"]["exact_evaluation_workers_per_profile"])
            self.assertEqual(12, value["configuration"]["threads_per_solve"])
            self.assertTrue(value["resource_wrapper"]["scientific_options_unchanged"])
        self.assertIs(original_command, module._common_command)
        self.assertIs(original_status, module._initial_status)

    def test_changed_native_worker_contract_and_invalid_pool_fail_closed(self):
        for count in (0, 49, True):
            with self.assertRaises(ValueError):
                with native.evaluation_workers(self.fake_native(), count):
                    pass
        module = self.fake_native("32")
        with native.evaluation_workers(module, 24):
            with self.assertRaisesRegex(RuntimeError, "default changed"):
                module._common_command()


if __name__ == "__main__":
    unittest.main()
