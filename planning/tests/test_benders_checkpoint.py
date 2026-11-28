"""Restart integrity and compatibility, without a production CEP solve."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from planning.benders import Cut
from planning.benders_checkpoint import CheckpointStore, CheckpointError, fingerprint_templates, peek_checkpoint
from planning.scaling import SolverScaling
from planning.tests.test_benders_result_cache import result as annual_result
from planning.tests.test_planning_model import toy_inputs


def template():
    return SimpleNamespace(
        x=toy_inputs(), matrix=sparse.csr_matrix([[1., 2., 0.], [0., -1., 3.]]),
        rhs=np.array([1., 2.]), senses=np.array(["<", "="]),
        lower=np.zeros(3), upper=np.ones(3) * 10, costs=np.array([0., 1., 2.]),
        capacities=np.array([0]), box_lower=np.zeros(3), box_upper=np.ones(3) * 10,
        slices={"P_res": slice(0, 1), "operating": slice(1, 3)},
        row_slices={"balance": slice(0, 2)}, column_scales={"P_res": 1000.},
        row_scales={"balance": .001}, scaling=SolverScaling("gw_gwh"),
        res_dispatch_mode="classes", res_dispatch_groups=None,
    )


def settings():
    return {"benders": {"relative_gap": 1e-3, "primal_tolerance": 1e-6,
                        "time_limit_s": 604800, "log_dir": "first/logs", "resume": False,
                        "checkpoint_dir": "first/checkpoint"},
            "solver": {"Method": 2, "Crossover": 0}, "output_root": "first/output"}


def sample_state():
    annual = annual_result(1989)
    annual.res["nullable"] = pd.Series([None], dtype="Float64")
    annual.objective["status"] = 9  # A checked primal point is not a native OPTIMAL status.
    cut = Cut(3., np.array([-.25, .5]), 1e-12)
    outcome = {"feasible": True, "status": 9, "value": 10.,
               "quality": {"BoundVio": 0., "ConstrVio": 1e-8}, "cut": cut, "result": annual}
    return {"iteration": 3, "lower_bound": -np.inf, "upper_bound": np.inf,
            "best_point": np.array([1.2345678901234567, 2.]),
            "current_point": np.array([2., 3.]),
            "cuts": [{"year_index": 0, "cut": cut, "kind": "optimality"}],
            "pending_outcomes": [outcome, None], "best_outcomes": [outcome],
            "trace": [{"relative_gap": None}], "annual_diagnostics": [{"certificate_gap_eur": .2}],
            "elapsed_s": 12345.6789, "original_deadline_epoch": 2000000000.,
            "stabilization": {"fraction": .5, "center": (1., 2.)}, "year_mapping": {1989: 0}}


def test_partial_round_restart_preserves_costs_cuts_tables_and_consumed_time(tmp_path):
    original = sample_state()
    store = CheckpointStore(tmp_path / "restart", "a" * 64)
    generation = store.save(original)
    restored = store.load()
    assert restored["elapsed_s"] == original["elapsed_s"]
    assert restored["original_deadline_epoch"] == original["original_deadline_epoch"]
    assert restored["lower_bound"] == -np.inf and restored["upper_bound"] == np.inf
    np.testing.assert_array_equal(restored["best_point"], original["best_point"])
    assert restored["pending_outcomes"][1] is None
    assert restored["pending_outcomes"][0]["status"] == 9
    assert restored["stabilization"]["center"] == (1., 2.)
    assert restored["year_mapping"] == {1989: 0}
    restored_cut = restored["cuts"][0]["cut"]
    assert restored_cut.at(np.array([2., 3.])) == original["cuts"][0]["cut"].at(np.array([2., 3.]))
    assert restored_cut.roundoff_allowance == 1e-12
    before = original["pending_outcomes"][0]["result"]
    after = restored["pending_outcomes"][0]["result"]
    for name in ("res", "summary", "h2_weeks", "gas", "bess", "lines", "bus_prices"):
        pd.testing.assert_frame_equal(getattr(before, name), getattr(after, name), check_exact=True)
    assert after.objective == before.objective
    assert (tmp_path / "restart/generations" / generation / "manifest.json").is_file()


def test_initial_state_nonfinite_bounds_have_strict_json_encoding(tmp_path):
    store = CheckpointStore(tmp_path, "a" * 64)
    generation = store.save({"LB": -np.inf, "UB": np.inf, "gap": np.nan, "outcomes": []})
    raw = (tmp_path / "generations" / generation / "state.json").read_text()
    assert "Infinity" not in raw and "NaN" not in raw
    restored = store.load()
    assert restored["LB"] == -np.inf and restored["UB"] == np.inf and np.isnan(restored["gap"])


def test_checkpoint_preserves_descriptive_tms_model_label(tmp_path):
    original = sample_state()
    result = original["best_outcomes"][0]["result"]
    result.objective["network_maintenance"] = {
        "enabled": True, "model": "fixed_native_tms", "calendar": "w17_w16"}
    store = CheckpointStore(tmp_path, "a" * 64)
    store.save(original)
    assert store.load()["best_outcomes"][0]["result"].objective == result.objective


@pytest.mark.parametrize("state", [
    {"model": object()}, {"model": {"rows": 3}}, {"model": np.ones(2)},
    {"model": "fixed_native_tms", "warm_start": np.ones(2)},
    {"model": "fixed_native_tms", "primal": np.ones(2)},
])
def test_model_label_exception_does_not_allow_solver_state(tmp_path, state):
    with pytest.raises(CheckpointError, match="forbidden"):
        CheckpointStore(tmp_path, "a" * 64).save(state)


def test_checkpoint_roundtrip_supports_long_output_paths(tmp_path):
    path = tmp_path / ("nested_output_" * 8) / ("network_run_" * 8)
    store = CheckpointStore(path, "a" * 64)
    state = {"elapsed_s": 5., "next_iteration": 2, "cuts": []}
    store.save(state)
    assert store.load() == state
    assert peek_checkpoint(path) == state


def test_legacy_result_without_spatial_field_keeps_certificates_and_dispatch(tmp_path, monkeypatch):
    import planning.benders_checkpoint as module
    original = sample_state()
    store = CheckpointStore(tmp_path, "a" * 64)
    current_fields = module.fields
    with monkeypatch.context() as legacy:
        legacy.setattr(module, "fields", lambda cls: [
            field for field in current_fields(cls) if field.name != "spatial_stability"])
        store.save(original)
    restored = store.load()
    before, after = original["best_outcomes"][0], restored["best_outcomes"][0]
    assert after["result"].spatial_stability == []
    assert after["result"].objective == before["result"].objective
    pd.testing.assert_frame_equal(after["result"].res, before["result"].res, check_exact=True)
    np.testing.assert_array_equal(after["cut"].gradient, before["cut"].gradient)
    assert restored["elapsed_s"] == original["elapsed_s"]


@pytest.mark.parametrize("change", ["missing_objective", "unknown_field"])
def test_result_schema_compatibility_rejects_other_changes(tmp_path, change):
    import planning.benders_checkpoint as module
    from planning.solve import HorizonResult
    stored = {field.name: None for field in module.fields(HorizonResult)}
    if change == "missing_objective":
        stored.pop("objective")
    else:
        stored["unreviewed_field"] = None
    payload = module._Payload(tmp_path)
    with pytest.raises(CheckpointError, match="schema"):
        payload.decode({"type": "HorizonResult", "fields": stored})


def test_many_cut_gradients_share_one_non_pickled_numpy_archive(tmp_path):
    cuts = [Cut(float(index), np.arange(20, dtype=float) + index) for index in range(100)]
    store = CheckpointStore(tmp_path, "a" * 64)
    generation = store.save({"cuts": cuts, "point": np.arange(20, dtype=float)})
    directory = tmp_path / "generations" / generation
    assert [path.name for path in directory.glob("*.npz")] == ["arrays.npz"]
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        assert len(archive.files) == 101
    restored = store.load()
    for before, after in zip(cuts, restored["cuts"]):
        np.testing.assert_array_equal(before.gradient, after.gradient)
        assert before.intercept == after.intercept


def test_interrupted_atomic_commit_leaves_previous_generation_usable(tmp_path, monkeypatch):
    import planning.benders_checkpoint as module
    store = CheckpointStore(tmp_path, "a" * 64)
    store.save({"iteration": 1, "elapsed_s": 100.})
    replace = module.os.replace

    def interrupted(source, destination):
        if Path(destination).name == "CURRENT.json":
            raise OSError("simulated interruption before pointer commit")
        return replace(source, destination)

    monkeypatch.setattr(module.os, "replace", interrupted)
    with pytest.raises(CheckpointError, match="atomic commit"):
        store.save({"iteration": 2, "elapsed_s": 200.})
    assert store.load() == {"iteration": 1, "elapsed_s": 100.}


@pytest.mark.parametrize("asset", ["state.json", "manifest.json", "array"])
def test_corrupt_payload_or_manifest_is_rejected(tmp_path, asset):
    store = CheckpointStore(tmp_path, "a" * 64)
    generation = store.save({"point": np.array([1., 2.])})
    directory = tmp_path / "generations" / generation
    target = next(directory.glob("*.npz")) if asset == "array" else directory / asset
    with target.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(CheckpointError, match="checksum"):
        store.load()


def test_missing_payload_and_incompatible_fingerprint_fail_closed(tmp_path):
    store = CheckpointStore(tmp_path, "a" * 64)
    generation = store.save({"point": np.array([1., 2.])})
    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointStore(tmp_path, "b" * 64).load()
    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointStore(tmp_path, "b" * 64).save({"iteration": 9})
    next((tmp_path / "generations" / generation).glob("*.npz")).unlink()
    with pytest.raises(CheckpointError, match="missing"):
        store.load()


def test_retention_keeps_previous_complete_generation(tmp_path):
    store = CheckpointStore(tmp_path, "a" * 64, keep_generations=2)
    generations = [store.save({"iteration": iteration}) for iteration in range(4)]
    assert store.load() == {"iteration": 3}
    assert sorted(path.name for path in (tmp_path / "generations").iterdir()) == generations[-2:]


@pytest.mark.parametrize("phase", ["complete", "final_pending"])
def test_finalized_network_prunes_only_superseded_final_pending_and_preserves_current(tmp_path, phase):
    from planning.benders_checkpoint import prune_finalized_network
    store = CheckpointStore(tmp_path, "a" * 64, keep_generations=3)
    other = store.save({"kind": "network_iterations", "phase": "iterating", "iteration": 1})
    backup = store.save({"kind": "network_iterations", "phase": "final_pending", "point": np.array([1., 2.])})
    current = store.save({"kind": "network_iterations", "phase": phase, "point": np.array([3., 4.])})
    retained = [tmp_path / "CURRENT.json", *(tmp_path / "generations" / current).iterdir()]
    before = {path: path.read_bytes() for path in retained}
    assert prune_finalized_network(tmp_path) == ([backup] if phase == "complete" else [])
    assert before == {path: path.read_bytes() for path in retained}
    assert (tmp_path / "generations" / other).is_dir()
    assert (tmp_path / "generations" / backup).exists() == (phase != "complete")
    np.testing.assert_array_equal(store.load()["point"], [3., 4.])


def test_final_network_archive_preserves_payload_and_rejects_changed_model(tmp_path):
    import zipfile
    from planning.benders_checkpoint import archive_finalized_network
    from planning.common import network_checkpoint_dir
    root = network_checkpoint_dir({"storage_layout": "compact"}, tmp_path / "2040/run", 2040)
    assert root == tmp_path / "2040/run/checkpoint"
    store = CheckpointStore(root, "a" * 64)
    store.save({"kind": "network_iterations", "phase": "final_pending", "point": np.array([1., 2.])})
    generation = store.save({"kind": "network_iterations", "phase": "complete", "point": np.array([3., 4.])})
    originals = {p.name: p.read_bytes() for p in (root / "generations" / generation).iterdir()}
    originals["CURRENT.json"] = (root / "CURRENT.json").read_bytes()
    archive = archive_finalized_network(root)
    assert archive.samefile(root.with_suffix(".zip")) and not root.exists()
    with zipfile.ZipFile(archive) as saved:
        assert {name: saved.read(name) for name in saved.namelist()} == originals
    np.testing.assert_array_equal(store.load()["point"], [3., 4.])
    assert peek_checkpoint(root)["phase"] == "complete"
    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointStore(root, "b" * 64).load()
    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointStore(root, "b" * 64).save({"iteration": 1})


def test_final_archive_commit_failure_keeps_current_generation(tmp_path, monkeypatch):
    import planning.benders_checkpoint as module
    root = tmp_path / "checkpoint"
    store = CheckpointStore(root, "a" * 64)
    store.save({"kind": "network_iterations", "phase": "complete", "value": 7})
    replace = module.os.replace
    def fail_archive(source, destination):
        if Path(destination).suffix == ".zip":
            raise OSError("archive commit interrupted")
        return replace(source, destination)
    monkeypatch.setattr(module.os, "replace", fail_archive)
    with pytest.raises(OSError, match="interrupted"):
        module.archive_finalized_network(root)
    assert store.load()["value"] == 7
    assert (root / "CURRENT.json").is_file()


@pytest.mark.parametrize("damage", ["state.json", "../escape", "duplicate"])
def test_final_archive_rejects_corruption_and_invalid_members(tmp_path, damage):
    import zipfile
    from planning.benders_checkpoint import archive_finalized_network
    root = tmp_path / "checkpoint"
    store = CheckpointStore(root, "a" * 64)
    store.save({"kind": "network_iterations", "phase": "complete", "value": 7})
    path = archive_finalized_network(root)
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    if damage == "state.json":
        entries[damage] += b"corrupt"
    elif damage != "duplicate":
        entries[damage] = b"invalid"
    with zipfile.ZipFile(path, "w") as archive:
        for name, raw in entries.items():
            archive.writestr(name, raw)
        if damage == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr("state.json", entries["state.json"])
    with pytest.raises(CheckpointError):
        store.load()


def test_unfinished_checkpoint_is_not_archived(tmp_path):
    from planning.benders_checkpoint import archive_finalized_network
    store = CheckpointStore(tmp_path / "checkpoint", "a" * 64)
    store.save({"kind": "network_iterations", "phase": "final_pending"})
    assert archive_finalized_network(store.path) is None
    assert store.load()["phase"] == "final_pending"


def test_no_complete_pointer_means_no_checkpoint_and_unknown_types_are_forbidden(tmp_path):
    store = CheckpointStore(tmp_path, "a" * 64)
    assert store.load() is None
    with pytest.raises(CheckpointError, match="Unsupported"):
        store.save({"unexpected": object()})
    assert store.load() is None
    with pytest.raises(CheckpointError, match="forbidden"):
        store.save({"warm_start": np.ones(2)})
    with pytest.raises(CheckpointError, match="Object arrays"):
        store.save({"point": np.array([object()], dtype=object)})


def test_pointer_cannot_escape_checkpoint_directory(tmp_path):
    (tmp_path / "CURRENT.json").write_text(json.dumps({"format_version": 1, "generation": "../outside"}))
    with pytest.raises(CheckpointError, match="malformed"):
        CheckpointStore(tmp_path, "a" * 64).load()


def test_peek_checks_integrity_but_does_not_claim_current_model_compatibility(tmp_path):
    assert peek_checkpoint(tmp_path) is None
    store = CheckpointStore(tmp_path, "a" * 64)
    generation = store.save({"complete": True, "deadline_epoch": 1., "elapsed_s": 1234.})
    assert peek_checkpoint(tmp_path) == {"complete": True, "deadline_epoch": 1., "elapsed_s": 1234.}
    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointStore(tmp_path, "b" * 64).load()
    with (tmp_path / "generations" / generation / "state.json").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(CheckpointError, match="checksum"):
        peek_checkpoint(tmp_path)


def test_fingerprint_is_content_based_and_ignores_only_runtime_settings():
    initial = template()
    config = settings()
    fingerprint = fingerprint_templates([initial], config)
    assert fingerprint == fingerprint_templates([deepcopy(initial)], deepcopy(config))
    moved = deepcopy(config)
    moved["benders"].update(log_dir="other/logs", resume=True, checkpoint_dir="other/checkpoint", deadline_epoch=999.)
    moved["output_root"] = "other/output"
    assert fingerprint == fingerprint_templates([initial], moved)

    def change_susceptance(template):
        template.x.lines.loc[:, "b_mw_per_rad"] = 1200.

    def change_target(template):
        template.x.targets.loc[:, "upper_mw"] += 1.

    for mutate in (
        lambda t: t.matrix.data.__setitem__(0, 1.1),
        lambda t: t.x.load.__setitem__((0, 0), 101.),
        lambda t: t.x.res_cf.__setitem__((0, 0), .02),
        change_susceptance,
        change_target,
        lambda t: t.box_upper.__setitem__(0, 11.),
    ):
        changed = deepcopy(initial)
        mutate(changed)
        assert fingerprint != fingerprint_templates([changed], config)
    changed_config = deepcopy(config)
    changed_config["benders"]["relative_gap"] = 1e-4
    assert fingerprint != fingerprint_templates([initial], changed_config)


def test_fingerprint_streams_strided_arrays_without_changing_content_hash():
    first = template()
    second = deepcopy(first)
    first.x.load = np.repeat(first.x.load, 2, axis=1)[:, ::2]
    assert not first.x.load.flags.c_contiguous
    assert fingerprint_templates([first], settings()) == fingerprint_templates([second], settings())
