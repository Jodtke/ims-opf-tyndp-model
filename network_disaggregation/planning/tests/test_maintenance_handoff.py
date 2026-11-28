import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planning.maintenance_handoff import validate_cep_handoff


def test_relocation_preserves_prepared_manifest_and_checks_new_source_bytes(family):
    from planning.artifacts import relocated_cep_metadata
    root, report, manifest_path, _, _ = family
    base = root.parent / "planning_cep"
    old, new = base / "old", base / "fcuc/2030"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    config = old / "config.yaml"
    config.write_text("output_root: old\n", encoding="utf-8")
    source = old / "grid.csv"
    source.write_text("identical scientific data\n", encoding="utf-8")
    audit = old / "audit.json"
    audit.write_text(json.dumps({"status": "passed", "config": str(config),
                                "config_sha256": digest(config),
                                "checked_files": [{"path": str(source), "sha256": digest(source)}]}), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text())
    manifest.update(config_path=str(config), config_sha256=digest(config),
                    cep_audit_path=str(audit), cep_audit_sha256=digest(audit),
                    source_export_root=str(old),
                    source_files=[{"path": str(source), "sha256": digest(source)}])
    # A staged copy shares the source's old hash but must keep its original
    # bytes/hash when the source configuration is rebased to the new directory.
    snapshot = root / "snapshot.yaml"
    snapshot.write_bytes(config.read_bytes())
    manifest["files"].append({"relative_path": "snapshot.yaml", "sha256": digest(snapshot)})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    prepared_bytes = manifest_path.read_bytes()
    old_config_hash, old_audit_hash = digest(config), digest(audit)
    config.rename(new / config.name)
    source.rename(new / source.name)
    audit.rename(new / audit.name)
    config, audit = new / "config.yaml", new / "audit.json"
    config.write_text("output_root: fcuc/2030\n", encoding="utf-8")
    current_audit = json.loads(audit.read_text())
    current_audit.update(config=str(config), config_sha256=digest(config))
    current_audit["checked_files"][0]["path"] = str(new / "grid.csv")
    audit.write_text(json.dumps(current_audit), encoding="utf-8")
    ledger = {"version": 1, "status": "ready", "data_bytes_unchanged": True,
              "mappings": [{"from": str(old), "to": str(new)}],
              "metadata_changes": [{"old_sha256": old_config_hash, "new_sha256": digest(config)},
                                   {"old_sha256": old_audit_hash, "new_sha256": digest(audit)}]}
    (base / "layout.json").write_text(json.dumps(ledger), encoding="utf-8")
    view = relocated_cep_metadata(manifest)
    assert view["config_path"] == str(config)
    assert view["files"][-1]["sha256"] == digest(snapshot) == old_config_hash
    assert manifest["config_path"] == str(old / "config.yaml")
    assert validate_cep_handoff(report, root, "case")["errors"] == []
    assert manifest_path.read_bytes() == prepared_bytes
    config.write_text("unreviewed change", encoding="utf-8")
    assert any("provenance changed" in e for e in validate_cep_handoff(report, root, "case")["errors"])


def test_relocation_rejects_incomplete_or_escaping_mapping(tmp_path):
    from planning.artifacts import relocated_cep_metadata
    root = tmp_path / "planning_cep"
    root.mkdir()
    value = {"config_path": str(root / "old/config.yaml")}
    ledger = {"version": 1, "status": "moving"}
    (root / "layout.json").write_text(json.dumps(ledger))
    with pytest.raises(RuntimeError, match="not completed"):
        relocated_cep_metadata(value, wait_s=0)
    ledger.update(status="ready", data_bytes_unchanged=True,
                  mappings=[{"from": str(root / "old"), "to": str(tmp_path / "outside")}])
    (root / "layout.json").write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="escapes"):
        relocated_cep_metadata(value)


def test_compaction_rebases_only_matching_source_pin_and_preserves_staged_bytes(tmp_path):
    from planning.artifacts import relocated_cep_metadata
    root = tmp_path / "planning_cep"
    root.mkdir()
    old, middle, new = (root / name for name in ("old", "case/2030", "case/2030/zeitreihen"))
    partition = middle / "hourly/weather_year=1982/data.parquet"
    compact = new / "load.parquet"
    step1 = {"mappings": [{"from": str(old), "to": str(middle)}]}
    step2 = {"mappings": [{"from": str(middle / "config.yaml"), "to": str(middle / "lauf/config.yaml")}],
             "export_root_changes": [{"from": str(middle), "to": str(middle / "modell")}],
             "content_changes": [{"from": str(partition), "to": str(compact), "old_sha256": "original", "new_sha256": "compact"}]}
    (root / "layout.json").write_text(json.dumps({"version": 2, "status": "ready", "data_values_unchanged": True,
                                                   "steps": [step1, step2]}))
    value = {"config_path": str(old / "config.yaml"), "source_variant": "cep", "source_export_root": str(old),
             "files": [{"relative_path": "staged.csv", "sha256": "original"}],
             "source_files": [{"path": str(old / "hourly/weather_year=1982/data.parquet"), "sha256": "original"}]}
    view = relocated_cep_metadata(value)
    assert view["source_files"] == [{"path": str(compact), "sha256": "compact"}]
    assert view["source_export_root"] == str(middle / "modell")
    assert view["files"] == value["files"]
    value["source_files"][0]["sha256"] = "stale"
    assert relocated_cep_metadata(value)["source_files"][0]["sha256"] == "stale"
    # A stale pin can equal another copied manifest's hash. That does not
    # authorize changing the stale pin to that other manifest's new hash.
    step2["metadata_changes"] = [{"from": str(root / "other.json"), "to": str(root / "other_new.json"),
                                   "old_sha256": "stale", "new_sha256": "unrelated"}]
    (root / "layout.json").write_text(json.dumps({"version": 2, "status": "ready", "data_values_unchanged": True,
                                                   "steps": [step1, step2]}))
    assert relocated_cep_metadata(value)["source_files"][0]["sha256"] == "stale"
    assert relocated_cep_metadata({"config_path": view["config_path"]}, reverse=True)["config_path"] == str(old / "config.yaml")


def test_study_layout_moves_staged_metadata_without_blessing_stale_pins(tmp_path):
    from planning.artifacts import relocated_cep_metadata
    root = tmp_path / "opf/planning_cep"
    root.mkdir(parents=True)
    maintenance = tmp_path / "maintenance_optimisation"
    old, new = maintenance / "input_fcrucopf", maintenance / "inputs/fcuc"
    step = {"scope": "study_layout", "mappings": [{"from": str(old), "to": str(new)}],
            "metadata_changes": [{"from": str(old / "meta.json"), "to": str(new / "meta.json"),
                                  "old_sha256": "before", "new_sha256": "after"}]}
    ledger = {"version": 2, "status": "ready", "data_bytes_unchanged": True, "steps": [step]}
    (root / "layout.json").write_text(json.dumps(ledger))
    value = {"config_path": str(root / "fcuc/2030/run/config.yaml"), "source_variant": "cep",
             "destination_root": str(old), "files": [{"relative_path": "meta.json", "sha256": "before"},
             {"relative_path": "unchanged_copy.json", "sha256": "before"}],
             "source_files": [{"path": str(old / "meta.json"), "sha256": "stale"}]}
    view = relocated_cep_metadata(value)
    assert view["destination_root"] == str(new)
    assert [v["sha256"] for v in view["files"]] == ["after", "before"]
    assert view["source_files"][0]["sha256"] == "stale"
    assert relocated_cep_metadata(view, reverse=True) == value
    step["mappings"][0]["to"] = str(tmp_path / "unrelated")
    (root / "layout.json").write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="escapes"):
        relocated_cep_metadata(value)


def frame(path,rows,columns=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns or list(rows[0]),delimiter=';');w.writeheader();w.writerows(rows)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def family(tmp_path):
    root=tmp_path/'input_fcrucopf_cep';root.mkdir()
    cfg=tmp_path/'cep.yaml';cfg.write_text('synthetic fixture',encoding='utf-8')
    source=tmp_path/'native_cep_grid.csv';source.write_text('native CEP source',encoding='utf-8')
    source_audit=tmp_path/'cep_audit.json';source_audit.write_text(json.dumps({'status':'passed','config':str(cfg),'config_sha256':digest(cfg),'checked_files':[{'path':str(source),'sha256':digest(source)}]}),encoding='utf-8')
    files=[];maps={};results=[];candidates=[];unit_paths={};schedule_paths={}
    for year in (2030,2040):
        rows=[{'plant_id':f'cep|{year}|unit|{i:06d}','group_id':f'cep|{year}','source_group_id':f'cep|{year}',
               'source_group_n_units':2,'source_group_cap_total_mw':100,'installed_capacity_mw':50,'country':'DE','bus_id':'bus'} for i in (1,2)]
        unit=root/f'powerplants/target_year_{year}/case/thermal/thermal_units.csv';frame(unit,rows);unit_paths[year]=unit
        crosswalk=root/f'crosswalk/{year}.csv';frame(crosswalk,[{'plant_id':r['plant_id'],'source_group_id':r['source_group_id']} for r in rows]);maps[str(year)]=crosswalk.relative_to(root).as_posix()
        for path in (unit,crosswalk):files.append({'relative_path':path.relative_to(root).as_posix(),'sha256':digest(path)})
        run=tmp_path/f'output/{year}';schedule=run/'maint_units_linemaint.csv';schedule_paths[year]=schedule
        frame(schedule,[{'unit_id':r['plant_id'],'week_start':52,'revision_dur':3} for r in rows])
        frame(run/'opf_thermal_units.csv',[{'plant_id':r['plant_id']} for r in rows])
        frame(run/'opf_ac_maintenance_requirements.csv',[{'corridor_id':'ac1','parent_corridor_id':'parent','source_ac_id':'source'}])
        frame(run/'maint_ac_corridors_linemaint.csv',[{'corridor_id':'ac1','available_capacity_share':.5,'week_start':52}])
        frame(run/'maint_dc_links_linemaint.csv',[{'dc_id':'dc1','available_capacity_share':1,'week_start':52}])
        results.append({'category':'mip','year':year,'run_dir':str(run),'mode':'opf'})
        candidates.append({'year':year,'network_mode':'opf','guard':'export_guard','run_dir':str(run)})
    manifest={'schema_version':1,'source_variant':'cep','status':'prepared','ready':True,'case_name':'case','source_project_root':str(tmp_path/'opf'),
              'source_files':[{'path':str(source),'sha256':digest(source)}],'config_path':str(cfg),'config_sha256':digest(cfg),'cep_audit_path':str(source_audit),'cep_audit_sha256':digest(source_audit),'files':files,'thermal_unit_crosswalks':maps}
    manifest_path=root/'cep_maintenance_manifest.json';manifest_path.write_text(json.dumps(manifest),encoding='utf-8')
    return root,{'results':results,'frs_w17_w16_candidates':candidates},manifest_path,unit_paths,schedule_paths


def test_exact_cep_unit_ids_survive_into_manual_frs_overrides(family):
    root,report,*_=family
    result=validate_cep_handoff(report,root,'case')
    assert result['errors']==[]
    assert len(result['candidates'])==2
    assert {item['network_case'] for item in result['candidates']}=={'case'}
    patch=result['candidates'][0]['frs_ed_overrides']
    assert patch['project_root']==str(root)
    assert 'grid_cep' in patch['grid_dir']
    assert 'fcrucopf_cep' in patch['timeseries_root']
    assert patch['weather_years']==list(range(1982,2016))
    assert patch['maintenance']['strict'] is True
    assert patch['maintenance']['output_namespace']=='_maintenance'
    assert 'frequency_response_simulation_cep' in patch['output_dir']
    assert 'export_guard' in patch['output_dir']
    assert patch['output']['overwrite'] is False


def test_single_year_handoff_uses_isolated_export_paths(family):
    root,report,path,_,_=family
    manifest=json.loads(path.read_text())
    exported=root.parent/'export_stage_2030'
    manifest['years']=[2030]
    manifest['source_export_root']=str(exported)
    manifest['export_timeseries_roots']={'2030':str(exported/'timeseries/custom_cep')}
    metadata={'country_reductions':str(root.parent/'opf_metadata/countries.csv'),
              'reserve_requirements':str(root.parent/'opf_metadata/reserves.csv')}
    manifest['source_normal_metadata']={'2030':metadata}
    manifest['files']=[item for item in manifest['files'] if '2040' not in item['relative_path']]
    manifest['thermal_unit_crosswalks'].pop('2040')
    path.write_text(json.dumps(manifest),encoding='utf-8')
    report['years']=[2030]
    for key in ('results','frs_w17_w16_candidates'):
        report[key]=[item for item in report[key] if item['year']==2030]
    result=validate_cep_handoff(report,root,'case')
    assert result['errors']==[]
    assert len(result['candidates'])==1
    patch=result['candidates'][0]['frs_ed_overrides']
    assert patch['grid_dir']==str(exported/'grid_cep/target_year_2030/case')
    assert patch['timeseries_root']==str(exported/'timeseries/custom_cep')
    assert patch['electrolyser']==str(exported/'electrolyser_cep/target_year_2030/electrolyser_power.csv')
    assert {key:patch[key] for key in metadata}==metadata
    report['years']=[2040]
    assert any('years differ' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_normal_unit_schedule_is_rejected_even_when_names_look_similar(family):
    root,report,_,_,schedules=family
    frame(schedules[2030],[{'unit_id':'normal|plant|1','week_start':1,'revision_dur':3}])
    result=validate_cep_handoff(report,root,'case')
    assert any('absent from CEP units' in error for error in result['errors'])


def test_staged_content_tampering_rejected(family):
    root,report,_,units,_=family
    units[2030].write_text('changed',encoding='utf-8')
    assert any('Staged CEP input changed' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_crosswalk_path_escape_rejected(family):
    root,report,path,_,_=family
    manifest=json.loads(path.read_text());manifest['files'][0]['relative_path']='../outside.csv';path.write_text(json.dumps(manifest),encoding='utf-8')
    assert any('escapes staged CEP input' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_unit_capacity_count_conservation_rechecked_after_hashes(family):
    root,report,path,units,_=family
    text=units[2030].read_text();units[2030].write_text(text.replace(';100;50;', ';100;100;'),encoding='utf-8')
    manifest=json.loads(path.read_text())
    for item in manifest['files']:
        item['sha256']=digest(root/item['relative_path'])
    path.write_text(json.dumps(manifest),encoding='utf-8')
    assert any('per-unit capacity differs' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_duplicate_annual_unit_revision_rejected(family):
    root,report,_,_,schedules=family
    with schedules[2030].open('a',encoding='utf-8') as f:f.write('cep|2030|unit|000001;52;3\n')
    assert any('Duplicate annual' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_no_executable_handoff_when_audit_failed(tmp_path):
    from planning.maintenance_audit import save_reports
    report={'audited_utc':'now','run_tag':'case','passed':False,'frs_w17_w16_candidates':[{'unsafe':'path'}],'results':[]}
    save_reports(report,tmp_path)
    assert json.loads((tmp_path/'maintenance_frs_handoff.json').read_text())['candidates']==[]


def test_native_cep_changes_after_staging_block_handoff(family):
    root,report,path,_,_=family
    source=Path(json.loads(path.read_text())['source_files'][0]['path'])
    source.write_text('new topology after old maintenance',encoding='utf-8')
    assert any('Native CEP source changed' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_missing_frs_ac_mapping_blocks_handoff(family):
    root,report,_,_,_=family
    (Path(report['results'][0]['run_dir'])/'opf_ac_maintenance_requirements.csv').unlink()
    assert validate_cep_handoff(report,root,'case')['errors']


def test_parent_corridor_schedule_resolves_parallel_element_mapping(family):
    root, report, *_ = family
    run = Path(report['results'][0]['run_dir'])
    frame(run / 'opf_ac_maintenance_requirements.csv', [
        {'corridor_id': 'parent__eq_0__c01', 'parent_corridor_id': 'parent', 'source_ac_id': 'eq_0'},
        {'corridor_id': 'parent__eq_0__c02', 'parent_corridor_id': 'parent', 'source_ac_id': 'eq_0'},
        {'corridor_id': 'parent__eq_1__c01', 'parent_corridor_id': 'parent', 'source_ac_id': 'eq_1'},
    ])
    frame(run / 'maint_ac_corridors_linemaint.csv', [
        {'corridor_id': 'parent', 'available_capacity_share': .5, 'week_start': 52},
    ])
    result = validate_cep_handoff(report, root, 'case')
    assert result['errors'] == []
    assert len(result['candidates']) == 2


@pytest.mark.parametrize('corridor', ['unknown', 'parent__unknown_child'])
def test_unmapped_ac_schedule_still_blocks_handoff(family, corridor):
    root, report, *_ = family
    run = Path(report['results'][0]['run_dir'])
    frame(run / 'maint_ac_corridors_linemaint.csv', [
        {'corridor_id': corridor, 'available_capacity_share': .5, 'week_start': 52},
    ])
    assert any('Missing FRS AC mapping' in error
               for error in validate_cep_handoff(report, root, 'case')['errors'])


def test_parent_without_source_ac_id_cannot_release_handoff(family):
    root, report, *_ = family
    run = Path(report['results'][0]['run_dir'])
    frame(run / 'opf_ac_maintenance_requirements.csv', [
        {'corridor_id': 'ac1', 'parent_corridor_id': 'parent', 'source_ac_id': ''},
    ])
    frame(run / 'maint_ac_corridors_linemaint.csv', [
        {'corridor_id': 'parent', 'available_capacity_share': .5, 'week_start': 52},
    ])
    assert any('Missing FRS AC mapping' in error
               for error in validate_cep_handoff(report, root, 'case')['errors'])


def test_out_of_range_branch_share_blocks_handoff(family):
    root,report,_,_,_=family
    frame(Path(report['results'][0]['run_dir'])/'maint_dc_links_linemaint.csv',[{'dc_id':'dc1','available_capacity_share':1.1,'week_start':1}])
    assert any('Invalid FRS branch capacity share' in error for error in validate_cep_handoff(report,root,'case')['errors'])


def test_handoff_output_path_satisfies_native_frs_artifact_contract(family,monkeypatch):
    import importlib.util
    root,report,*_=family
    # Explicit source roots also support isolated CEP development worktrees.
    frs_src = Path(os.environ.get("CEP_FRS_SRC", Path(__file__).resolve().parents[3] / 'frequency_response_simulation/src'))
    source = frs_src / 'common/artifact_layout.py'
    if not source.is_file():pytest.skip('Sibling FRS checkout is unavailable')
    monkeypatch.syspath_prepend(str(source.parents[1]))
    spec=importlib.util.spec_from_file_location('_cep_handoff_artifact_contract',source)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    try:
        spec.loader.exec_module(module)
        patch=validate_cep_handoff(report,root,'case')['candidates'][0]['frs_ed_overrides']
        assert module.canonical_artifact_path(patch['output_dir'],maintenance_variant=patch['maintenance']['output_namespace'],weather_year_variant='seasonal_week17')==Path(patch['output_dir'])
    finally:sys.modules.pop(spec.name,None)
