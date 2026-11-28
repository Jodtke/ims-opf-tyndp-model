"""Meaningful synthetic-only audit tests; never read live maintenance output."""
import contextlib
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planning import maintenance_audit as a

def js(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")

def frame(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields or list(rows[0]),delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

THERMAL=[dict(group_id="g1",week_start=10,revision_type="standard",revision_dur=3,starts_n=1,n_units_total=1)]
LINE=[dict(corridor_id="c1",week_start=20,starts_n=1,active_n=1,event_dur_weeks=1)]
SEM={"model_semantics":{"ac_network_parameterization":a.SEMANTICS}}

def fixture(root,*,years=a.YEARS,profiles=a.PROFILES,guards=a.GUARDS,phases_selected=a.PHASES,
            case="fcrucopf_res_ward_without_A3_128k", sequential_order="gms_tms", organized=False):
    inp,out,repo=root/"input",root/"output",root/"repo"
    inp.mkdir()
    (repo/"model").mkdir(parents=True)
    (repo/"model/network_build.py").write_text("AC_NETWORK_PARAMETERIZATION_ID="+repr(a.SEMANTICS),encoding="utf-8")
    tag="synthetic_test"
    model=a.maintenance_model_alias(case)
    paths={}
    for spec in a.expected_specs(years=years,profiles=profiles,guards=guards,phases=phases_selected,
                                 sequential_order=sequential_order):
        path=out/spec.profile/str(spec.year)/(spec.kind+"_"+spec.guard+"_"+spec.batch(tag))
        if organized:
            path=out/a.CASE_FAMILIES[case]/str(spec.year)/spec.profile/path.name
        paths[spec]=path
        path.mkdir(parents=True)
        p={"INPUT_MODEL_NAME":case,"YEAR":spec.year,"NUM_WEEKS":52,
         "MAINTENANCE_YEAR_PROFILE":spec.profile,"MAINTENANCE_YEAR_START_WEEK":1 if spec.profile=="jan_dec" else 17,
         "MATRIX_MODEL_ALIAS":model if spec.mode=="opf" else "national",
         "MATRIX_NETWORK_MODE":spec.mode,"NETWORK_MODE":spec.mode,"MATRIX_WEATHER_ALIAS":"k07",
         "MATRIX_BATCH_ID":spec.batch(tag),"RUN_KIND":spec.kind,"NETWORK_REDUCTION_VARIANT":"res_ward",
         "BENDERS":False,"N1_EVALUATION":False,"LINE_MAINT":spec.mode=="opf","LONG_REVISION_ENABLED":False,
         "REVISION_DURATION_SOURCE":"tyndp2024","LINE_MAX_LOADING_FACTOR":0.7,
         "EXACT_EVALUATION_N_WORKERS":24,"PRIMARY_OBJECTIVE":"ens",
         "WARM_START_HEURISTIC":spec.kind!="heuristic_pure",
         "FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC":spec.kind=="opt_tms_warm",
         "FIX_LINE_MAINTENANCE_FROM_HEURISTIC":spec.kind=="opt_gms_warm",
         "COUNTRY_EXPORT_SHORTAGE_GUARD":spec.guard!="no_export_guard",
         "SEQUENTIAL_ORDER":sequential_order if spec.kind in {"opt_gms_warm","opt_tms_warm"} else None,
         "TMS_STRENGTHENING":{"symmetry_breaking":spec.kind=="opt_tms_warm","cycle_cuts":spec.kind=="opt_tms_warm"},
         "GUROBI_PARAMETERS":{"THREADS":12,"TIME_LIMIT_S":14400,"MIP_GAP":0.005}}
        p["GUROBI_PARAMETERS"].update(
            {"MIP_FOCUS":3,"HEURISTICS":0.01} if spec.kind=="opt_tms_warm"
            else {"MIP_FOCUS":1,"HEURISTICS":0.1})
        js(path/"run_config.json",{**SEM,"params":p,"dirs":{"DIR_BASE":str(inp),"RUN_DIR":str(path)}})
        frame(path/"phase_times.csv",[{"phase":"optimization_total","runtime_s":1}])
        if spec.kind=="heuristic_pure":
            frame(path/a.THERMAL,THERMAL)
            if spec.mode=="opf":
                for name in a.LINES:frame(path/name,LINE)
            js(path/"heuristic_stats_heuristic.json",{"schedule_only":1,"method":"node_residual_schedule_only"})
            suffixes=[f"_heuristic_eval_{guard}" for guard in guards]
        else:suffixes=["_linemaint" if spec.mode=="opf" else ""]
        for suffix in suffixes:
            for name in a.SOLUTION_OUTPUTS:frame(path/f"{name}{suffix}.csv",[],["native_column"])
            frame(path/f"run_metrics{suffix}.csv",[{"ref_year":spec.year,"status":2,"status_name":"OPTIMAL",
             "sol_count":1,"obj_val":100,"best_bound":100,"mip_gap":0,"runtime_s":1,
             "country_export_shortage_guard":int(not suffix.endswith("_no_export_guard") and spec.guard!="no_export_guard")}])
            schedule = ([{**row, "week_start": 11} for row in THERMAL]
                        if sequential_order=="gms_tms" and spec.kind in {"opt_gms_warm", "opt_tms_warm"}
                        else THERMAL)
            frame(path/f"maint_groups{suffix}.csv",schedule)
            if spec.mode=="opf":
                for name in ("maint_ac_corridors","maint_dc_links"):frame(path/f"{name}{suffix}.csv",LINE)
            if spec.kind=="heuristic_pure":
                js(path/f"heuristic_fixed_schedule_evaluation_stats{suffix}.json",{"method":"existing_heuristic_schedule_evaluation",
                 "ref_year":spec.year,"status_name":"OPTIMAL","evaluation_output_suffix":suffix,"runtime_s":1,
                 "sol_count":1,"schedule_source_dir":str(path),"exact_fixed_schedule_evaluation":spec.mode=="opf"})
                if spec.mode=="opf":
                    frame(path/f"exact_fixed_schedule_summary{suffix}.csv",[{"status":"OK","subproblems":1,"subproblems_nonoptimal":0,"max_feasibility_slack":0}])
                    frame(path/f"exact_fixed_schedule_weekly{suffix}.csv",[{"status_phase_i":"OPTIMAL","status_ens":"OPTIMAL","error_message":""}])
    for spec,path in paths.items():
        if spec.kind=="heuristic_pure":continue
        pure=paths[a.Spec(spec.mode,spec.profile,spec.year,"heuristic_pure")]
        required=(a.THERMAL,)+(a.LINES if spec.mode=="opf" else ())
        warm=inp/"warm_start"/spec.mode/spec.profile/str(spec.year)/spec.guard
        if sequential_order=="gms_tms" and spec.kind=="opt_tms_warm":
            gms=paths[a.Spec(spec.mode,spec.profile,spec.year,"opt_gms_warm",spec.guard)]
            initial_warm=warm
            warm=gms/"tms_warm_start"
            warm.mkdir(parents=True,exist_ok=True)
            sources={a.THERMAL:gms/"maint_groups_linemaint.csv",
                     **{name:initial_warm/name for name in a.LINES}}
            for name,source in sources.items():shutil.copy2(source,warm/name)
            js(warm/"sequential_warm_start_source.json",{**SEM,"batch_id":spec.batch(tag),
             "pipeline":"heuristic_tms__optimized_gms__tms_optimization","gms_run_dir":str(gms),
             "heuristic_warm_start_dir":str(initial_warm),"destination":str(warm),
             "copied_files":[{"role":"optimized_gms" if name==a.THERMAL else "heuristic_tms",
                              "source":str(source),"target":str(warm/name)} for name,source in sources.items()]})
        elif sequential_order=="tms_gms" and spec.kind=="opt_gms_warm":
            tms=paths[a.Spec(spec.mode,spec.profile,spec.year,"opt_tms_warm",spec.guard)]
            warm=tms/"gms_warm_start"
            warm.mkdir(parents=True,exist_ok=True)
            sources={a.THERMAL:pure/a.THERMAL,a.LINES[0]:tms/"maint_ac_corridors_linemaint.csv",a.LINES[1]:tms/"maint_dc_links_linemaint.csv"}
            for name,source in sources.items():shutil.copy2(source,warm/name)
            frame(tms/"opf_ac_maintenance_requirements.csv",[],["corridor_id","parent_corridor_id","required_maintenance_starts_per_year"])
            js(warm/"sequential_warm_start_source.json",{**SEM,"batch_id":spec.batch(tag),
             "pipeline":"heuristic_gms__optimized_tms__gms_optimization","tms_run_dir":str(tms),"destination":str(warm),
             "copied_files":[{"role":"synthetic","source":str(source),"target":str(warm/name)} for name,source in sources.items()]})
        else:
            warm.mkdir(parents=True,exist_ok=True)
            for name in required:shutil.copy2(pure/name,warm/name)
            js(warm/"warm_start_source.json",{**SEM,"batch_id":a.Spec(spec.mode,spec.profile,spec.year,"heuristic_pure").batch(tag),
             "source_run_dir":str(pure),"destination":str(warm),"copied_files":list(required)})
        cfg=json.loads((path/"run_config.json").read_text())
        cfg["params"]["WARM_START_HEURISTIC_DIR"]=str(warm)
        js(path/"run_config.json",cfg)
    cfg={"profiles":list(profiles),"phases":list(phases_selected),"models":[model],
     "tyndp_years":list(years),f"model_name_{model}":case,"national_resource_model":model,"guards":list(guards),
     "objective":"ens","benders":False,"n1_evaluation":False,
     "network_reduction_variant":"res_ward","line_max_loading_factor":0.7,"threads_per_solve":12,
     "time_limit_s_per_solve":14400,"exact_evaluation_workers_per_profile":24,
     "opf_gurobi":{"MIP_GAP":0.005},"national_gurobi":{"MIP_GAP":0.005}}
    if sequential_order=="tms_gms":cfg["opf_sequential_tms_gms"]=True
    else:
        cfg["opf_sequential_order"]=sequential_order
        cfg["opf_tms_gurobi_overrides"]={"MIP_FOCUS":3,"HEURISTICS":0.01}
        cfg["tms_strengthening_overrides"]={}
    phases={}
    selected_profiles=tuple(profiles)
    for phase in ("tyndp_opf","tyndp_ed_national","actual_opf","actual_ed_national"):
        active=phase in phases_selected
        state="completed" if active else "skipped"
        profiles={}
        for profile in selected_profiles:
            steps=[]
            for key in ["pure_heuristics",*[f"{stage}_{guard}" for guard in guards for stage in ("evaluate","prepare","optimize")]]:
                log=root/"logs"/phase/profile/(key+".log")
                log.parent.mkdir(parents=True,exist_ok=True)
                log.write_text("native synthetic step completed\n",encoding="utf-8")
                command=["python","matrix.py","--gurobi-threads","12","--gurobi-time-limit-s","14400",
                 "--line-max-loading-factor","0.7","--exact-evaluation-workers","24",f"--model-name-{model}",case,"--national-resource-model",model,
                 "--gurobi-param","MIP_GAP=0.005"]
                if phase=="tyndp_opf" and key.startswith("optimize_"):
                    command.append("--sequential-"+sequential_order.replace("_","-"))
                steps.append({"key":key,"state":state,"returncode":0,"command":command,"log_file":str(log)})
            profiles[profile]={"state":state,"steps":steps}
        phases[phase]={"state":state,"profiles":profiles}
    status=root/"status.json"
    js(status,{"state":"completed","dry_run":False,"run_tag":tag,"input_root":str(inp),"output_root":str(out),"configuration":cfg,"phases":phases})
    return dict(status=status,input=inp,output=out,tag=tag,case=case,repo=repo,paths=paths)

class AuditTests(unittest.TestCase):
    def test_paper_grid_audits_bind_native_alias_to_exact_case(self):
        for budget in (128,256):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as directory:
                selected=dict(years=(2030,),profiles=("w17_w16",),guards=("export_guard",),phases_selected=("tyndp_opf",))
                f=fixture(Path(directory),case=f"res_ward_without_A3_{budget}k",organized=True,**selected)
                def audit():
                    return a.Audit(f["status"],f["input"],f["output"],f["tag"],f["case"],f["repo"],
                                   years=(2030,),profiles=("w17_w16",),guards=("export_guard",),phases=("tyndp_opf",)).run()
                self.assertTrue(audit()["passed"],audit()["errors"])
                wrong=json.loads(f["status"].read_text())
                wrong["configuration"]["models"]=["k256" if budget==128 else "k128"]
                js(f["status"],wrong)
                result=audit()
                self.assertFalse(result["passed"])
                self.assertTrue(any("models" in error for error in result["errors"]))

    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix="audit_fixture_")
        cls.root=Path(cls.temp.name)
        cls.fixture=fixture(cls.root)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def audit(self):
        f=self.fixture
        return a.Audit(f["status"],f["input"],f["output"],f["tag"],f["case"],f["repo"]).run()
    @contextlib.contextmanager
    def altered(self,path,transform):
        before=path.read_bytes()
        try:
            transform(path)
            yield
        finally:path.write_bytes(before)
    def mip(self):return self.fixture["paths"][a.Spec("opf","jan_dec",2030,"opt_gms_warm","export_guard")]
    def edit_row(self,path,**changes):
        with path.open(newline="",encoding="utf-8") as handle:rows=list(csv.DictReader(handle,delimiter=";"))
        rows[0].update(changes)
        frame(path,rows)
    def test_complete_matrix_with_native_optional_empty_tables(self):
        result=self.audit()
        self.assertEqual([],result["errors"])
        self.assertTrue(result["ready_for_downstream"])
        self.assertEqual({"mip":24,"heuristic_evaluation":16,"pure_heuristic":8},result["counts"])
        self.assertEqual(8,len(result["frs_w17_w16_candidates"]))
        self.assertEqual("gms_tms", result["sequential_order"])
        for candidate in result["frs_w17_w16_candidates"]:
            if candidate["network_mode"] == "opf":
                expected=self.fixture["paths"][a.Spec("opf","w17_w16",candidate["year"],
                                                      "opt_tms_warm",candidate["guard"])]
                self.assertEqual(str(expected),candidate["run_dir"])
                self.assertEqual("opt_tms_warm",candidate["run_kind"])

    def final_tms(self):
        return self.fixture["paths"][a.Spec("opf","jan_dec",2030,"opt_tms_warm","export_guard")]

    def test_legacy_order_requires_explicit_selection_and_releases_final_gms(self):
        selected=dict(years=(2030,),profiles=("w17_w16",),guards=("export_guard",),phases=("tyndp_opf",))
        with tempfile.TemporaryDirectory() as directory:
            f=fixture(Path(directory),sequential_order="tms_gms",phases_selected=selected["phases"],
                      **{key:value for key,value in selected.items() if key!="phases"})
            def audit(**kwargs):
                return a.Audit(f["status"],f["input"],f["output"],f["tag"],f["case"],f["repo"],
                               **selected,**kwargs).run()
            self.assertFalse(audit()["passed"])
            report=audit(sequential_order="tms_gms")
            self.assertTrue(report["passed"],report["errors"])
            self.assertEqual("opt_gms_warm",report["frs_w17_w16_candidates"][0]["run_kind"])

    def test_reversed_command_cannot_pass_with_correct_status_label(self):
        def change(path):
            value=json.loads(path.read_text())
            step=value["phases"]["tyndp_opf"]["profiles"]["jan_dec"]["steps"][3]
            step["command"]=["--sequential-tms-gms" if x=="--sequential-gms-tms" else x
                             for x in step["command"]]
            js(path,value)
        with self.altered(self.fixture["status"],change):report=self.audit()
        self.assertTrue(any("Step sequential order differs" in error for error in report["errors"]))

    def test_tms_cannot_reuse_heuristic_gms_instead_of_optimized_gms(self):
        target=self.mip()/"tms_warm_start"/a.THERMAL
        with self.altered(target,lambda path:frame(path,THERMAL)):report=self.audit()
        self.assertFalse(report["passed"])
        self.assertTrue(any("Sequential copied schedule differs" in error for error in report["errors"]))

    def test_sequential_manifest_binds_source_roles_and_guard(self):
        path=self.mip()/"tms_warm_start/sequential_warm_start_source.json"
        for key in ("gms_run_dir","role"):
            with self.subTest(key=key):
                def change(target):
                    value=json.loads(target.read_text())
                    if key=="role":value["copied_files"][0]["role"]="heuristic_gms"
                    else:value[key]=str(self.fixture["paths"][a.Spec("opf","jan_dec",2030,"opt_gms_warm","no_export_guard")])
                    js(target,value)
                with self.altered(path,change):report=self.audit()
                self.assertFalse(report["passed"])
                self.assertTrue(any("provenance mismatch" in error for error in report["errors"]))

    def test_final_tms_must_preserve_optimized_thermal_decisions(self):
        path=self.final_tms()/"maint_groups_linemaint.csv"
        with self.altered(path,lambda target:self.edit_row(target,week_start=12)):report=self.audit()
        self.assertFalse(report["passed"])
        self.assertTrue(any("Final TMS changed the fixed optimized GMS" in error for error in report["errors"]))

    def test_tms_uses_stage_specific_gurobi_profile(self):
        def change(path):
            value=json.loads(path.read_text())
            value["params"]["GUROBI_PARAMETERS"]["MIP_FOCUS"]=1
            js(path,value)
        with self.altered(self.final_tms()/"run_config.json",change):report=self.audit()
        self.assertFalse(report["passed"])
        self.assertTrue(any("MIP_FOCUS changed for opt_tms_warm" in error for error in report["errors"]))

    def edited_params(self,run,**changes):
        def change(path):
            value=json.loads(path.read_text())
            value["params"].update(changes)
            js(path,value)
        return self.altered(run/"run_config.json",change)

    def test_sequential_stages_record_order_and_tms_strengthening(self):
        cuts_off={"symmetry_breaking":True,"cycle_cuts":False}
        cases=((self.final_tms(),{"SEQUENTIAL_ORDER":"tms_gms"},"Run parameter SEQUENTIAL_ORDER"),
               (self.mip(),{"SEQUENTIAL_ORDER":None},"Run parameter SEQUENTIAL_ORDER"),
               (self.final_tms(),{"TMS_STRENGTHENING":cuts_off},"Run TMS strengthening cycle_cuts"),
               (self.final_tms(),{"TMS_STRENGTHENING":None},"Run TMS strengthening symmetry_breaking"),
               (self.mip(),{"TMS_STRENGTHENING":cuts_off},"Run TMS strengthening symmetry_breaking"))
        for run,changes,message in cases:
            with self.subTest(run=run.name,changes=changes):
                with self.edited_params(run,**changes):report=self.audit()
                self.assertFalse(report["passed"])
                self.assertTrue(any(message in error for error in report["errors"]),report["errors"])

    def test_supervisor_cannot_override_tms_strengthening(self):
        def change(path):
            value=json.loads(path.read_text())
            value["configuration"]["tms_strengthening_overrides"]={"cycle_cuts":False}
            js(path,value)
        with self.altered(self.fixture["status"],change):report=self.audit()
        self.assertFalse(report["passed"])
        self.assertTrue(any("TMS strengthening overrides" in error for error in report["errors"]))

    def test_step_line_loading_factor_must_match_audit_limit(self):
        def change(path):
            value=json.loads(path.read_text())
            command=value["phases"]["tyndp_opf"]["profiles"]["jan_dec"]["steps"][3]["command"]
            command[command.index("--line-max-loading-factor")+1]="1.0"
            js(path,value)
        with self.altered(self.fixture["status"],change):report=self.audit()
        self.assertFalse(report["passed"])
        self.assertTrue(any("Step --line-max-loading-factor differs" in error for error in report["errors"]))

    def test_single_2030_opf_chain_audits_without_future_year_outputs(self):
        with tempfile.TemporaryDirectory(prefix="audit_selected_") as directory:
            selected=dict(years=(2030,),profiles=("w17_w16",),guards=("export_guard",),phases=("tyndp_opf",))
            f=fixture(Path(directory),years=selected["years"],profiles=selected["profiles"],
                      guards=selected["guards"],phases_selected=selected["phases"])
            result=a.Audit(f["status"],f["input"],f["output"],f["tag"],f["case"],f["repo"],**selected).run()
            self.assertTrue(result["passed"],result["errors"])
            self.assertEqual({"mip":2,"heuristic_evaluation":1,"pure_heuristic":1},result["counts"])
            self.assertEqual(1,len(result["frs_w17_w16_candidates"]))
            self.assertEqual([2030],result["years"])
            # An omitted selected stage remains an error, despite selecting a subset.
            path=f["paths"][a.Spec("opf","w17_w16",2030,"opt_gms_warm","export_guard")]
            (path/"run_config.json").unlink()
            broken=a.Audit(f["status"],f["input"],f["output"],f["tag"],f["case"],f["repo"],**selected).run()
            self.assertFalse(broken["passed"])
            self.assertTrue(any("Expected exactly one" in error for error in broken["errors"]))
    def test_time_limit_with_incumbent_and_larger_gap_is_accepted(self):
        path=self.mip()/"run_metrics_linemaint.csv"
        with self.altered(path,lambda p:self.edit_row(p,status=9,status_name="TIME_LIMIT",mip_gap=0.15)):
            result=self.audit()
        self.assertTrue(result["passed"],result["errors"])
        self.assertTrue(any("exceeds 0.005" in value for value in result["warnings"]))
        self.assertTrue(any(row.get("status_name")=="TIME_LIMIT" for row in result["results"]))
    def test_no_incumbent_blocks_even_when_supervisor_completed(self):
        path=self.mip()/"run_metrics_linemaint.csv"
        with self.altered(path,lambda p:self.edit_row(p,status=9,status_name="TIME_LIMIT",sol_count=0,obj_val="nan")):
            result=self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("No finite feasible incumbent" in value for value in result["errors"]))
    def test_wrong_node_case_and_solver_threads_block(self):
        path=self.mip()/"run_config.json"
        def change(p):
            cfg=json.loads(p.read_text())
            cfg["params"]["INPUT_MODEL_NAME"]="wrong_case"
            cfg["params"]["GUROBI_PARAMETERS"]["THREADS"]=48
            cfg["params"]["LINE_MAX_LOADING_FACTOR"]=1.0
            js(p,cfg)
        with self.altered(path,change):result=self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("INPUT_MODEL_NAME" in value for value in result["errors"]))
        self.assertTrue(any("THREADS" in value for value in result["errors"]))
        self.assertTrue(any("LINE_MAX_LOADING_FACTOR" in value for value in result["errors"]))
    def test_unselected_phase_failure_marker_blocks(self):
        path=self.fixture["status"]
        def change(p):
            doc=json.loads(p.read_text())
            doc["phases"]["actual_opf"]["errors"]=["unexpected worker failure"]
            js(p,doc)
        with self.altered(path,change):result=self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("unexpected worker failure" in value for value in result["errors"]))
    def test_iis_artifact_and_matrix_error_log_block(self):
        marker=self.mip()/"iis_summary.csv"
        marker.write_text("infeasible\n",encoding="utf-8")
        log=self.root/"logs/tyndp_opf/jan_dec/pure_heuristics.log"
        try:
            with self.altered(log,lambda p:p.write_text("[matrix] ERROR broken output\n",encoding="utf-8")):result=self.audit()
        finally:marker.unlink()
        self.assertFalse(result["passed"])
        self.assertTrue(any("Native failure artifact" in value for value in result["errors"]))
        self.assertTrue(any("Failure marker in" in value for value in result["errors"]))
    def test_broken_warm_provenance_blocks(self):
        path=self.mip()/"run_config.json"
        cfg=json.loads(path.read_text())
        manifest=Path(cfg["params"]["WARM_START_HEURISTIC_DIR"])/"warm_start_source.json"
        def change(p):
            value=json.loads(p.read_text())
            value["batch_id"]="other_batch"
            js(p,value)
        with self.altered(manifest,change):result=self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("warm provenance batch mismatch" in value for value in result["errors"]))
    def test_missing_exact_weekly_and_invalid_duration_block(self):
        pure=self.fixture["paths"][a.Spec("opf","jan_dec",2030,"heuristic_pure")]
        path=pure/"exact_fixed_schedule_weekly_heuristic_eval_export_guard.csv"
        schedule=self.mip()/"maint_groups_linemaint.csv"
        with self.altered(path,lambda p:p.write_text("status_phase_i;status_ens\n",encoding="utf-8")):
            with self.altered(schedule,lambda p:self.edit_row(p,revision_dur=0)):result=self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("Incomplete exact topology" in value for value in result["errors"]))
        self.assertTrue(any("Invalid schedule duration" in value for value in result["errors"]))
    def test_report_files_have_failing_release_marker(self):
        result=self.audit()
        result.update(passed=False,ready_for_downstream=False,status="failed")
        destination=self.root/"report"
        a.save_reports(result,destination)
        self.assertFalse(json.loads((destination/"maintenance_audit.json").read_text())["ready_for_downstream"])
        self.assertFalse(json.loads((destination/"maintenance_frs_handoff.json").read_text())["maintenance_audit_passed"])
        with (destination/"maintenance_audit_results.csv").open(newline="") as handle:
            self.assertEqual(48,len(list(csv.DictReader(handle))))


    def test_infeasible_baseline_warns_with_valid_mips(self):
        pure=self.fixture["paths"][a.Spec("opf","jan_dec",2030,"heuristic_pure")]
        suffix="_heuristic_eval_export_guard"
        diagnostics=pure/f"heuristic_fixed_schedule_evaluation_stats{suffix}.json"
        saved={}
        for path in pure.iterdir():
            if suffix in path.name:saved[path]=path.read_bytes()
        try:
            for path in saved:
                if path!=diagnostics:path.unlink()
            value=json.loads(diagnostics.read_text())
            value.update(status_name="INFEASIBLE",sol_count=0,exact_fixed_schedule_evaluation=False)
            js(diagnostics,value)
            result=self.audit()
        finally:
            for path,data in saved.items():path.write_bytes(data)
        self.assertTrue(result["passed"],result["errors"])
        self.assertEqual(16,result["counts"]["heuristic_evaluation"])
        self.assertTrue(any("Heuristic baseline INFEASIBLE" in value for value in result["warnings"]))
        self.assertTrue(any(row.get("exact_evaluation")=="skipped_no_incumbent" for row in result["results"]))
    def test_missing_baseline_diagnostics_blocks(self):
        pure=self.fixture["paths"][a.Spec("opf","jan_dec",2030,"heuristic_pure")]
        path=pure/"heuristic_fixed_schedule_evaluation_stats_heuristic_eval_export_guard.json"
        before=path.read_bytes()
        try:
            path.unlink()
            result=self.audit()
        finally:path.write_bytes(before)
        self.assertFalse(result["passed"])
        self.assertTrue(any("Unreadable JSON" in value for value in result["errors"]))

if __name__=="__main__":unittest.main()
