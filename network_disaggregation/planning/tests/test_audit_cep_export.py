import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planning import audit_cep_export as audit


def test_failed_or_missing_exports_never_release_downstream(tmp_path):
    config=tmp_path/'cep.yaml'
    config.write_text('project_root: '+str(tmp_path/'missing')+'\ndata_root: '+str(tmp_path/'data')+'\n',encoding='utf-8')
    report=tmp_path/'reports/cep_audit.json'
    assert audit.main(['--config',str(config),'--report',str(report)])==1
    result=json.loads(report.read_text())
    assert result['status']=='failed'
    assert 'Missing JSON' in result['error']
    assert result['config']==str(config.resolve())


def test_audit_cli_does_not_launch_any_computation(tmp_path,monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('audit launched a process'))
    config=tmp_path/'config.yaml';config.write_text('invalid',encoding='utf-8')
    assert audit.main(['--config',str(config),'--report',str(tmp_path/'audit.json')])==1


def test_cli_saves_success_only_from_completed_validator(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'audit',lambda config:{'status':'passed','config':str(config),'checked_files':[]})
    report=tmp_path/'audit.json'
    assert audit.main(['--config',str(tmp_path/'config.yaml'),'--report',str(report)])==0
    assert json.loads(report.read_text())['status']=='passed'


def test_cli_audits_only_requested_completed_horizon(tmp_path, monkeypatch):
    seen = []
    def selected(config, *, horizons):
        seen.append(horizons)
        return {"status": "passed", "horizons": {"2030": {"status": 2}}}
    monkeypatch.setattr(audit, "audit", selected)
    report = tmp_path / "2030_audit.json"
    assert audit.main(["--config", str(tmp_path / "config.yaml"), "--report", str(report),
                       "--horizons", "2030"]) == 0
    assert seen == [[2030]]


@pytest.mark.parametrize("horizons", [[2030], [2040]])
def test_single_horizon_configuration_reaches_artifact_validation(tmp_path, horizons):
    config = tmp_path / "config.yaml"
    config.write_text("project_root: " + str(tmp_path / "missing") + "\ndata_root: " + str(tmp_path / "data")
                      + "\nhorizons: " + json.dumps(horizons) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing JSON"):
        audit.audit(config)
