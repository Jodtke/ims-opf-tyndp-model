from pathlib import Path

from visualisation.run_paper_figures import commands, main


def test_bundle_matches_submitted_study():
    plan = commands()
    assert "paper-cost" in plan["results"][0]
    assert {"n128", "n256"} <= set(plan["results"][0])
    assert "2040" in plan["maps"][0] and "256" in plan["maps"][0]
    folder = Path(__file__).resolve().parent
    for jobs in plan.values():
        for script, *_ in jobs:
            assert (folder / script).is_file()


def test_list_reads_no_study_data(capsys):
    assert main(["--list", "--groups", "schematics"]) == 0
    assert "build_sa_heuristic_figure.py" in capsys.readouterr().out
