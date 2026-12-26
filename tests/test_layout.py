"""Tests for the folders: the settings find the top one, a finished final run stays closed, and the tests that
check who opens the locked years look at every script."""
from pathlib import Path

import pytest

from mvm import config as C
from mvm.experiments import danger as DG
from mvm.experiments import final_check as FC
from mvm.experiments import industries as IND
from mvm.experiments import report_days as RP
from mvm.experiments import with_financials as W
from mvm.sources import data as D
from mvm.sources import financials as FIN

TOP = Path(__file__).resolve().parent.parent


def test_the_settings_know_the_top_folder():
    assert C.ROOT.samefile(TOP) and (C.ROOT / "demo.py").exists() and (C.ROOT / "results" / "runs.csv").exists()
    assert C.DATA_DIR == C.ROOT / "data"


@pytest.mark.parametrize("script, options", [(FC, []), (DG, ["--final"]), (IND, ["--final"]), (W, ["--final"]),
                                             (RP, [])])
def test_a_finished_final_run_is_found_and_refused(script, options, monkeypatch):
    """With the real results folder. Should a refusal ever fail, the run stops here before it reads a single number."""
    def stop(*args, **kwargs):
        raise AssertionError("a final run was about to start")
    for module, name in [(D, "load_panel"), (D, "benchmark_prices"), (IND, "load_groups"), (FIN, "load")]:
        monkeypatch.setattr(module, name, stop)
    with pytest.raises(SystemExit, match="Refused: .* already exists"):
        script.main(options)


def test_the_search_for_scripts_reaches_every_folder(scripts, tmp_path):
    searched = ["demo.py", "mvm/config.py", "mvm/engine/model.py", "mvm/new/deeper/x.py", "paper/draw.py"]
    left_out = ["tests/test_x.py", "data/x.py", ".venv/lib/x.py", "my_env/lib/x.py"]
    for name in [*searched, *left_out, "my_env/pyvenv.cfg"]:                    # the last one marks an environment
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    assert list(scripts(tmp_path)) == searched
