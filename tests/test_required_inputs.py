"""run.missing_inputs: the run must stop, before writing anything, when an input
every rule needs is empty. Run inside the ml-runner image (see .github/workflows/ci.yml)."""
import pandas as pd

import run


def _inputs(**overrides):
    base = {name: pd.DataFrame({"x": [1]}) for name in run.REQUIRED_INPUTS}
    base.update(overrides)
    return base


def test_all_present_is_fine():
    assert run.missing_inputs(_inputs()) == []


def test_empty_population_is_reported():
    problems = run.missing_inputs(_inputs(pop_ref=pd.DataFrame()))
    assert len(problems) == 1 and problems[0].startswith("pop_ref: 0 rows")


def test_absent_input_is_reported():
    inputs = _inputs()
    del inputs["dim_area"]
    assert [p.split(":")[0] for p in run.missing_inputs(inputs)] == ["dim_area"]


def test_main_exits_2_and_writes_nothing(monkeypatch):
    calls = []

    class FakeConn:
        def close(self):
            calls.append("close")

    monkeypatch.setattr(run.db, "connect", lambda: FakeConn())
    monkeypatch.setattr(run.load_inputs, "load_all", lambda conn: _inputs(pop_ref=pd.DataFrame()))
    monkeypatch.setattr(run, "writeback_run", lambda *a, **k: calls.append("writeback"))
    try:
        run.main()
    except SystemExit as e:
        assert e.code == run.EXIT_MISSING_INPUT
    else:
        raise AssertionError("main() should exit")
    assert calls == ["close"]
