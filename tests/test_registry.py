import json

from auto_underwrite.registry import Registry


def _record(name="m1", total=50.0, referee=40.0, stage="scored"):
    return {
        "model_name": name,
        "proposal": {"model_name": name},
        "strategy": "random",
        "persona": "default",
        "generation": 0,
        "run_index": 0,
        "fit": total,
        "plausibility": 100.0,
        "parsimony": 50.0,
        "holdout_fit": 80.0,
        "total": total,
        "referee": {"score": referee},
        "stage": stage,
        "code": "def f(): pass",
        "error": "",
    }


def test_registry_round_trip(tmp_path):
    reg = Registry(tmp_path / "registry.sqlite")
    exp = reg.create_experiment("cat_multiple", {"n_runs": 1}, experiment_id="exp1")
    mid = reg.save_model(exp, _record("a", 60.0, 55.0))
    reg.save_model(exp, _record("b", 70.0, 65.0))
    reg.log_event(exp, "scored", "ok", mid, "")
    top = reg.get_top(exp, k=1)
    assert top[0]["model_name"] == "b"
    experiments = reg.list_experiments()
    assert experiments[0]["id"] == "exp1"
    summary = reg.summary(exp)
    assert summary["n_scored"] == 2
    assert summary["best"] == 70.0
    assert reg.completed_indices(exp) == {0}
    reg.log_event(
        exp,
        "usage",
        "snapshot",
        detail='{"calls": 2, "prompt_tokens": 10, "completion_tokens": 5, "session_runs": 1}',
    )
    usage = reg.summary(exp)["llm_usage"]
    assert usage["calls"] == 2
    assert usage["session_runs"] == 1
    failed = _record("c", 0.0, 0.0, stage="analysis")
    failed["run_index"] = 1
    reg.save_model(exp, failed)
    assert reg.completed_indices(exp) == {0, 1}
    assert reg.clear_failures(exp) == 1
    assert reg.completed_indices(exp) == {0}
    out = reg.export_jsonl(exp, tmp_path / "out.jsonl")
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["experiment_id"] == "exp1"
    reg.close()
