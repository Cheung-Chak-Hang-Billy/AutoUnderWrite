import json

from auto_underwrite.cli import main


def test_cli_baselines(capsys):
    assert main(["baselines", "--puzzle", "cat_multiple"]) == 0
    output = capsys.readouterr().out
    data = json.loads(output)
    assert data["cat_multiple"]["baseline"]["outputs"]["multiple_low_el"] > 1.0


def test_cli_spec(capsys):
    assert main(["spec", "--puzzle", "underwriting_cycle"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["id"] == "underwriting_cycle"
    assert data["metadata"]["function_name"] == "simulate_moments"


def test_cli_run_mock(tmp_path, capsys):
    registry = tmp_path / "cli.sqlite"
    code = main(
        [
            "run",
            "--puzzle",
            "cat_multiple",
            "--mock",
            "--n",
            "1",
            "--registry",
            str(registry),
            "--experiment",
            "cli_test",
        ]
    )
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["experiment_id"] == "cli_test"
    assert data["n_scored"] == 1
