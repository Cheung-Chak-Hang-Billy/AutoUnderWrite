from auto_underwrite.puzzles import load_puzzle


def test_cat_spec_loads():
    puzzle = load_puzzle("cat_multiple")
    assert puzzle.spec.id == "cat_multiple"
    assert len(puzzle.spec.fit_targets) == 5
    assert len(puzzle.spec.holdout_targets) == 2
    assert puzzle.spec.metadata["function_name"] == "compute_moments"


def test_cat_baseline_is_flat_and_plausible():
    puzzle = load_puzzle("cat_multiple")
    details = puzzle.baseline_details()
    outputs = details["outputs"]
    assert outputs["multiple_low_el"] < 8.15
    assert outputs["multiple_high_el"] > 1.0
    assert details["implied_lambda_for_low_target"] > 0.4


def test_cycle_spec_loads():
    puzzle = load_puzzle("underwriting_cycle")
    assert puzzle.spec.id == "underwriting_cycle"
    assert puzzle.spec.metadata["function_name"] == "simulate_moments"
    baseline = puzzle.baseline()
    assert baseline["cycle_amplitude"] == 1.0
    assert baseline["persistence"] == 0.0


def test_cycle_prepare_inputs_is_deterministic():
    puzzle = load_puzzle("underwriting_cycle")
    from auto_underwrite.config import RunConfig

    cfg = RunConfig(simulation_paths=10, simulation_periods=20, simulation_burnin=2)
    a = puzzle.prepare_inputs(7, cfg)
    b = puzzle.prepare_inputs(7, cfg)
    assert a["shocks"].shape == (10, 20)
    assert (a["shocks"] == b["shocks"]).all()
    assert (a["impulse"] == b["impulse"]).all()
