
from auto_underwrite.puzzles import load_puzzle
from auto_underwrite.scorer import score_candidate


def test_perfect_fit_scores_100():
    puzzle = load_puzzle("cat_multiple")
    outputs = {
        "multiple_avg": 2.69,
        "multiple_low_el": 8.15,
        "multiple_el_1": 5.24,
        "multiple_el_2": 3.79,
        "multiple_high_el": 2.91,
        "peak_peril_ratio": 2.12,
        "hard_soft_ratio": 1.36,
    }
    params = {"tail_loading": 0.5}
    calibration = {"parameters": [{"name": "tail_loading", "bounds": [0, 1]}]}
    score = score_candidate(puzzle.spec, outputs, params, calibration)
    assert score.fit == 100.0
    assert score.holdout_fit == 100.0
    assert score.total >= 87.5


def test_fit_decays_with_percentage_error():
    puzzle = load_puzzle("cat_multiple")
    outputs = {
        "multiple_avg": 2.69 * 1.2,
        "multiple_low_el": 8.15 * 1.2,
        "multiple_el_1": 5.24 * 1.2,
        "multiple_el_2": 3.79 * 1.2,
        "multiple_high_el": 2.91 * 1.2,
        "peak_peril_ratio": 2.12,
        "hard_soft_ratio": 1.36,
    }
    calibration = {"parameters": [{"name": "x", "bounds": [0, 1]}]}
    score = score_candidate(puzzle.spec, outputs, {"x": 0.5}, calibration)
    assert 0 < score.fit < 100


def test_out_of_bounds_parameter_reduces_plausibility():
    puzzle = load_puzzle("cat_multiple")
    outputs = {t.name: t.value for t in puzzle.spec.targets + puzzle.spec.holdout}
    calibration = {"parameters": [{"name": "x", "bounds": [0.0, 1.0]}]}
    inside = score_candidate(puzzle.spec, outputs, {"x": 0.5}, calibration)
    outside = score_candidate(puzzle.spec, outputs, {"x": 5.0}, calibration)
    assert inside.plausibility == 100.0
    assert outside.plausibility < inside.plausibility


def test_violations_cap_total():
    puzzle = load_puzzle("cat_multiple")
    outputs = {t.name: t.value for t in puzzle.spec.targets + puzzle.spec.holdout}
    calibration = {"parameters": [{"name": "x", "bounds": [0, 1]}]}
    score = score_candidate(
        puzzle.spec, outputs, {"x": 0.5}, calibration, violations=["bad output"]
    )
    assert score.total <= 40.0
