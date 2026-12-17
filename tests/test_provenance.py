
from auto_underwrite.provenance import (
    estimate_targets,
    implied_expected_loss,
    log_log_fit,
    path_moments,
    predict_multiple,
)


def test_log_log_fit_recovers_power_law():
    points = [(0.01, 4.0), (0.02, 2.0), (0.04, 1.0)]
    intercept, slope, r2 = log_log_fit(points)
    assert abs(slope + 1.0) < 1e-9
    assert abs(r2 - 1.0) < 1e-9
    assert abs(predict_multiple(intercept, slope, 0.01) - 4.0) < 1e-9
    assert abs(implied_expected_loss(intercept, slope, 2.0) - 0.02) < 1e-12


def test_same_risk_path_amplitude():
    stats = path_moments([3.1, 2.5, 3.5, 2.8])
    assert abs(stats["amplitude"] - 1.4) < 1e-12
    assert stats["ar1"] < 0.0


def test_estimate_targets_is_internally_consistent():
    estimates = estimate_targets()
    curve = estimates["curve"]
    assert curve["r_squared"] > 0.9
    assert 0.02 < curve["implied_expected_loss_for_2_69"] < 0.10
    assert abs(curve["multiple_at_implied_el"] - 2.69) < 1e-9
    assert all(estimates["checks"].values())
    assert abs(estimates["holdout"]["peak_peril_ratio"] - 2.13) < 0.01
    assert abs(estimates["holdout"]["hard_soft_ratio_at_2pct"] - 1.36) < 0.01
