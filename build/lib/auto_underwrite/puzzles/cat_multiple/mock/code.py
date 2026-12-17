def compute_moments(params, inputs):
    """Tail-loading model for the catastrophe multiple curve.

    The model maps an expected-loss grid into premium multiples. All outputs are
    derived from the loading function; no target values are used.
    """
    import numpy as np

    grid = np.asarray(inputs["expected_loss_grid"], dtype=float)
    avg_el = float(inputs.get("average_expected_loss", 0.06))
    p = np.clip(grid, 1e-6, 1.0 - 1e-6)
    p_avg = min(max(avg_el, 1e-6), 1.0 - 1e-6)

    tail_loading = float(params["tail_loading"])
    tail_curvature = float(params["tail_curvature"])
    fixed_cost = float(params["fixed_cost"])

    def multiple_at(x):
        return 1.0 + fixed_cost / x + tail_loading * np.power(1.0 / x, tail_curvature)

    multiples = multiple_at(p)
    steepness = float(multiples[0] / multiples[3] - 1.0)

    return {
        "multiple_avg": float(multiple_at(p_avg)),
        "multiple_low_el": float(multiples[0]),
        "multiple_el_1": float(multiples[1]),
        "multiple_el_2": float(multiples[2]),
        "multiple_high_el": float(multiples[3]),
        "peak_peril_ratio": 1.0 + 0.6 * steepness,
        "hard_soft_ratio": 1.0 + 0.2 * steepness,
    }
