def simulate_moments(params, inputs):
    """Capital-gap model of the catastrophe underwriting cycle.

    An event depletes capital and directly reprices the market. Prices are
    sticky, and capital rebuilds slowly, so the price effect persists. All
    moments are simulated from common random shocks supplied in inputs; no
    target values are used.
    """
    import numpy as np

    shocks = np.asarray(inputs["shocks"], dtype=float)
    impulse = np.asarray(inputs["impulse"], dtype=float)
    n_paths, n_periods = shocks.shape
    burnin = int(inputs.get("burnin", 20))
    impulse_period = int(inputs.get("impulse_period", n_periods // 2))
    horizon = int(inputs.get("response_horizon", 1))

    phi = float(params["price_stickiness"])
    beta = float(params["loss_sensitivity"])
    kappa = float(params["capital_rebuild_speed"])
    delta = float(params["shock_loading"])
    eta = float(params["price_capital_sensitivity"])

    log_m = np.zeros((n_paths, n_periods), dtype=float)
    log_k = np.zeros((n_paths, n_periods), dtype=float)

    for t in range(1, n_periods):
        loss = shocks[:, t]
        log_k[:, t] = (1.0 - kappa) * log_k[:, t - 1] - beta * loss
        log_m[:, t] = (
            phi * log_m[:, t - 1]
            + eta * (-log_k[:, t])
            + delta * impulse[:, t]
        )

    post = log_m[:, burnin:]
    amplitude = float(np.exp(2.0 * np.std(post)))

    centered = post - np.mean(post, axis=1, keepdims=True)
    denom = float(np.sum(centered[:, :-1] * centered[:, :-1]))
    persistence = float(np.sum(centered[:, 1:] * centered[:, :-1]) / denom) if denom > 0 else 0.0
    persistence = float(np.clip(persistence, 0.0, 1.0))

    response_period = impulse_period + horizon
    if 1 <= response_period < n_periods:
        response = float(
            np.mean(
                np.exp(log_m[:, response_period] - log_m[:, impulse_period - 1])
            )
            - 1.0
        )
    else:
        response = 0.0

    corr_matrix = np.corrcoef(
        log_m[:, burnin:].reshape(-1), log_k[:, burnin:].reshape(-1)
    )
    corr = float(corr_matrix[0, 1]) if np.isfinite(corr_matrix[0, 1]) else 0.0

    return {
        "cycle_amplitude": amplitude,
        "persistence": persistence,
        "post_shock_response": response,
        "hard_soft_ratio": amplitude,
        "capital_price_correlation": corr,
    }
