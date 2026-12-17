# Pseudocode: Capital-Gap Cycle Model

## PARAMETERS
- price_stickiness: [0, 0.99]
- loss_sensitivity: [0, 8]
- capital_rebuild_speed: [0, 1]
- shock_loading: [0, 3]
- price_capital_sensitivity: [0, 3]

## DERIVATION
1. Read common random shocks and impulse paths from inputs.
2. Initialize log capital gap k and log price multiple m at zero.
3. For each annual period t:
   - k_t = (1 - kappa) * k_{t-1} - beta * loss_t
   - m_t = phi * m_{t-1} + eta * (-k_t) + delta * impulse_t
4. Convert m to price multiples: M_t = exp(m_t).
5. Compute amplitude as exp(2 * sd(m_t)) after burn-in.
6. Estimate persistence by an AR(1) regression on demeaned m.
7. Compute the one-year post-impulse response relative to the pre-impulse price.
8. Set hard/soft ratio equal to the cycle amplitude.
9. Compute corr(m, k) after burn-in.

## COMPUTE OUTPUTS
- cycle_amplitude
- persistence
- post_shock_response
- hard_soft_ratio
- capital_price_correlation

## CONDITIONAL MOMENTS
The impulse response is the conditional moment.
