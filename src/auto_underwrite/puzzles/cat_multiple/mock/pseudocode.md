# Pseudocode: Tail-Loading Capacity Model

## PARAMETERS
- tail_loading: positive float, [0, 2]
- tail_curvature: positive float, [0, 1.5]
- fixed_cost: float, [0, 0.05]

## DERIVATION
1. Read the expected-loss grid p and the sample-average expected loss p_avg from inputs.
2. Compute the premium multiple for any expected loss x:
   M(x) = 1 + fixed_cost / x + tail_loading * (1/x)^tail_curvature.
3. Evaluate M on the grid for the curve points.
4. Evaluate M(p_avg) for the all-deal average multiple.
5. Compute curve steepness: S = M(p_min) / M(p_max) - 1.
6. Peak-peril ratio = 1 + 0.6 * S.
7. Hard/soft ratio = 1 + 0.2 * S.

The coefficients 0.6 and 0.2 are structural assumptions, not free parameters:
peak perils and hard markets inherit fixed shares of the same tail steepness.

## COMPUTE OUTPUTS
- multiple_low_el = M(p_min)
- multiple_el_1 = M(0.01)
- multiple_el_2 = M(0.02)
- multiple_high_el = M(p_max)
- multiple_avg = M(p_avg)
- peak_peril_ratio = 1 + 0.6 * S
- hard_soft_ratio = 1 + 0.2 * S

## CONDITIONAL MOMENTS
None for this static puzzle.
