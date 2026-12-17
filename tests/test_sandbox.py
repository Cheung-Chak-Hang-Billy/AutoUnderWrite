import pytest

from auto_underwrite.sandbox import SafeExecutor, SandboxError, validate_code

VALID = """
def compute_moments(params, inputs):
    import numpy as np
    p = np.asarray(inputs["expected_loss_grid"], dtype=float)
    return {
        "multiple_avg": float(np.mean(1.0 + params["a"] / p)),
        "multiple_low_el": float(1.0 + params["a"] / p[0]),
        "multiple_high_el": float(1.0 + params["a"] / p[-1]),
        "peak_peril_ratio": 1.0,
        "hard_soft_ratio": 1.0,
    }
"""


def test_valid_code_executes():
    executor = SafeExecutor(VALID, "compute_moments", {"multiple_avg": 2.69})
    out = executor.call(
        {"a": 0.01}, {"expected_loss_grid": [0.005, 0.01, 0.02, 0.05]}
    )
    assert out["multiple_avg"] > 1.0


def test_open_is_rejected():
    code = "def compute_moments(params, inputs):\n    return open('x').read()\n"
    with pytest.raises(SandboxError):
        SafeExecutor(code)


def test_dangerous_import_is_rejected():
    code = "import os\ndef compute_moments(params, inputs):\n    return {}\n"
    issues = validate_code(code)
    assert issues


def test_target_constant_is_flagged():
    code = "def compute_moments(params, inputs):\n    return {'multiple_avg': 2.69}\n"
    issues = validate_code(code, "compute_moments", {"multiple_avg": 2.69})
    assert any("target constant" in issue for issue in issues)


def test_non_dict_return_is_rejected():
    code = "def compute_moments(params, inputs):\n    return 1.0\n"
    executor = SafeExecutor(code)
    with pytest.raises(SandboxError):
        executor.call({}, {})
