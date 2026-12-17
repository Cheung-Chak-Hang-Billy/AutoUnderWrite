from auto_underwrite.llm import extract_code, extract_json, verdict_is_pass


def test_extract_json_fenced():
    text = '```json\n{"model_name": "x", "score": 10}\n```'
    assert extract_json(text)["model_name"] == "x"


def test_extract_json_with_prose():
    text = 'Here is the model: {"a": 1, "b": [2, 3]} Thanks.'
    assert extract_json(text)["a"] == 1


def test_extract_json_python_style_dict():
    text = "```\n{'model_name': 'x', 'score': 10}\n```"
    assert extract_json(text)["model_name"] == "x"


def test_extract_code_fenced():
    text = "```python\ndef compute_moments(params, inputs):\n    return {}\n```"
    assert "def compute_moments" in extract_code(text)


def test_verdict():
    assert verdict_is_pass("OVERALL: PASS")
    assert verdict_is_pass('{"verdict": "PASS"}')
    assert not verdict_is_pass("OVERALL: FAIL")
