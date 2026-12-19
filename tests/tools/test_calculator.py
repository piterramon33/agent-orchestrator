"""calculator: arithmetic only, and nothing that can hang or escape."""

import time

import pytest


def _calc(registry, expression):
    return registry.execute("calculator", {"expression": expression})


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2", "3"),
        ("(3 + 4) * 2 / 7", "2.0"),
        ("2 + 3 * 4", "14"),
        ("2 ** 10", "1024"),
        ("-2 ** 2", "-4"),  # Python precedence: -(2 ** 2)
        ("17 // 5", "3"),
        ("17 % 5", "2"),
        ("+5 - -5", "10"),
        ("0.1 + 0.2", "0.30000000000000004"),
        ("2 ** -1", "0.5"),
        ("1e3 * 2", "2000.0"),
    ],
)
def test_arithmetic(registry, expression, expected):
    result = _calc(registry, expression)
    assert result.ok and result.content == expected


def test_calculator_is_low_risk(registry):
    assert registry.risk_of("calculator").value == "low"


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("1 / 0", "division by zero"),
        ("5 % 0", "division by zero"),
        ("1 +", "not a valid expression"),
        ("__import__('os').system('echo hi')", "unsupported expression element"),
        ("open('/etc/passwd')", "unsupported expression element"),
        ("x + 1", "unsupported expression element"),
        ("'a' * 3", "unsupported expression element"),
        ("True + 1", "unsupported expression element"),
        ("[1, 2][0]", "unsupported expression element"),
        ("(-8) ** 0.5", "not a real number"),
        ("2.0 ** 100000", "result too large"),
    ],
)
def test_errors_go_back_to_claude(registry, expression, message):
    result = _calc(registry, expression)
    assert not result.ok and message in result.content


@pytest.mark.parametrize("expression", ["9 ** 9 ** 9", "2 ** 100000", "(10 ** 1000) ** 1000"])
def test_huge_results_are_refused_quickly(registry, expression):
    start = time.monotonic()
    result = _calc(registry, expression)
    assert not result.ok and "result too large" in result.content
    assert time.monotonic() - start < 2


def test_big_but_reasonable_numbers_still_work(registry):
    result = _calc(registry, "2 ** 1000")
    assert result.ok and result.content == str(2**1000)


def test_long_expressions_are_refused(registry):
    result = _calc(registry, "1+" * 300 + "1")
    assert not result.ok and result.content.startswith("Invalid input for calculator")
