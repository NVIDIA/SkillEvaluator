# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the packaged calculator reference script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

CALC = Path(__file__).resolve().parents[1] / "src/skillevaluator/tier3/reference_skills/calculator/scripts/calc.py"


def _calc(expression: str, timeout: float = 3) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CALC), expression],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("-40 celsius to fahrenheit", "-40 celsius = -40 fahrenheit"),
        ("-4 fahrenheit to celsius", "-4 fahrenheit = -20 celsius"),
        (".5 kg to lbs", "0.5 kg = 1.102 lbs"),
        ("5. km to miles", "5 km = 3.107 miles"),
        ("+5 km to miles", "5 km = 3.107 miles"),
        ("-10% of 50", "Result: -5"),
        ("12.5% of -80", "Result: -10"),
        (".5% of 100", "Result: 0.5"),
        ("5.% of 100", "Result: 5"),
        ("+5% of 100", "Result: 5"),
        ("10% of .5", "Result: 0.05"),
        ("10% of 5.", "Result: 0.5"),
        ("10% of +5", "Result: 0.5"),
        ("100 celsius to fahrenheit", "100 celsius = 212 fahrenheit"),
        ("15% of 200", "Result: 30"),
        (f"3{'0' * 307} celsius to fahrenheit", "3e+307 celsius = 5.4e+307 fahrenheit"),
        (f"1{'0' * 308} fahrenheit to celsius", "1e+308 fahrenheit = 5.556e+307 celsius"),
    ],
)
def test_conversions_and_percentages_accept_signed_numbers(expression: str, expected: str) -> None:
    result = _calc(expression)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "Result: 14"),
        ("(100 - 25) / 3", "Result: 25"),
        ("2 ** 10", "Result: 1024"),
        ("2**64", "Result: 18446744073709551616"),
        ("2**-2", "Result: 0.25"),
        ("5 miles to km", "5 miles = 8.047 km"),
        ("10 kg to lbs", "10 kg = 22.05 lbs"),
    ],
)
def test_documented_examples_and_exact_powers_are_unchanged(expression: str, expected: str) -> None:
    result = _calc(expression)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1e23", "Result: 1e+23"),
        ("-1e23", "Result: -1e+23"),
        ("1e300", "Result: 1e+300"),
        ("12345678901234567890 / 10", "Result: 1.2345678901234568e+18"),
        ("0.1 * 3 * 1e17", "Result: 3.0000000000000004e+16"),
        ("2**0.5 * 1e20", "Result: 1.4142135623730951e+20"),
        ("2.0**60", "Result: 1152921504606846976"),
        ("2**64 / 2", "Result: 9223372036854775808"),
        ("10**18 / 2", "Result: 500000000000000000"),
        ("1e16", "Result: 10000000000000000"),
        ("9007199254740992.0", "Result: 9007199254740992"),
        ("10**23", "Result: 100000000000000000000000"),
        ("0x8000000000000000 / 1", "Result: 9223372036854775808"),
        ("1e20 + 0e-10000000", "Result: 1e+20"),
        ("(1 + 1e-300) ** 100000 * 1e20", "Result: 1e+20"),
        ("4**0.5 * 1e20", "Result: 2e+20"),
        # Each power is inside the 10,000-bit exact budget and their product is not, so the
        # check gives up and the exact result 2**64 prints in exponent form.
        pytest.param(
            "(1 + 1e-300)**10 * (1 + 1e-300)**10 * 0 + 2**64",
            "Result: 1.8446744073709552e+19",
            id="intermediate-over-exact-budget",
        ),
        pytest.param("(2**64  # half\n/ 2.0)", "Result: 9223372036854775808", id="literal-on-a-later-line"),
        pytest.param("(2**64\r\n/ 2.0)", "Result: 9223372036854775808", id="literal-after-crlf"),
    ],
)
def test_large_float_results_print_only_the_digits_they_hold(expression: str, expected: str) -> None:
    result = _calc(expression)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1234567.5", "Result: 1234567.5"),
        ("-1234567 / 2", "Result: -617283.5"),
        ("100 / 3", "Result: 33.3333333333333"),
        ("2**0.5", "Result: 1.4142135623731"),
        ("15% of 12345678", "Result: 1851851.7"),
        ("50% of 3000000", "Result: 1500000"),
        ("7% of 100", "Result: 7"),
        # Rounding along the way must not show up in the extra digits.
        ("0.1 + 0.2", "Result: 0.3"),
        ("1000.1 - 1000", "Result: 0.1"),
        ("1 % 0.1", "Result: 0"),
        # From 1e15 up, 15 digits would lose the units.
        ("5000000000000123.5 - 1e15", "Result: 4000000000000123.5"),
        ("9000000000000000.5 - 7654321098765433", "Result: 1345678901234567.5"),
        # Rounding must not make a result whole when the exact value is not.
        ("1e16 + 1.5 - 1e16", "Result: 1.5"),
        ("98765432.1 * 123456789.5 % 7", "Result: 3.95"),
        # A whole exact value that a float cannot hold still prints in exponent form.
        ("(1e16 + 1 - 1e16) * 1e23", "Result: 1e+23"),
    ],
)
def test_decimal_results_keep_fifteen_significant_digits(expression: str, expected: str) -> None:
    result = _calc(expression)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_long_sum_does_not_fail_the_exact_check() -> None:
    result = _calc("1e16" + "+2" * 993)

    assert result.returncode == 0, result.stderr
    assert "RecursionError" not in result.stderr
    assert result.stdout.strip() == "Result: 1.0000000000001986e+16"


def test_exact_check_of_a_wide_expression_finishes_quickly() -> None:
    # 16,000 decimal literals, about 80 KB. Re-splitting the whole source for each
    # literal made the exact check quadratic: this took more than 30 s.
    expression = "+".join("(" + "+".join(["1e13"] * 400) + ")" for _ in range(40))

    result = _calc(expression, timeout=10)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Result: 160000000000000000"


@pytest.mark.parametrize(
    "expression",
    [
        "10% of 50 + 5",
        "5 km to miles please",
        "1.2.3 km to miles",
        "1.2.3% of 100",
        "10% of 1.2.3",
        "10% of .",
    ],
)
def test_input_beyond_a_conversion_or_percentage_is_rejected(expression: str) -> None:
    result = _calc(expression)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("Error: ")
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("expression", "units"),
    [
        ("100 celsius to kelvin", "celsius to kelvin"),
        ("5 miles to kilometers", "miles to kilometers"),
        ("10 Inches to CM", "inches to cm"),
        ("-3 km to km", "km to km"),
    ],
)
def test_unsupported_conversions_name_the_supported_units(expression: str, units: str) -> None:
    result = _calc(expression)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == (
        f"Error: Unknown conversion: {units}. Supported units: celsius, fahrenheit, miles, km, kg, lbs, meters, feet"
    )


def test_unknown_conversion_error_clips_long_unit_names() -> None:
    result = _calc(f"1 {'x' * 32768} to {'y' * 32768}")

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == (
        f"Error: Unknown conversion: {'x' * 17}... to {'y' * 17}.... "
        "Supported units: celsius, fahrenheit, miles, km, kg, lbs, meters, feet"
    )


@pytest.mark.parametrize(
    "expression",
    [
        "9**9**9",
        "10**10**10",
        "10.0**400",
        "1e308*10",
        "2**4000",
        "2**(10**309)",
        "2**(10**999)",
        pytest.param(hex(10**1000), id="first-oversized-integer"),
        pytest.param("0x" + "f" * 4000, id="oversized-hex-literal"),
    ],
)
def test_oversized_results_are_rejected_quickly(expression: str) -> None:
    result = _calc(expression)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: result is too large"


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2**-(10**309)", "Result: 0"),
        ("(-3)**-(10**400)", "Result: 0"),
        ("(10**999)**-1", "Result: 0"),
        ("2**-5000", "Result: 0"),
        ("1**-(10**309)", "Result: 1"),
        ("(-1)**-3", "Result: -1"),
    ],
)
def test_huge_negative_integer_exponents_underflow(expression: str, expected: str) -> None:
    result = _calc(expression)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize("expression", ["0.5**(10**400)", "(10**400)*0.0"])
def test_int_operands_outside_float_range_are_reported(expression: str) -> None:
    result = _calc(expression)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: number is outside the floating-point range"


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        pytest.param(f"1{'0' * 400} celsius to fahrenheit", "number is outside the floating-point range", id="unit"),
        pytest.param(f"1{'0' * 400}% of 0", "number is outside the floating-point range", id="percent"),
        pytest.param(f"10% of 1{'0' * 400}", "number is outside the floating-point range", id="base"),
        pytest.param(f"15{'0' * 307} miles to km", "result is too large", id="converted"),
        pytest.param(f"1{'0' * 308} celsius to fahrenheit", "result is too large", id="temperature"),
        pytest.param(f"1{'0' * 308}% of 1{'0' * 308}", "result is too large", id="percentage"),
    ],
)
def test_conversions_and_percentages_stay_in_float_range(expression: str, message: str) -> None:
    result = _calc(expression)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == f"Error: {message}"


def test_non_real_results_are_rejected() -> None:
    result = _calc("(-8)**(1/3)")

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: result is not a real number"


def test_boolean_constants_are_rejected() -> None:
    result = _calc("True+True")

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: Unsupported value: bool"


def test_division_by_zero_message_is_unchanged() -> None:
    result = _calc("1/0")

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: division by zero"
