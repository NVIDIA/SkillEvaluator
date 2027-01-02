---
name: calculator
description: Evaluate mathematical expressions and unit conversions. Handles arithmetic, percentages, exponents, and common unit conversions (temperature, distance, weight). No external dependencies.
compatibility: Python 3.10+, no external dependencies
metadata:
  author: SkillEvaluator Maintainers <maintainers@example.com>
---

# Calculator

Evaluate math expressions and perform unit conversions from the command line.

## Purpose

Provide a safe, sandboxed calculator for arithmetic expressions and common
unit conversions without relying on `eval()` or external services.

## Agent Instructions

1. Read this SKILL.md to understand capabilities.
2. Run `scripts/calc.py` with the user's expression or conversion.
3. Return the computed result to the user.

## Examples

### Usage

```bash
# Arithmetic expressions
python scripts/calc.py "2 + 3 * 4"
python scripts/calc.py "(100 - 25) / 3"
python scripts/calc.py "2 ** 10"

# Percentage calculations
python scripts/calc.py "15% of 200"

# Unit conversions
python scripts/calc.py "100 celsius to fahrenheit"
python scripts/calc.py "5 miles to km"
python scripts/calc.py "10 kg to lbs"
```

### Output

A single line with the result, e.g.:
```
Result: 14
```

For conversions:
```
100 celsius = 212.0 fahrenheit
```

## Limitations

- No symbolic algebra (no variables, no equations).
- Only supports basic arithmetic operators: `+`, `-`, `*`, `/`, `**`, `%`, parentheses.
- Unit conversions are limited to: celsius/fahrenheit, miles/km, kg/lbs, meters/feet.
- Arithmetic results are limited to 1000 decimal digits for whole-number math, and to the floating-point range (about 1.8e308) when a division or a decimal number is involved; larger, infinite, or non-real arithmetic results return an error. These limits apply to intermediate values as well as the final result, so an expression with a small final value can still be rejected: `10**1000 - 10**1000` returns `Error: result is too large` because each power has 1001 digits.
- Conversions and percentages work in floating point: a number or result beyond about 1.8e308 returns an error.
- An arithmetic or percentage result that is not a whole number prints up to 15 significant digits when it is below 1e15: `100 / 3` gives `Result: 33.3333333333333`. From 1e15 up, an arithmetic result prints in full, so the units are not lost: `5000000000000123.5 - 1e15` gives `Result: 4000000000000123.5`. Conversion results print 4.
- A decimal result of 1e16 or more prints every digit only when it is exact (`2**64 / 2` gives `Result: 9223372036854775808`). It prints in exponent form, with at most 17 significant digits, when a decimal number or a division rounded it: `1e23` gives `Result: 1e+23` and `12345678901234567890 / 10` gives `Result: 1.2345678901234568e+18`. It also prints in exponent form, even when exact, when the expression uses a fractional power or is too long or too large to check exactly: `4**0.5 * 1e20` gives `Result: 2e+20`.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Invalid expression` | Check for unsupported operators or variables |
| `Unknown conversion` | Use supported units: celsius, fahrenheit, miles, km, kg, lbs, meters, feet |
