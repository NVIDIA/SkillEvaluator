# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Student's t distribution helpers, standard library only.

The advisory power plan needs quantiles of Student's t, which the standard
library does not provide. They are computed here from the regularized
incomplete beta function with ``math.lgamma`` and a modified Lentz continued
fraction, then inverted by bisection. Keeping the math in its own small module
avoids growing the statistics module and adds no dependency.
"""

from __future__ import annotations

import math

_TINY = 1e-300
_BISECTION_TOLERANCE = 1e-9
_MAX_ITERATIONS = 300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (modified Lentz)."""
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    fraction = d
    for m in range(1, _MAX_ITERATIONS):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + numerator / c
            c = c if abs(c) > _TINY else _TINY
            fraction *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return fraction


def _regularized_beta(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def _t_cdf(value: float, degrees_of_freedom: int) -> float:
    """Student's t cumulative distribution ``P(T <= value)``.

    For non-negative ``value`` this is ``1 - 0.5 * I_{nu/(nu + t^2)}(nu/2, 1/2)``;
    the distribution is symmetric, so a negative argument returns the mirror tail.
    """
    df = float(degrees_of_freedom)
    tail = 0.5 * _regularized_beta(df / 2.0, 0.5, df / (df + value * value))
    return 1.0 - tail if value >= 0.0 else tail


def _t_ppf(probability: float, degrees_of_freedom: int) -> float:
    """Quantile of Student's t for *probability*, by bisection to 1e-9."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be between 0 and 1")
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -_t_ppf(1.0 - probability, degrees_of_freedom)

    low = 0.0
    high = 1.0
    while _t_cdf(high, degrees_of_freedom) < probability:
        high *= 2.0
    while high - low > _BISECTION_TOLERANCE:
        middle = (low + high) / 2.0
        if _t_cdf(middle, degrees_of_freedom) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0
