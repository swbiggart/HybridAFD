# SPDX-License-Identifier: Apache-2.0
"""Terminal reader interface for the shared quality-run event contract."""

import math
from functools import lru_cache

from packages.eval_contracts import EVAL_PROGRESS_SCHEMA
from packages.eval_contracts.progress import require
from packages.fabrictune.src.fabrictune.evalstats import exact_binomial_two_sided, holm_adjust, paired_binary_ci95
from packages.eval_contracts.progress import EVENTS, MAX_BYTES, parse_event, validate

__all__ = ["EVAL_PROGRESS_SCHEMA", "EVENTS", "MAX_BYTES", "parse_event", "validate"]


def verify_probability(left, right, probability):
    """Limit arithmetic on untrusted local files before rebuilding the exact tail."""
    require(left + right <= 65536, "oversized discordance panel")
    expected = exact_binomial_two_sided(left, right)
    require(math.isclose(probability, expected, rel_tol=1e-12), "incorrect paired probability")


_paired_interval = lru_cache(maxsize=256)(paired_binary_ci95)


def verify_interval(left, right, n, reported):
    """Recompute the declared paired interval before using it to support a claim."""
    require(0 < n <= 65536 and left + right <= n, "invalid paired sample count")
    expected = _paired_interval(left, right, n)
    require(isinstance(reported, list) and len(reported) == 2
            and all(type(a) in (int, float) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
                    and (a > 0) == (b > 0) and (a < 0) == (b < 0)
                    for a, b in zip(reported, expected)), "incorrect paired interval")
    return expected


def verify_adjustment(rows, family_size):
    """Check the original family, including slots retained for untested hypotheses."""
    require(len(rows) <= family_size <= 1000000, "invalid comparison count")
    probabilities = [raw for raw, _ in rows] + [1.] * (family_size - len(rows))
    for (_, reported), expected in zip(rows, holm_adjust(probabilities)):
        require(math.isclose(reported, expected, rel_tol=1e-12) and (reported < .05) == (expected < .05),
                "incorrect family adjustment")


def verify_direction(delta, bounds, verdict, adjusted, conclusion="inconclusive"):
    """A signed binary-score claim needs a matching effect and a directional interval."""
    if bounds is not None and delta is not None:
        require(bounds[0] - 1e-6 <= delta <= bounds[1] + 1e-6, "effect outside interval")
    if verdict == "clears_holm":
        require(adjusted is not None and adjusted < .05 and bounds is not None and delta is not None
                and ((delta > 0 and bounds[0] > 0) or (delta < 0 and bounds[1] < 0)), "unsupported direction")
    if conclusion != "inconclusive":
        require(verdict == "clears_holm" and (conclusion in ("higher", "improvement")) == (delta > 0),
                "contradictory conclusion")
