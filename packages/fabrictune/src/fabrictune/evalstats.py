# SPDX-License-Identifier: Apache-2.0
"""Data-free paired comparisons and tradeoffs. Rates are fractions except where marked pp."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from random import Random
from statistics import NormalDist
from typing import Any


def _count(n: int) -> int:
    if type(n) is not int or n < 0:
        raise ValueError("expected a non-negative integer count")
    return n


def _real(x: float) -> float:
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def _prob(p: float) -> float:
    x = _real(p)
    if not 0 <= x <= 1:
        raise ValueError("probability outside [0, 1]")
    return x


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Marginal score interval. Comparing its endpoints across paired samples is invalid."""
    if _count(successes) > _count(total) or _real(z) <= 0:
        raise ValueError("invalid score or critical value")
    if total == 0:
        return None
    scale = total + z * z
    center = (successes + z * z / 2) / scale
    radius = z * math.sqrt(successes * (total - successes) / total + z * z / 4) / scale
    return (0.0 if successes == 0 else center - radius, 1.0 if successes == total else center + radius)


def exact_binomial_two_sided(a: int, b: int) -> float:
    """Two-sided sign or exact McNemar test. Counts omit ties. Round only for display."""
    n = _count(a) + _count(b)
    if abs(a - b) <= 1:
        return 1.0
    # Accumulate the shorter tail in integer arithmetic, including for n > 1024.
    subtotal = term = 1
    for i in range(1, min(a, b) + 1):
        term = term * (n - i + 1) // i
        subtotal += term
    return subtotal / (1 << (n - 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return step-down adjusted probabilities for one entire planned family, in input order."""
    values = [_prob(p) for p in p_values]
    adjusted = [0.0] * len(values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1.0, values[index] * (len(values) - rank)))
        adjusted[index] = previous
    return adjusted


def kish_effective_n(weights: Sequence[float]) -> float:
    """Effective sample size when clusters contribute unequal amounts of information."""
    sizes = [_real(w) for w in weights]
    if any(w < 0 for w in sizes):
        raise ValueError("negative weight")
    scale = max(sizes, default=0.0)
    if scale == 0:
        return 0.0
    normalized = [w / scale for w in sizes]
    return math.fsum(normalized) ** 2 / math.fsum(w * w for w in normalized)


def clustered_bootstrap_ci(
    cluster_sums: Sequence[tuple[float, int]], *, n_boot: int = 2000,
    seed: int = 20261210, alpha: float = 0.05,
) -> dict[str, float | None]:
    """Resample complete clusters with replacement, returning a percentile interval for the ratio of sums.

    For a paired effect, supply the sum of within-item differences and the paired item count
    per cluster. A zero count carries no observations. A single cluster gives a point only.
    """
    if not 0 < _prob(alpha) < 1 or type(seed) is not int:
        raise ValueError("invalid confidence level or seed")
    _count(n_boot)
    samples = []
    for value, size in cluster_sums:
        value = _real(value)
        if _count(size):
            samples.append((value, size))
        elif value:
            raise ValueError("nonzero sum of zero observations")

    def estimate(pairs):
        return math.fsum(v for v, _ in pairs) / sum(n for _, n in pairs)

    out = dict(mean=estimate(samples) if samples else None, ci_lo=None, ci_hi=None,
               effective_clusters=kish_effective_n([n for _, n in samples]))
    if len(samples) <= 1 or n_boot == 0:
        return out
    if n_boot == 1:
        raise ValueError("at least two draws required")
    rng = Random(seed)
    estimates = sorted(estimate([rng.choice(samples) for _ in samples]) for _ in range(n_boot))

    def quantile(p):
        pos = (n_boot - 1) * p
        lo = int(pos)
        return estimates[lo] + (pos - lo) * (estimates[math.ceil(pos)] - estimates[lo])

    out.update(ci_lo=quantile(alpha / 2), ci_hi=quantile(1 - alpha / 2))
    return out


def _upper(k: int, n: int) -> float:
    """Clopper-Pearson upper endpoint with a .0125 upper tail, solved by CDF inversion."""
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(.0125) / n)
    lo, hi = k / n, 1.0
    log_choose = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    for _ in range(60):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        # k is on the left of the mode, so terms monotonically decrease towards zero.
        term = math.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))
        mass = term
        for j in range(k, 0, -1):
            term *= j * (1 - p) / ((n + 1 - j) * p)
            if mass + term == mass:
                break
            mass += term
        if mass > .0125:
            lo = p
        else:
            hi = p
    return hi


def paired_binary_ci95(base_only: int, candidate_only: int, total: int) -> tuple[float, float] | None:
    """Conservative individual 95% interval for candidate minus base in percentage points.

    The denominator includes ties. Bound both discordance probabilities by central 97.5%
    exact binomial intervals, then subtract opposite endpoints. The union bound covers
    both simultaneously, even when no outcome changes. Multiplicity across comparisons
    needs a separate policy.
    """
    if _count(base_only) + _count(candidate_only) > _count(total):
        raise ValueError("more discordances than pairs")
    if not total:
        return None
    low = 1 - _upper(total - candidate_only, total) - _upper(base_only, total)
    high = _upper(candidate_only, total) - (1 - _upper(total - base_only, total))
    return (100 * low, 100 * high)


def paired_mde(n: int, discordance: float, *, alpha: float = .05, power: float = .8,
               comparisons: int = 1) -> float | None:
    """Approximate two-sided minimum detectable effect in pp under assumed discordance.

    Uses Bonferroni planning and the normal approximation to a paired binary difference.
    A requested effect cannot exceed the assumed discordant fraction.
    """
    if not _count(comparisons) or not 0 < _prob(alpha) < 1 or not 0.5 <= _prob(power) < 1:
        raise ValueError("invalid power assumptions")
    d = _prob(discordance)
    if not _count(n) or not d:
        return None
    critical = -NormalDist().inv_cdf(alpha / (2 * comparisons)) * math.sqrt(d)
    z_power = NormalDist().inv_cdf(power)

    def reachable(effect):
        return effect * math.sqrt(n) >= critical + z_power * math.sqrt(d - effect * effect)

    if not reachable(d):
        return None
    left, right = 0.0, d
    for _ in range(55):
        mid = (left + right) / 2
        if reachable(mid):
            right = mid
        else:
            left = mid
    return 100 * right


def coarsened_kl_lower_bound(reference: Mapping[str, float], candidate: Mapping[str, float]) -> float:
    """KL in nats on common observed masses and one shared complement, without imputing unseen labels."""
    for masses in (reference, candidate):
        if math.fsum(_prob(v) for v in masses.values()) > 1 + 1e-10:
            raise ValueError("observed mass exceeds one")
    support = sorted(reference.keys() & candidate.keys())

    def bins(masses):
        known = [masses[k] for k in support]
        rest = 1 - math.fsum(known)
        # Normalizing an observed distribution can leave a one-ulp residual.
        # Only snap a full support. Never erase a nonshared label's probability.
        if len(known) == len(masses) and abs(rest) <= 2 * math.ulp(1.0):
            rest = 0.0
        return [*known, max(0.0, rest)]

    terms = []
    for a, b in zip(bins(reference), bins(candidate)):
        if a > 0:
            if b == 0:
                return math.inf
            terms.append(a * (math.log(a) - math.log(b)))
    return max(0.0, math.fsum(terms))


def frontier_2d(points: Sequence[Mapping[str, Any]], *, minimize: str, maximize: str) -> list[dict[str, Any]]:
    """Find nondominated points with the smallest stable ID representing every exact tie."""
    rows = []
    seen = set()
    if minimize == maximize:
        raise ValueError("expected distinct axes")
    for p in points:
        key = p.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("expected unique nonempty string IDs")
        seen.add(key)
        rows.append((_real(p.get(minimize)), -_real(p.get(maximize)), key, p))
    result = []
    best = math.inf
    for _, score, _, point in sorted(rows):
        if score < best:
            result.append(dict(point))
            best = score
    return result
