"""Statistics of the evaluation protocol (section 3; FR-EVA-02, FR-EVA-03).

Everything here is a bootstrap: the scenarios (or the training runs) are
resampled with replacement many times, the figure is recomputed each time,
and the spread of the results says how far the figure could have been
otherwise. No distribution is assumed.

The interquartile mean and its stratified bootstrap follow Agarwal and
co-authors, "Deep Reinforcement Learning at the Edge of the Statistical
Precipice" (2021); they are implemented here, with no dependency on the
archived ``rliable`` library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Estimate:
    """A figure with its confidence interval."""

    value: float
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return {"value": self.value, "low": self.low, "high": self.high}


def _resamples(n: int, n_resamples: int, seed: int) -> FloatArray:
    """How often each of ``n`` observations is drawn in each resample (resamples x n)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples).astype(np.float64)


def bootstrap_mean(
    values: FloatArray, *, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> Estimate:
    """Mean of one value per scenario, with a bootstrap interval over the scenarios."""
    values = np.asarray(values, dtype=np.float64)
    counts = _resamples(values.size, n_resamples, seed)
    means = counts @ values / values.size
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return Estimate(float(values.mean()), float(low), float(high))


def bootstrap_ratio(
    numerator: FloatArray,
    denominator: FloatArray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Estimate:
    """A ratio of two totals per scenario (a fill rate: units sold over units demanded)."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    counts = _resamples(numerator.size, n_resamples, seed)
    below = counts @ denominator
    ratios = np.divide(counts @ numerator, below, out=np.ones_like(below), where=below > 0)
    total = float(denominator.sum())
    value = float(numerator.sum()) / total if total > 0 else 1.0
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(ratios, [tail, 1.0 - tail])
    return Estimate(value, float(low), float(high))


def interquartile_mean(scores: npt.ArrayLike) -> float:
    """Mean of the middle half of the scores: robust to one lucky or unlucky run."""
    ordered = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = ordered.size
    if n == 0:
        return float("nan")
    # Weights of a 25% trimmed mean, with fractional weight at the two cut points.
    low, high = 0.25 * n, 0.75 * n
    edges = np.arange(n + 1)
    weight = np.clip(np.minimum(edges[1:], high) - np.maximum(edges[:-1], low), 0.0, 1.0)
    return float(ordered @ weight / weight.sum())


def stratified_bootstrap_iqm(
    scores: FloatArray, *, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> Estimate:
    """Interquartile mean over runs and tasks, with an interval over the runs.

    ``scores[run, task]`` is the score of one training run on one task (here:
    one item). Runs are resampled with replacement separately within each
    task, which is what "stratified" means.
    """
    scores = np.asarray(scores, dtype=np.float64)
    runs, tasks = scores.shape
    rng = np.random.default_rng(seed)
    column = np.arange(tasks)
    values = np.empty(n_resamples)
    for index in range(n_resamples):
        picks = rng.integers(0, runs, size=(runs, tasks))
        values[index] = interquartile_mean(scores[picks, column])
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return Estimate(interquartile_mean(scores), float(low), float(high))
