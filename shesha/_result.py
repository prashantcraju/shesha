"""
Structured estimator results.

``StabilityResult`` separates the full-data point estimate from dataset
(observation-resampling) uncertainty and from Monte Carlo variability across
random partitions, and records the configuration needed to reconstruct a
result.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

RETURN_TYPES = ("float", "result")


@dataclass(frozen=True)
class StabilityResult:
    """
    Structured result returned when ``return_type="result"``.

    Attributes
    ----------
    estimate : float
        Point estimate computed on the full (possibly subsampled) input. This
        is never the mean of bootstrap replicates.
    data_ci_low, data_ci_high : float
        Data-uncertainty interval over observations. RDM-based estimators use
        an observation bootstrap that drops pairs referring to the same
        observation twice; other metrics use half-samples drawn without
        replacement (``metadata['interval_method']``). ``NaN`` when no
        interval was requested.
    ci_level : float or None
        Confidence level of the data interval.
    partition_sd : float
        Standard deviation of per-split scores across random feature
        partitions (feature-coordinate variability). It does not shrink with
        more splits. ``NaN`` for estimators without random partitions.
    monte_carlo_se : float
        Monte Carlo standard error of ``estimate`` from the finite number of
        partitions (``partition_sd / sqrt(n_valid_splits)``). It shrinks with
        more splits. ``0.0`` for deterministic estimators; NaN when an
        estimator's internal random subsampling is not summarized.
    n_valid_splits : int or None
        Number of partitions that produced a finite score. ``None`` when the
        estimator has no partitions.
    n_bootstraps : int
        Number of resamples (bootstrap or half-sample) that produced a finite
        score.
    component_scores : tuple of float
        Per-split scores (``feature_split``) or per-anchor scores
        (``anchor_profile_stability``).
    warnings : tuple of str
        Estimability warnings, for example skipped partitions or resamples.
    metadata : dict
        Estimator name, configuration, input shape, seed, and package version.
    """

    estimate: float
    data_ci_low: float = np.nan
    data_ci_high: float = np.nan
    ci_level: Optional[float] = None
    partition_sd: float = np.nan
    monte_carlo_se: float = np.nan
    n_valid_splits: Optional[int] = None
    n_bootstraps: int = 0
    component_scores: Tuple[float, ...] = ()
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        # NaN marks "not applicable" here, so identical results must compare
        # equal; Python 3.13 dataclass equality no longer does that.
        if other.__class__ is not self.__class__:
            return NotImplemented
        return all(
            _same_value(getattr(self, name), getattr(other, name))
            for name in self.__dataclass_fields__
        )

    def __float__(self) -> float:
        return float(self.estimate)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary (tuples become lists)."""
        data = asdict(self)
        data["component_scores"] = list(self.component_scores)
        data["warnings"] = list(self.warnings)
        return data


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            type(a) is type(b) and len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def validate_return_type(return_type: str) -> None:
    if return_type not in RETURN_TYPES:
        allowed = ", ".join(repr(item) for item in RETURN_TYPES)
        raise ValueError(f"Unknown return_type: {return_type!r}. Use one of: {allowed}")


def percentile_interval(scores, ci: float) -> Tuple[float, float]:
    """Percentile interval of finite bootstrap scores, or ``(nan, nan)``."""
    if len(scores) == 0:
        return np.nan, np.nan
    alpha = 1.0 - ci
    return (
        float(np.percentile(scores, 100 * alpha / 2)),
        float(np.percentile(scores, 100 * (1 - alpha / 2))),
    )


def bootstrap_summary(
    scores, n_requested: Optional[int], ci: float
) -> Tuple[float, float, Optional[float], Tuple[str, ...]]:
    """Return ``(ci_low, ci_high, ci_level, warnings)`` for bootstrap scores."""
    if not n_requested:
        return np.nan, np.nan, None, ()
    low, high = percentile_interval(scores, ci)
    skipped = n_requested - len(scores)
    notes = ()
    if skipped:
        notes = (f"{skipped} of {n_requested} bootstrap resamples were unestimable and skipped.",)
    return low, high, ci, notes


def result_metadata(estimator: str, **config) -> Dict[str, Any]:
    from . import __version__

    metadata = {"estimator": estimator, "package_version": __version__}
    metadata.update(config)
    return metadata
