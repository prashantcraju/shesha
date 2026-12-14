"""
Duplicate-free subsampling for data intervals.

An observation bootstrap draws rows with replacement, so every resample
repeats observations. Repeated rows act as zero-distance or self-similar
pairs and leave fewer distinct observations, which inflates similarity-type
metrics (CKA, Procrustes, RDM correlations) and shifts percentile intervals
upward.

The intervals here use half-samples drawn without replacement (the
delete-d jackknife with d = n/2). Spread is rescaled by ``sqrt(m / (n - m))``
(Shao & Wu, 1989) and reflected around the full-data estimate, which also
removes finite-sample bias of order 1/n from the interval.
"""

import time
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from ._result import StabilityResult, percentile_interval, result_metadata
from ._utils import report_progress
from ._validate import as_resample_array, validate_bool, validate_ci, validate_positive_int

RESAMPLE_SCHEMES = ("paired", "independent")
HALF = 0.5
INTERVAL_METHOD = "half-sample reflected interval (delete-d jackknife, d = n/2)"
UNBOUNDED = (-np.inf, np.inf)


def validate_resample(resample: str) -> None:
    if resample not in RESAMPLE_SCHEMES:
        allowed = ", ".join(repr(item) for item in RESAMPLE_SCHEMES)
        raise ValueError(f"Unknown resample scheme: {resample!r}. Use one of: {allowed}")


def _row_groups(n_rows: int, strata: Optional[np.ndarray]) -> list:
    if strata is None:
        return [np.arange(n_rows)]
    return [np.flatnonzero(strata == label) for label in np.unique(strata)]


def subsample_size(
    n_rows: Sequence[int], fraction: float, resample: str, strata: Optional[np.ndarray] = None
) -> Tuple[int, int]:
    """Total ``(m, n)``: subsample size and sample size across resampled groups."""
    if resample == "paired":
        groups = [group.size for group in _row_groups(n_rows[0], strata)]
    else:
        groups = list(n_rows)
    return sum(int(size * fraction) for size in groups), sum(groups)


def draw_subsample(
    rng: np.random.Generator,
    n_rows: Sequence[int],
    fraction: float,
    resample: str,
    strata: Optional[np.ndarray] = None,
) -> list:
    """
    Row indices, without replacement, for each input array.

    ``paired`` applies one index set to every array (optionally stratified by
    ``strata``); ``independent`` draws a separate index set per array.
    """
    if resample == "paired":
        groups = _row_groups(n_rows[0], strata)
        rows = np.sort(
            np.concatenate(
                [rng.choice(group, int(group.size * fraction), replace=False) for group in groups]
            )
        )
        return [rows] * len(n_rows)
    return [np.sort(rng.choice(n, int(n * fraction), replace=False)) for n in n_rows]


def subsample_scores(
    func: Callable,
    arrays: Sequence[np.ndarray],
    kwargs: dict,
    fraction: float,
    n_resamples: int,
    rng: np.random.Generator,
    resample: str = "paired",
    strata: Optional[np.ndarray] = None,
    skip_value_errors: bool = False,
    verbose: bool = False,
    progress_label: str = "bootstrap",
) -> list:
    """Finite values of ``func`` on ``n_resamples`` subsamples of ``arrays``."""
    n_rows = [array.shape[0] for array in arrays]
    start = time.perf_counter()
    scores = []
    for step in range(1, n_resamples + 1):
        rows = draw_subsample(rng, n_rows, fraction, resample, strata)
        try:
            score = float(func(*(a[r] for a, r in zip(arrays, rows)), **kwargs))
        except ValueError:
            if not skip_value_errors:
                raise
            report_progress(step, n_resamples, start, label=progress_label, verbose=verbose)
            continue
        if np.isfinite(score):
            scores.append(score)
        report_progress(step, n_resamples, start, label=progress_label, verbose=verbose)
    return scores


def jackknife_scale(m: int, n: int) -> float:
    """Factor mapping the spread of size-``m`` subsample estimates to size ``n``."""
    return float(np.sqrt(m / (n - m)))


def reflected_interval(
    estimate: float, scores, ci: float, scale: float, bounds: Tuple[float, float] = UNBOUNDED
) -> Tuple[float, float]:
    """``estimate - scale * (q - estimate)`` at the upper and lower quantiles."""
    if len(scores) == 0 or not np.isfinite(estimate):
        return np.nan, np.nan
    q_low, q_high = percentile_interval(scores, ci)
    low = estimate - scale * (q_high - estimate)
    high = estimate - scale * (q_low - estimate)
    return float(np.clip(low, *bounds)), float(np.clip(high, *bounds))


def outer_rng(seed: Optional[int]) -> np.random.Generator:
    """Resampling stream independent of the metric's own use of ``seed``."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])


def data_interval_result(
    func: Callable,
    estimator: str,
    args: tuple,
    kwargs: dict,
    n_bootstrap_ci: Optional[int],
    ci: float,
    *,
    resample: str = "paired",
    strata_arg: Optional[int] = None,
    bounds: Tuple[float, float] = UNBOUNDED,
    skip_value_errors: bool = False,
    monte_carlo_se: float = 0.0,
    verbose: bool = False,
) -> StabilityResult:
    """
    Structured result for a metric with a float return.

    ``func(*args, **kwargs)`` gives the full-data estimate. When
    ``n_bootstrap_ci`` is set, the data interval comes from that many
    half-samples drawn without replacement (rows of all ``args`` together for
    ``resample='paired'``, stratified by ``args[strata_arg]`` when given; each
    population separately for ``'independent'``). ``monte_carlo_se`` is 0.0
    for deterministic metrics and NaN when internal random subsampling makes
    it unestimated.
    """
    validate_positive_int(n_bootstrap_ci, "n_bootstrap_ci", allow_none=True)
    validate_ci(ci)
    validate_bool(verbose, "verbose")
    estimate = float(func(*args, **kwargs))
    arrays = [as_resample_array(arg) for arg in args]
    strata = arrays[strata_arg] if strata_arg is not None else None
    m, n = subsample_size([a.shape[0] for a in arrays], HALF, resample, strata)

    scores = []
    if n_bootstrap_ci is not None and np.isfinite(estimate) and 0 < m < n:
        scores = subsample_scores(
            func,
            arrays,
            kwargs,
            HALF,
            n_bootstrap_ci,
            outer_rng(kwargs.get("seed")),
            resample,
            strata,
            skip_value_errors,
            verbose=verbose,
            progress_label="bootstrap",
        )
    ci_low, ci_high = reflected_interval(estimate, scores, ci, jackknife_scale(m, n), bounds)
    notes = ()
    if n_bootstrap_ci is not None and len(scores) < n_bootstrap_ci:
        notes = (
            f"{n_bootstrap_ci - len(scores)} of {n_bootstrap_ci} half-sample resamples "
            "were unestimable and skipped.",
        )
    unit = "observations (paired rows" if resample == "paired" else "each population (independent"
    if strata is not None:
        unit += ", stratified by label"
    metadata = result_metadata(
        estimator,
        input_shapes=[list(a.shape) for a in arrays],
        bootstrap_unit=unit + "; half-samples without replacement)",
        interval_method=INTERVAL_METHOD,
        subsample_size=m,
        **kwargs,
    )
    return StabilityResult(
        estimate=estimate,
        data_ci_low=ci_low,
        data_ci_high=ci_high,
        ci_level=ci if n_bootstrap_ci is not None else None,
        monte_carlo_se=monte_carlo_se,
        n_bootstraps=len(scores),
        warnings=notes,
        metadata=metadata,
    )
