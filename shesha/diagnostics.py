"""
Sampling-calibration diagnostics.

:func:`subsample_convergence` is an M/N diagnostic: it re-evaluates a metric
on subsamples of size ``m`` drawn without replacement from the ``n``
observations and checks whether the estimate and its implied standard error
have stabilized in sample size. It separates three error sources:

- **data uncertainty**: sampling variability of the estimate over
  observations (the implied full-sample standard error);
- **finite-sample bias**: systematic drift of the estimate with sample size,
  which resampling intervals only partly remove;
- **split Monte Carlo error**: error from a finite number of random feature
  partitions (``StabilityResult.monte_carlo_se``), compared with the data
  standard error.
"""

import inspect
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from ._resample import (
    jackknife_scale,
    outer_rng,
    subsample_scores,
    subsample_size,
    validate_resample,
)
from ._result import _same_value, result_metadata
from ._validate import as_label_array, as_resample_array, validate_bool, validate_positive_int

__all__ = ["subsample_convergence", "SubsampleDiagnostic"]

DEFAULT_FRACTIONS = (0.25, 0.5, 0.75)
BIAS_TOLERANCE = 0.5
SE_RATIO_TOLERANCE = 1.5
MC_TOLERANCE = 0.25
SLOW_RATE = 0.75
MIN_SPLITS = 10
RATE_GRID = np.round(np.arange(0.1, 3.0001, 0.01), 2)


@dataclass(frozen=True, eq=False)
class SubsampleDiagnostic:
    """
    Result of :func:`subsample_convergence`.

    Per-fraction fields are tuples aligned with ``fractions``.

    Attributes
    ----------
    estimate : float
        Full-data estimate.
    n_samples : int
        Total number of observations ``n`` across resampled inputs.
    fractions : tuple of float
        Subsample fractions ``m / n``.
    subsample_sizes : tuple of int
        Total subsample size ``m`` for each fraction.
    means, sds : tuple of float
        Mean and standard deviation of subsample estimates.
    implied_ses : tuple of float
        Full-sample standard error implied by each fraction,
        ``sd * sqrt(m / (n - m))``. Roughly constant across fractions when the
        estimator is regular (standard error proportional to 1/sqrt(n)).
    mean_mc_ses : tuple of float
        Monte Carlo standard error of each mean from the finite number of
        resamples.
    n_valid : tuple of int
        Resamples that produced a finite estimate.
    standard_error : float
        Data standard error of ``estimate``, implied by the fraction closest
        to 0.5 (the half-sample used by ``StabilityResult`` intervals).
    first_order_bias : float
        Estimated finite-sample bias of ``estimate`` assuming bias of order
        1/n: ``(mean_f - estimate) * f / (1 - f)`` at the same fraction.
    bias_to_se : float
        ``first_order_bias / standard_error``.
    bias_rate : float
        Estimated exponent ``g`` in ``bias ~ n**-g`` from all fractions. NaN
        when the drift is within Monte Carlo noise or fewer than two
        fractions are given.
    se_ratio : float
        Largest over smallest implied standard error across fractions.
    monte_carlo_se : float
        Split Monte Carlo error of ``estimate`` when ``func`` returns a
        :class:`~shesha.StabilityResult`; otherwise NaN.
    mc_to_se : float
        ``monte_carlo_se / standard_error``.
    converged : bool
        True when no calibration check failed.
    warnings : tuple of str
        One message per failed check or skipped resample.
    metadata : dict
        Metric name, resampling configuration, seed and package version.
    """

    estimate: float
    n_samples: int
    fractions: Tuple[float, ...]
    subsample_sizes: Tuple[int, ...]
    means: Tuple[float, ...]
    sds: Tuple[float, ...]
    implied_ses: Tuple[float, ...]
    mean_mc_ses: Tuple[float, ...]
    n_valid: Tuple[int, ...]
    standard_error: float
    first_order_bias: float
    bias_to_se: float
    bias_rate: float
    se_ratio: float
    monte_carlo_se: float
    mc_to_se: float
    converged: bool
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _same_value(asdict(self), asdict(other))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary (tuples become lists)."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


def subsample_convergence(
    func: Callable,
    *arrays,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    n_resamples: int = 100,
    resample: str = "paired",
    stratify=None,
    resample_seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> SubsampleDiagnostic:
    """
    M/N convergence diagnostic for sampling calibration.

    Evaluates ``func(*arrays, **kwargs)`` on the full data and on
    ``n_resamples`` subsamples of size ``m = fraction * n`` drawn without
    replacement for each fraction. The diagnostic checks:

    1. **Finite-sample bias.** How far the estimate moves between ``m = n/2``
       and ``n``, in units of the data standard error. Above 0.5 SE, an
       interval that ignores bias covers less than about 92% at a nominal
       95%.
    2. **Bias decay rate.** Half-sample intervals in
       :class:`~shesha.StabilityResult` remove bias of order ``1/n``. Bias
       that decays more slowly (rate below 0.75) is only partly removed.
    3. **Standard-error scaling.** Implied full-sample standard errors
       should agree across fractions. A ratio above 1.5 means
       ``1/sqrt(n)`` scaling fails (for example near a boundary or at a
       degenerate value), so no resampling interval is reliable.
    4. **Split Monte Carlo error.** When ``func`` accepts
       ``return_type='result'``, its ``monte_carlo_se`` should be below 25%
       of the data standard error. Otherwise, increase ``n_splits`` or set
       ``target_mc_se``. Fewer than 10 valid splits also fails, because the
       Monte Carlo error is then estimated from too few partitions.

    Parameters
    ----------
    func : callable
        Metric that returns a float, for example ``shesha.sim.cka`` or
        ``shesha.feature_split``.
    *arrays : array-like or pandas.DataFrame
        Positional inputs of ``func``; rows are observations.
    fractions : sequence of float, default=(0.25, 0.5, 0.75)
        Subsample fractions ``m / n`` in (0, 1).
    n_resamples : int, default=100
        Subsamples per fraction (at least 2).
    resample : {'paired', 'independent'}, default='paired'
        ``'paired'`` uses the same rows for every array (``X, Y`` or
        ``X, y``); ``'independent'`` subsamples each array separately (control
        and perturbed populations).
    stratify : array-like, optional
        Labels for stratified paired subsamples, typically ``y``.
    resample_seed : int, optional
        Seed for drawing subsamples. Defaults to ``kwargs['seed']``.
    verbose : bool, default=False
        If True, print periodic progress updates for each subsample fraction.
    **kwargs
        Passed to ``func`` unchanged on every call.

    Returns
    -------
    SubsampleDiagnostic

    Examples
    --------
    >>> from shesha.sim import cka_linear, procrustes_similarity
    >>> diag = subsample_convergence(cka_linear, X, Y, resample_seed=0)
    >>> diag.standard_error, diag.bias_to_se, diag.converged
    >>> subsample_convergence(shesha.variance_ratio, X, y, stratify=y).warnings
    >>> subsample_convergence(shesha.feature_split, X, seed=0, n_splits=30).mc_to_se
    """
    if kwargs.get("n_bootstrap_ci") is not None:
        raise ValueError("subsample_convergence evaluates point estimates; omit n_bootstrap_ci")
    fractions = _validate_fractions(fractions)
    validate_positive_int(n_resamples, "n_resamples", minimum=2)
    validate_resample(resample)
    validate_bool(verbose, "verbose")
    arrays, strata = _prepare_arrays(arrays, resample, stratify)

    estimate, monte_carlo_se, n_splits = _full_estimate(func, arrays, kwargs)
    seed = resample_seed if resample_seed is not None else kwargs.get("seed")
    rng = outer_rng(seed)
    n_rows = [a.shape[0] for a in arrays]
    rows = [
        _fraction_summary(func, arrays, kwargs, f, n_resamples, rng, resample, strata, verbose)
        for f in fractions
    ]
    sizes, means, sds, ses, mc_ses, valid = (tuple(column) for column in zip(*rows))
    n_samples = subsample_size(n_rows, 1.0, resample, strata)[1]

    half = int(np.argmin([abs(f - 0.5) for f in fractions]))
    f_half = fractions[half]
    standard_error = ses[half]
    drift = means[half] - estimate
    first_order_bias = drift * f_half / (1.0 - f_half)
    bias_to_se = _ratio(first_order_bias, standard_error)
    significant = bool(abs(drift) > 2.0 * mc_ses[half])
    bias_rate = _bias_rate(sizes, means, n_samples, estimate) if significant else np.nan
    finite_ses = [se for se in ses if np.isfinite(se) and se > 0]
    se_ratio = max(finite_ses) / min(finite_ses) if len(finite_ses) >= 2 else np.nan
    mc_to_se = _ratio(monte_carlo_se, standard_error)

    checks = _calibration_checks(
        first_order_bias, bias_to_se, significant, bias_rate, se_ratio, monte_carlo_se, mc_to_se
    )
    if n_splits is not None and n_splits < MIN_SPLITS:
        checks += (
            f"Only {n_splits} valid splits; the split Monte Carlo error is itself unreliable "
            f"below {MIN_SPLITS} splits.",
        )
    if not np.isfinite(estimate) or not np.isfinite(standard_error):
        checks += ("The estimate or its standard error is undefined; calibration is unknown.",)
    skipped = tuple(
        f"{n_resamples - count} of {n_resamples} subsamples at fraction {f:g} were "
        "unestimable and skipped."
        for f, count in zip(fractions, valid)
        if count < n_resamples
    )
    metadata = result_metadata(
        "subsample_convergence",
        metric=getattr(func, "__name__", repr(func)),
        resample=resample,
        stratified=strata is not None,
        n_resamples=n_resamples,
        resample_seed=seed,
        input_shapes=[list(a.shape) for a in arrays],
        metric_kwargs={key: value for key, value in kwargs.items() if _is_plain(value)},
    )
    return SubsampleDiagnostic(
        estimate=estimate,
        n_samples=n_samples,
        fractions=fractions,
        subsample_sizes=sizes,
        means=means,
        sds=sds,
        implied_ses=ses,
        mean_mc_ses=mc_ses,
        n_valid=valid,
        standard_error=standard_error,
        first_order_bias=float(first_order_bias),
        bias_to_se=bias_to_se,
        bias_rate=bias_rate,
        se_ratio=float(se_ratio),
        monte_carlo_se=monte_carlo_se,
        mc_to_se=mc_to_se,
        converged=not checks,
        warnings=checks + skipped,
        metadata=metadata,
    )


def _validate_fractions(fractions) -> Tuple[float, ...]:
    values = sorted({float(f) for f in np.atleast_1d(fractions)})
    if not values or values[0] <= 0.0 or values[-1] >= 1.0:
        raise ValueError(f"fractions must be non-empty and in (0, 1), got {fractions!r}")
    return tuple(values)


def _prepare_arrays(arrays, resample, stratify):
    if not arrays:
        raise ValueError("subsample_convergence requires at least one input array")
    arrays = [as_resample_array(a) for a in arrays]
    if resample == "paired" and len({a.shape[0] for a in arrays}) > 1:
        raise ValueError("Paired subsampling requires inputs with the same number of rows")
    if stratify is None:
        return arrays, None
    if resample != "paired":
        raise ValueError("stratify requires resample='paired'")
    strata = as_label_array(stratify, arrays[0].shape[0], "stratify")
    return arrays, strata


def _full_estimate(func, arrays, kwargs) -> Tuple[float, float, Optional[int]]:
    """Full-data estimate, split Monte Carlo error (NaN if unknown) and split count."""
    try:
        accepts_result = "return_type" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        accepts_result = False
    if accepts_result and "return_type" not in kwargs:
        result = func(*arrays, return_type="result", **kwargs)
        return float(result.estimate), float(result.monte_carlo_se), result.n_valid_splits
    return float(func(*arrays, **kwargs)), np.nan, None


def _fraction_summary(
    func, arrays, kwargs, fraction, n_resamples, rng, resample, strata, verbose=False
):
    m, n = subsample_size([a.shape[0] for a in arrays], fraction, resample, strata)
    if m < 1:
        raise ValueError(f"fraction {fraction:g} leaves no observations in a subsample")
    scores = subsample_scores(
        func,
        arrays,
        kwargs,
        fraction,
        n_resamples,
        rng,
        resample,
        strata,
        skip_value_errors=True,
        verbose=verbose,
        progress_label=f"subsample f={fraction:g}",
    )
    if len(scores) < 2:
        return m, np.nan, np.nan, np.nan, np.nan, len(scores)
    sd = float(np.std(scores, ddof=1))
    return (
        m,
        float(np.mean(scores)),
        sd,
        sd * jackknife_scale(m, n),
        sd / np.sqrt(len(scores)),
        len(scores),
    )


def _bias_rate(sizes, means, n_samples, estimate) -> float:
    """Exponent ``g`` minimizing squared error of ``mean_m = a + c * m**-g``."""
    m = np.array(list(sizes) + [n_samples], dtype=float)
    y = np.array(list(means) + [estimate], dtype=float)
    keep = np.isfinite(y)
    if keep.sum() < 3:
        return np.nan
    m, y = m[keep], y[keep]
    best_rate, best_sse = np.nan, np.inf
    for rate in RATE_GRID:
        design = np.column_stack([np.ones_like(m), m**-rate])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        sse = float(np.sum((design @ coef - y) ** 2))
        if sse < best_sse:
            best_rate, best_sse = float(rate), sse
    return best_rate


def _calibration_checks(bias, bias_to_se, significant, rate, se_ratio, mc_se, mc_to_se) -> tuple:
    notes = ()
    if significant and abs(bias_to_se) > BIAS_TOLERANCE:
        notes += (
            f"Estimated finite-sample bias {bias:+.3g} is {abs(bias_to_se):.2f} data standard "
            "errors. Percentile bootstrap intervals shift by about this amount; half-sample "
            "intervals remove bias of order 1/n.",
        )
    if np.isfinite(rate) and rate < SLOW_RATE:
        notes += (
            f"Bias decays like n^-{rate:.2f}, slower than 1/n. Half-sample intervals remove "
            "only part of it and will undercover; treat the estimate as specific to this "
            "sample size or collect more observations.",
        )
    if np.isfinite(se_ratio) and se_ratio > SE_RATIO_TOLERANCE:
        notes += (
            f"Implied full-sample standard errors differ by {se_ratio:.2f}x across subsample "
            "sizes, so 1/sqrt(n) scaling does not hold and resampling intervals may be "
            "miscalibrated.",
        )
    if np.isfinite(mc_to_se) and mc_to_se > MC_TOLERANCE:
        notes += (
            f"Split Monte Carlo error {mc_se:.3g} is {mc_to_se:.2f} data standard errors; "
            "increase n_splits or set target_mc_se.",
        )
    return notes


def _ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return float(numerator / denominator)


def _is_plain(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))
