"""
Representational-geometry profiles and null diagnostics.

These measurements complement :func:`shesha.feature_split` by separating
basis dependence, eigenspectrum concentration, and genuine cross-feature
relational structure:

- :func:`~shesha.spectral_profile`: participation ratio, covariance-eigenvalue
  effective dimension, singular-value effective rank (Roy & Vetterli, 2007),
  and top-PC variance concentration.
- :func:`~shesha.rotation_profile`: how ``feature_split`` changes under
  Haar-random orthogonal rotations of the feature basis.
- :func:`~shesha.feature_permutation_null`: whether ``feature_split`` exceeds a
  structure-destroying null obtained by permuting observations independently
  within each feature column.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from ._rdm import validate_rdm_metric
from ._result import _same_value, percentile_interval, result_metadata
from ._utils import report_progress
from ._validate import (
    ArrayLike2D,
    as_2d_array,
    validate_bool,
    validate_ci,
    validate_fraction,
    validate_nan_policy,
    validate_positive_int,
)
from .core import EPS, _svd_spectrum, feature_split

__all__ = [
    "SpectralProfile",
    "RotationProfile",
    "PermutationNullResult",
    "spectral_profile",
    "rotation_profile",
    "feature_permutation_null",
]


def _dataclass_to_dict(instance) -> Dict[str, Any]:
    """Convert a frozen result dataclass to a JSON-serializable dict."""
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in asdict(instance).items()
    }


def _shannon_exp(weights: np.ndarray) -> float:
    """Exponential of Shannon entropy for a non-negative spectrum."""
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.nan
    probs = weights / total
    positive = probs[probs > 0.0]
    entropy = -float(np.sum(positive * np.log(positive)))
    return float(np.exp(entropy))


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar-uniform orthogonal matrix in O(dim) (Mezzadri, 2007)."""
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def _permute_columns(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute rows independently within each feature column."""
    n_samples, n_features = X.shape
    X_null = np.empty_like(X)
    for col in range(n_features):
        X_null[:, col] = X[rng.permutation(n_samples), col]
    return X_null


def _subsample_once(
    X: np.ndarray, max_samples: Optional[int], rng: np.random.Generator
) -> np.ndarray:
    """Subsample rows once so observed and comparison runs share identical rows."""
    if max_samples is not None and X.shape[0] > max_samples:
        return X[rng.choice(X.shape[0], max_samples, replace=False)]
    return X


def _summarize_comparison(
    observed: float, scores: list, ci: float
) -> Tuple[float, float, float, float, float, float]:
    """Return ``(mean, sd, ci_low, ci_high, diff, z_score)``."""
    mean_val = float(np.mean(scores)) if scores else np.nan
    sd_val = float(np.std(scores, ddof=1)) if len(scores) >= 2 else np.nan
    ci_low, ci_high = percentile_interval(scores, ci)
    diff = float(observed - mean_val) if np.isfinite(observed) and np.isfinite(mean_val) else np.nan
    z_score = (
        float(diff / sd_val)
        if np.isfinite(diff) and np.isfinite(sd_val) and sd_val > EPS
        else np.nan
    )
    return mean_val, sd_val, ci_low, ci_high, diff, z_score


# =============================================================================
# Spectral Profile
# =============================================================================


@dataclass(frozen=True, eq=False)
class SpectralProfile:
    """
    Eigenspectrum dimensionality and top-PC concentration summary.

    Attributes
    ----------
    participation_ratio : float
        ``(sum lambda_i)^2 / sum lambda_i^2`` over covariance eigenvalues
        (Gao et al., 2017; Renyi-2 effective dimension). Matches
        :func:`shesha.participation_ratio`.
    effective_dimension : float
        ``exp(-sum p_i log p_i)`` where ``p_i = lambda_i / sum lambda_j``
        (Shannon / Renyi-1 effective dimension of the variance spectrum).
    effective_rank : float
        ``exp(-sum q_i log q_i)`` where ``q_i = sigma_i / sum sigma_j``
        over singular values (Roy & Vetterli, 2007).
    rank : int
        Numerical matrix rank of the (optionally centered) data matrix.
    max_rank : int
        Upper bound ``min(n_samples - int(center), n_features)``.
    top1_variance_ratio : float
        Fraction of total variance carried by the leading principal component.
    top_k_variance_ratio : dict of {int: float}
        Cumulative fraction of variance explained by the top ``k`` components
        for each requested ``k`` in ``top_k``.
    n_components_for_variance : dict of {float: int}
        Smallest number of principal components reaching each threshold in
        ``variance_thresholds``.
    explained_variance_ratio : tuple of float
        Sorted per-component variance fractions summing to 1.
    warnings : tuple of str
        Estimability warnings (for example zero-variance input).
    metadata : dict
        Configuration, input shape, and package version.
    """

    participation_ratio: float
    effective_dimension: float
    effective_rank: float
    rank: int
    max_rank: int
    top1_variance_ratio: float
    top_k_variance_ratio: Dict[int, float]
    n_components_for_variance: Dict[float, int]
    explained_variance_ratio: Tuple[float, ...]
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _same_value(asdict(self), asdict(other))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary (tuples become lists)."""
        return _dataclass_to_dict(self)


def _validate_spectral_options(
    center: bool,
    top_k: Sequence[int],
    variance_thresholds: Sequence[float],
) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    validate_bool(center, "center")
    ks = []
    for k in top_k:
        validate_positive_int(k, "top_k entry")
        ks.append(int(k))
    thresholds = []
    for t in variance_thresholds:
        validate_fraction(t, "variance_thresholds entry", open_low=True)
        thresholds.append(float(t))
    return tuple(dict.fromkeys(ks)), tuple(dict.fromkeys(thresholds))


def _undefined_spectral_profile(
    max_rank: int, ks: Tuple[int, ...], note: str, metadata: Dict[str, Any]
) -> SpectralProfile:
    return SpectralProfile(
        participation_ratio=np.nan,
        effective_dimension=np.nan,
        effective_rank=np.nan,
        rank=0,
        max_rank=max_rank,
        top1_variance_ratio=np.nan,
        top_k_variance_ratio={k: np.nan for k in ks},
        n_components_for_variance={},
        explained_variance_ratio=(),
        warnings=(note,),
        metadata=metadata,
    )


def spectral_profile(
    X: ArrayLike2D,
    *,
    center: bool = True,
    top_k: Sequence[int] = (1, 5, 10),
    variance_thresholds: Sequence[float] = (0.90, 0.95),
) -> SpectralProfile:
    """
    Summarize linear dimensionality and top-PC variance concentration.

    Computes three rotation- and scale-invariant dimensionality measures on the
    spectrum of ``X`` alongside top-PC concentration:

    - **participation_ratio**: ``(sum lambda_i)^2 / sum lambda_i^2``
      (Gao et al., 2017; matches :func:`shesha.participation_ratio`).
    - **effective_dimension**: ``exp(-sum p_i log p_i)`` on normalized
      covariance eigenvalues ``p_i = lambda_i / sum lambda_j``.
    - **effective_rank**: ``exp(-sum q_i log q_i)`` on normalized singular
      values ``q_i = sigma_i / sum sigma_j`` (Roy & Vetterli, 2007).

    On any valid representation with nonzero variance, these satisfy
    ``1 <= participation_ratio <= effective_dimension <= effective_rank <= rank``.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Data matrix of shape (n_samples, n_features).
    center : bool, default=True
        Subtract feature means before computing the spectrum (covariance).
        If False, uses the uncentered second-moment spectrum.
    top_k : sequence of int, default=(1, 5, 10)
        Component counts for cumulative explained variance reporting.
    variance_thresholds : sequence of float, default=(0.90, 0.95)
        Cumulative variance fractions in (0, 1] for ``n_components_for_variance``.

    Returns
    -------
    SpectralProfile

    References
    ----------
    Gao, P., Trautmann, E., Yu, B., Santhanam, G., Ryu, S., Shenoy, K., &
    Ganguli, S. (2017). A theory of multineuronal dimensionality, dynamics
    and measurement. bioRxiv 214262.

    Roy, O., & Vetterli, M. (2007). The effective rank: A measure of effective
    dimensionality. EUSIPCO 2007, 606-610.

    Examples
    --------
    >>> X = np.random.randn(300, 64)
    >>> prof = spectral_profile(X)
    >>> prof.participation_ratio, prof.effective_dimension, prof.top1_variance_ratio
    """
    ks, thresholds = _validate_spectral_options(center, top_k, variance_thresholds)
    X_arr = as_2d_array(X, "X")
    max_rank = int(max(min(X_arr.shape[0] - int(center), X_arr.shape[1]), 0))
    metadata = result_metadata(
        "spectral_profile",
        center=center,
        top_k=list(ks),
        variance_thresholds=list(thresholds),
        n_samples=X_arr.shape[0],
        n_features=X_arr.shape[1],
    )
    if X_arr.shape[0] < 2:
        return _undefined_spectral_profile(
            max_rank, ks, "spectral_profile requires at least 2 samples.", metadata
        )
    spectrum = _svd_spectrum(X_arr, center=center)
    if spectrum is None:
        return _undefined_spectral_profile(
            max_rank, ks, "X has zero variance; spectral profile is undefined.", metadata
        )

    singular_values, eigvals = spectrum
    tol = max(X_arr.shape) * np.finfo(np.float64).eps * singular_values[0]
    nonzero_s = singular_values[singular_values > tol]
    nonzero_eig = nonzero_s**2
    rank = int(nonzero_s.size)

    total_var = float(np.sum(eigvals))
    explained = eigvals / total_var
    cumvar = np.cumsum(explained)

    pr = float(total_var**2 / np.sum(eigvals**2))
    eff_dim = _shannon_exp(nonzero_eig)
    eff_rank = _shannon_exp(nonzero_s)

    top_k_var = {k: float(min(1.0, np.sum(explained[:k]))) for k in ks}
    n_comp = {}
    for threshold in thresholds:
        idx = int(np.searchsorted(cumvar, threshold - 1e-12, side="left")) + 1
        n_comp[threshold] = min(idx, len(explained))

    return SpectralProfile(
        participation_ratio=pr,
        effective_dimension=eff_dim,
        effective_rank=eff_rank,
        rank=rank,
        max_rank=max_rank,
        top1_variance_ratio=float(explained[0]),
        top_k_variance_ratio=top_k_var,
        n_components_for_variance=n_comp,
        explained_variance_ratio=tuple(float(v) for v in explained),
        warnings=(),
        metadata=metadata,
    )


# =============================================================================
# Rotation Profile
# =============================================================================


@dataclass(frozen=True, eq=False)
class RotationProfile:
    """
    How :func:`shesha.feature_split` changes under random orthogonal rotations.

    Attributes
    ----------
    observed : float
        ``feature_split`` score in the observed coordinate basis.
    rotated_mean : float
        Mean ``feature_split`` score across random orthogonal rotations.
    rotated_sd : float
        Sample standard deviation of rotated scores (NaN if fewer than 2 valid).
    rotated_ci_low, rotated_ci_high : float
        Central ``ci`` quantile interval of the rotated score distribution.
    delta : float
        ``observed - rotated_mean``. Negative values indicate that relational
        structure is more concentrated on individual observed axes than in a
        generic orthogonal basis; values near zero indicate basis-typical
        redundancy.
    z_score : float
        ``delta / rotated_sd``, measuring how far the observed basis lies from
        random orthogonal bases in units of rotational variability.
    n_valid_rotations : int
        Number of rotations that produced a finite score.
    rotated_scores : tuple of float
        Per-rotation ``feature_split`` scores.
    warnings : tuple of str
        Estimability warnings, if any.
    metadata : dict
        Configuration, input shape, seed, and package version.
    """

    observed: float
    rotated_mean: float
    rotated_sd: float
    rotated_ci_low: float
    rotated_ci_high: float
    delta: float
    z_score: float
    n_valid_rotations: int
    rotated_scores: Tuple[float, ...] = ()
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _same_value(asdict(self), asdict(other))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary (tuples become lists)."""
        return _dataclass_to_dict(self)


def rotation_profile(
    X: ArrayLike2D,
    *,
    n_rotations: int = 20,
    n_splits: int = 30,
    metric: Literal["cosine", "correlation"] = "cosine",
    seed: Optional[int] = None,
    max_samples: Optional[int] = 1600,
    nan_policy: Literal["raise", "omit", "propagate", "replace"] = "raise",
    ci: float = 0.95,
    verbose: bool = False,
) -> RotationProfile:
    """
    Measure how :func:`shesha.feature_split` changes under random rotations.

    Compares ``feature_split(X)`` in the observed coordinate basis against
    ``feature_split(X @ Q)`` for ``n_rotations`` Haar-uniform random orthogonal
    matrices ``Q`` in ``O(n_features)`` (Mezzadri, 2007).

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Data matrix of shape (n_samples, n_features).
    n_rotations : int, default=20
        Number of random orthogonal rotations to evaluate.
    n_splits : int, default=30
        Number of feature splits per ``feature_split`` evaluation.
    metric : {'cosine', 'correlation'}, default='cosine'
        Distance metric passed to :func:`shesha.feature_split`.
    seed : int, optional
        Random seed for reproducibility.
    max_samples : int, optional, default=1600
        Subsample rows once up front if exceeded so the observed basis and all
        rotations are evaluated on the exact same observations.
    nan_policy : {'raise', 'omit', 'propagate', 'replace'}, default='raise'
        Undefined-distance handling passed to :func:`shesha.feature_split`.
        Sparse axis-aligned representations can have all-zero feature halves in
        the observed basis while rotated copies do not; pass ``'omit'`` when
        measuring such inputs.
    ci : float, default=0.95
        Central quantile interval level reported for ``rotated_scores``.
    verbose : bool, default=False
        If True, print periodic progress updates across rotations.

    Returns
    -------
    RotationProfile

    Notes
    -----
    Orthogonal transformations ``X @ Q`` strictly preserve global pairwise
    Euclidean and cosine distances while changing how structure is distributed
    across coordinate axes. ``metric='correlation'`` centers each sample across
    its feature coordinates, which is not globally invariant under general
    orthogonal rotations.

    References
    ----------
    Mezzadri, F. (2007). How to generate random matrices from the classical
    compact groups. Notices of the AMS, 54(5), 592-604.

    Examples
    --------
    >>> X = np.random.randn(200, 32)
    >>> prof = rotation_profile(X, n_rotations=10, seed=0)
    >>> prof.observed, prof.rotated_mean, prof.delta
    """
    validate_positive_int(n_rotations, "n_rotations")
    validate_positive_int(n_splits, "n_splits")
    validate_rdm_metric(metric, ("cosine", "correlation"))
    validate_positive_int(max_samples, "max_samples", allow_none=True)
    validate_nan_policy(nan_policy)
    validate_ci(ci)
    validate_bool(verbose, "verbose")
    X_arr = as_2d_array(X, "X")

    metadata = result_metadata(
        "rotation_profile",
        n_rotations=n_rotations,
        n_splits=n_splits,
        metric=metric,
        seed=seed,
        max_samples=max_samples,
        nan_policy=nan_policy,
        ci=ci,
        n_samples=X_arr.shape[0],
        n_features=X_arr.shape[1],
    )
    if X_arr.shape[0] < 4 or X_arr.shape[1] < 4:
        return RotationProfile(
            observed=np.nan,
            rotated_mean=np.nan,
            rotated_sd=np.nan,
            rotated_ci_low=np.nan,
            rotated_ci_high=np.nan,
            delta=np.nan,
            z_score=np.nan,
            n_valid_rotations=0,
            warnings=("rotation_profile requires at least 4 samples and 4 features.",),
            metadata=metadata,
        )

    sub_ss, obs_ss, rot_ss, split_ss = np.random.SeedSequence(seed).spawn(4)
    X_sub = _subsample_once(X_arr, max_samples, np.random.default_rng(sub_ss))
    metadata["n_samples_used"] = X_sub.shape[0]

    observed = float(
        feature_split(
            X_sub,
            n_splits=n_splits,
            metric=metric,
            seed=obs_ss,
            max_samples=None,
            nan_policy=nan_policy,
        )
    )

    rot_rng = np.random.default_rng(rot_ss)
    split_streams = split_ss.spawn(n_rotations)
    start = time.perf_counter()
    scores = []
    for step, split_seed in enumerate(split_streams, start=1):
        Q = _random_orthogonal(X_sub.shape[1], rot_rng)
        score = float(
            feature_split(
                X_sub @ Q,
                n_splits=n_splits,
                metric=metric,
                seed=split_seed,
                max_samples=None,
                nan_policy=nan_policy,
            )
        )
        if np.isfinite(score):
            scores.append(score)
        report_progress(step, n_rotations, start, label="rotation", verbose=verbose)

    mean_val, sd_val, ci_low, ci_high, delta, z_score = _summarize_comparison(observed, scores, ci)
    notes = ()
    if not np.isfinite(observed):
        notes += ("Observed feature_split score is undefined (NaN).",)
    if len(scores) < n_rotations:
        notes += (
            f"{n_rotations - len(scores)} of {n_rotations} rotated evaluations "
            "were unestimable and skipped.",
        )

    return RotationProfile(
        observed=observed,
        rotated_mean=mean_val,
        rotated_sd=sd_val,
        rotated_ci_low=ci_low,
        rotated_ci_high=ci_high,
        delta=delta,
        z_score=z_score,
        n_valid_rotations=len(scores),
        rotated_scores=tuple(scores),
        warnings=notes,
        metadata=metadata,
    )


# =============================================================================
# Feature Permutation Null
# =============================================================================


@dataclass(frozen=True, eq=False)
class PermutationNullResult:
    """
    Comparison of :func:`shesha.feature_split` against a column-permutation null.

    Attributes
    ----------
    observed : float
        ``feature_split`` score on the observed data.
    null_mean : float
        Mean ``feature_split`` score under independent column-wise row
        permutations.
    null_sd : float
        Sample standard deviation of null scores (NaN if fewer than 2 valid).
    null_ci_low, null_ci_high : float
        Central ``ci`` quantile interval of the null distribution.
    excess : float
        ``observed - null_mean`` (relational consistency above the null).
    z_score : float
        ``excess / null_sd`` (standardized excess above the null).
    p_value : float
        One-sided upper Monte Carlo permutation p-value with +1 correction,
        ``(1 + #{null >= observed}) / (1 + n_valid_permutations)``
        (Phipson & Smyth, 2010).
    n_valid_permutations : int
        Number of null permutations that produced a finite score.
    null_scores : tuple of float
        Per-permutation ``feature_split`` scores.
    warnings : tuple of str
        Estimability warnings, if any.
    metadata : dict
        Configuration, input shape, seed, and package version.
    """

    observed: float
    null_mean: float
    null_sd: float
    null_ci_low: float
    null_ci_high: float
    excess: float
    z_score: float
    p_value: float
    n_valid_permutations: int
    null_scores: Tuple[float, ...] = ()
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return _same_value(asdict(self), asdict(other))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary (tuples become lists)."""
        return _dataclass_to_dict(self)


def feature_permutation_null(
    X: ArrayLike2D,
    *,
    n_permutations: int = 100,
    n_splits: int = 30,
    metric: Literal["cosine", "correlation"] = "cosine",
    seed: Optional[int] = None,
    max_samples: Optional[int] = 1600,
    nan_policy: Literal["raise", "omit", "propagate", "replace"] = "raise",
    ci: float = 0.95,
    verbose: bool = False,
) -> PermutationNullResult:
    """
    Test whether cross-feature consistency exceeds a structure-destroying null.

    Builds a null distribution by independently permuting sample rows within
    every feature column. Each null matrix preserves the exact marginal
    distribution of every feature (mean, variance, skewness, sparsity, ties)
    while destroying all cross-feature covariance and shared latent structure.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Data matrix of shape (n_samples, n_features).
    n_permutations : int, default=100
        Number of independent column-permutation null replicates. The smallest
        possible ``p_value`` is ``1 / (n_permutations + 1)``.
    n_splits : int, default=30
        Number of feature splits per ``feature_split`` evaluation (used for
        both the observed matrix and each null replicate).
    metric : {'cosine', 'correlation'}, default='cosine'
        Distance metric passed to :func:`shesha.feature_split`.
    seed : int, optional
        Random seed for reproducibility.
    max_samples : int, optional, default=1600
        Subsample rows once up front if exceeded so the observed matrix and
        null replicates share the same sample size and feature marginals.
    nan_policy : {'raise', 'omit', 'propagate', 'replace'}, default='raise'
        Undefined-distance handling passed to :func:`shesha.feature_split`.
    ci : float, default=0.95
        Central quantile interval level reported for ``null_scores``.
    verbose : bool, default=False
        If True, print periodic progress updates across permutations.

    Returns
    -------
    PermutationNullResult

    References
    ----------
    Phipson, B., & Smyth, G. K. (2010). Permutation P-values should never be
    zero: calculating exact P-values when permutations are randomly drawn.
    Statistical Applications in Genetics and Molecular Biology, 9(1), Art. 39.

    Examples
    --------
    >>> X = np.random.randn(120, 5) @ np.random.randn(5, 40)
    >>> null = feature_permutation_null(X, n_permutations=50, n_splits=15, seed=0)
    >>> null.observed, null.null_mean, null.p_value
    """
    validate_positive_int(n_permutations, "n_permutations")
    validate_positive_int(n_splits, "n_splits")
    validate_rdm_metric(metric, ("cosine", "correlation"))
    validate_positive_int(max_samples, "max_samples", allow_none=True)
    validate_nan_policy(nan_policy)
    validate_ci(ci)
    validate_bool(verbose, "verbose")
    X_arr = as_2d_array(X, "X")

    metadata = result_metadata(
        "feature_permutation_null",
        n_permutations=n_permutations,
        n_splits=n_splits,
        metric=metric,
        seed=seed,
        max_samples=max_samples,
        nan_policy=nan_policy,
        ci=ci,
        n_samples=X_arr.shape[0],
        n_features=X_arr.shape[1],
    )
    if X_arr.shape[0] < 4 or X_arr.shape[1] < 4:
        return PermutationNullResult(
            observed=np.nan,
            null_mean=np.nan,
            null_sd=np.nan,
            null_ci_low=np.nan,
            null_ci_high=np.nan,
            excess=np.nan,
            z_score=np.nan,
            p_value=np.nan,
            n_valid_permutations=0,
            warnings=("feature_permutation_null requires at least 4 samples and 4 features.",),
            metadata=metadata,
        )

    sub_ss, obs_ss, perm_ss, split_ss = np.random.SeedSequence(seed).spawn(4)
    X_sub = _subsample_once(X_arr, max_samples, np.random.default_rng(sub_ss))
    metadata["n_samples_used"] = X_sub.shape[0]

    observed = float(
        feature_split(
            X_sub,
            n_splits=n_splits,
            metric=metric,
            seed=obs_ss,
            max_samples=None,
            nan_policy=nan_policy,
        )
    )

    perm_rng = np.random.default_rng(perm_ss)
    split_streams = split_ss.spawn(n_permutations)
    start = time.perf_counter()
    scores = []
    for step, split_seed in enumerate(split_streams, start=1):
        X_null = _permute_columns(X_sub, perm_rng)
        score = float(
            feature_split(
                X_null,
                n_splits=n_splits,
                metric=metric,
                seed=split_seed,
                max_samples=None,
                nan_policy=nan_policy,
            )
        )
        if np.isfinite(score):
            scores.append(score)
        report_progress(step, n_permutations, start, label="permutation", verbose=verbose)

    mean_val, sd_val, ci_low, ci_high, excess, z_score = _summarize_comparison(observed, scores, ci)
    if np.isfinite(observed) and scores:
        n_ge = sum(1 for score in scores if score >= observed)
        p_value = float((1 + n_ge) / (1 + len(scores)))
    else:
        p_value = np.nan

    notes = ()
    if not np.isfinite(observed):
        notes += ("Observed feature_split score is undefined (NaN).",)
    if len(scores) < n_permutations:
        notes += (
            f"{n_permutations - len(scores)} of {n_permutations} null permutations "
            "were unestimable and skipped.",
        )

    return PermutationNullResult(
        observed=observed,
        null_mean=mean_val,
        null_sd=sd_val,
        null_ci_low=ci_low,
        null_ci_high=ci_high,
        excess=excess,
        z_score=z_score,
        p_value=p_value,
        n_valid_permutations=len(scores),
        null_scores=tuple(scores),
        warnings=notes,
        metadata=metadata,
    )
