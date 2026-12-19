"""
Shesha Similarity: Representational Similarity Metrics

This module provides metrics for measuring similarity between representations,
complementing the stability metrics in shesha.core. While stability measures
intrinsic geometric robustness, similarity measures extrinsic alignment.

Key distinction from the paper:
- Similarity is an *extrinsic* property (how one representation aligns with another)
- Stability is an *intrinsic* property (how robust a representation's geometry is)
"""

from typing import Optional, Union

import numpy as np
from scipy.linalg import orthogonal_procrustes

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from ._resample import data_interval_result
from ._result import StabilityResult, validate_return_type
from ._utils import bootstrap_ci_two_sample
from ._validate import (
    ArrayLike2D,
    as_2d_array,
    validate_bool,
    validate_ci,
    validate_paired_samples,
    validate_positive_int,
)
from .core import procrustes_disparity
from .replicate import paired_rdm_estimator

__all__ = [
    "cka",
    "cka_linear",
    "cka_debiased",
    "procrustes_similarity",
    "procrustes_disparity",
    "rdm_similarity",
]

EPS = 1e-12


# =============================================================================
# CKA (Centered Kernel Alignment)
# =============================================================================


def cka_linear(
    X: ArrayLike2D,
    Y: ArrayLike2D,
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    return_type: Literal["float", "result"] = "float",
    verbose: bool = False,
) -> Union[float, dict, StabilityResult]:
    """
    Linear Centered Kernel Alignment (CKA) - Standard version.

    Measures similarity between two representations using linear kernels.
    This is the standard (non-debiased) version which is simpler and more
    numerically stable, recommended for most use cases.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        First representation matrix of shape (n_samples, n_features_x).
    Y : np.ndarray or pd.DataFrame
        Second representation matrix of shape (n_samples, n_features_y).
        Must have same number of samples as X.
    n_bootstrap_ci : int, optional
        If provided, compute bootstrap confidence interval by resampling
        the input data this many times.
    ci : float, default=0.95
        Confidence level for the interval.
    seed : int, optional
        Random seed for bootstrap reproducibility.
    return_type : {'float', 'result'}, default='float'
        ``'result'`` returns a :class:`~shesha.StabilityResult` with the
        full-data ``estimate`` and, when ``n_bootstrap_ci`` is set, its data
        interval.
    verbose : bool, default=False
        If True, print periodic progress updates during bootstrap CI
        computation.

    Returns
    -------
    float or dict
        If n_bootstrap_ci is None: CKA similarity score in [0, 1].
        If n_bootstrap_ci is set: dict with keys 'mean', 'ci_low', 'ci_high',
        'std', 'n_bootstraps', 'ci_level'.

    Examples
    --------
    >>> import numpy as np
    >>> from shesha.sim import cka_linear
    >>>
    >>> # Two representations of the same data
    >>> X = np.random.randn(100, 50)
    >>> Y = np.random.randn(100, 30)
    >>>
    >>> similarity = cka_linear(X, Y)
    >>> print(f"CKA: {similarity:.3f}")
    >>>
    >>> # With bootstrap CI
    >>> result = cka_linear(X, Y, n_bootstrap_ci=1000)
    >>> print(f"{result['mean']:.3f} [{result['ci_low']:.3f}, {result['ci_high']:.3f}]")

    Notes
    -----
    CKA is invariant to:
    - Orthogonal transformations
    - Isotropic scaling

    CKA measures the similarity of Gram matrices (X @ X.T and Y @ Y.T),
    which capture the pairwise similarities between samples in each
    representation space.

    References
    ----------
    Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019).
    Similarity of neural network representations revisited.
    ICML 2019.
    """
    validate_return_type(return_type)
    validate_bool(verbose, "verbose")
    if return_type == "result":
        return data_interval_result(
            cka_linear,
            "cka_linear",
            (X, Y),
            {"seed": seed},
            n_bootstrap_ci,
            ci,
            bounds=(0.0, 1.0),
            verbose=verbose,
        )

    validate_positive_int(n_bootstrap_ci, "n_bootstrap_ci", allow_none=True)
    validate_ci(ci)
    X = as_2d_array(X, "X")
    Y = as_2d_array(Y, "Y")
    validate_paired_samples(X, Y)

    if n_bootstrap_ci is not None:
        return bootstrap_ci_two_sample(
            cka_linear,
            n_bootstrap_ci,
            ci,
            seed,
            X,
            Y,
            verbose=verbose,
        )

    # Center the data (subtract column means)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    # Compute HSIC using Frobenius norm of cross-Gram matrix
    # HSIC(X, Y) = ||X^T Y||_F^2
    num = np.linalg.norm(X.T @ Y, "fro") ** 2

    # Normalize by self-similarities
    # CKA = HSIC(X, Y) / sqrt(HSIC(X, X) * HSIC(Y, Y))
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")

    return float(num / (den + EPS))


def cka_debiased(
    X: ArrayLike2D,
    Y: ArrayLike2D,
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    return_type: Literal["float", "result"] = "float",
    verbose: bool = False,
) -> Union[float, dict, StabilityResult]:
    """
    Debiased Centered Kernel Alignment (CKA).

    Unbiased estimator of CKA that corrects for finite sample effects.
    More accurate for small sample sizes but computationally more expensive.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        First representation matrix of shape (n_samples, n_features_x).
    Y : np.ndarray or pd.DataFrame
        Second representation matrix of shape (n_samples, n_features_y).
        Must have same number of samples as X.
    n_bootstrap_ci : int, optional
        If provided, compute bootstrap confidence interval by resampling
        the input data this many times.
    ci : float, default=0.95
        Confidence level for the interval.
    seed : int, optional
        Random seed for bootstrap reproducibility.
    return_type : {'float', 'result'}, default='float'
        ``'result'`` returns a :class:`~shesha.StabilityResult` with the
        full-data ``estimate`` and, when ``n_bootstrap_ci`` is set, its data
        interval.
    verbose : bool, default=False
        If True, print periodic progress updates during bootstrap CI
        computation.

    Returns
    -------
    float or dict
        If n_bootstrap_ci is None: debiased CKA similarity score, at most 1.
        Values near 0 (possibly slightly negative) indicate no shared
        structure.
        If n_bootstrap_ci is set: dict with keys 'mean', 'ci_low', 'ci_high',
        'std', 'n_bootstraps', 'ci_level'.

    Examples
    --------
    >>> import numpy as np
    >>> from shesha.sim import cka_debiased
    >>>
    >>> # For small sample sizes, debiased version is more accurate
    >>> X = np.random.randn(50, 20)
    >>> Y = np.random.randn(50, 15)
    >>>
    >>> # Compare standard vs debiased
    >>> from shesha.sim import cka_linear
    >>> std_cka = cka_linear(X, Y)
    >>> debiased_cka = cka_debiased(X, Y)
    >>>
    >>> print(f"Standard: {std_cka:.3f}")
    >>> print(f"Debiased: {debiased_cka:.3f}")

    Notes
    -----
    For n < 4, falls back to standard CKA as debiasing is not well-defined.

    The debiased estimator plugs the unbiased HSIC estimator (Song et al.,
    2012), as used by Kornblith et al. (2019), into CKA. It excludes every
    Gram-matrix diagonal term, so standard CKA's upward bias for
    unrelated representations disappears in expectation for HSIC. Versions
    before 0.3.1 kept the diagonal in the leading term and returned values
    close to standard CKA.

    With ``return_type='result'``, the data interval uses half-samples
    without replacement. Repeated rows would act as diagonal terms and
    break the unbiased estimator.

    Recommended when:
    - Sample size is small (n < 100)
    - Exact statistical properties are important
    - Computing statistical significance

    References
    ----------
    Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019).
    Similarity of neural network representations revisited.
    ICML 2019.

    Song, L., Smola, A., Gretton, A., Bedo, J., & Borgwardt, K. (2012).
    Feature selection via dependence maximization. JMLR, 13, 1393-1434.
    """
    validate_return_type(return_type)
    validate_bool(verbose, "verbose")
    if return_type == "result":
        return data_interval_result(
            cka_debiased,
            "cka_debiased",
            (X, Y),
            {"seed": seed},
            n_bootstrap_ci,
            ci,
            bounds=(-1.0, 1.0),
            verbose=verbose,
        )

    validate_positive_int(n_bootstrap_ci, "n_bootstrap_ci", allow_none=True)
    validate_ci(ci)
    X = as_2d_array(X, "X")
    Y = as_2d_array(Y, "Y")
    validate_paired_samples(X, Y)

    if n_bootstrap_ci is not None:
        return bootstrap_ci_two_sample(
            cka_debiased,
            n_bootstrap_ci,
            ci,
            seed,
            X,
            Y,
            verbose=verbose,
        )

    # Center the data
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    n = X.shape[0]

    # For very small samples, fall back to standard CKA
    if n < 4:
        num = np.linalg.norm(X.T @ Y, "fro") ** 2
        den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
        return float(num / (den + EPS))

    K = X @ X.T
    L = Y @ Y.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    hsic = _hsic_unbiased(K, L)
    hsic_xx = _hsic_unbiased(K, K)
    hsic_yy = _hsic_unbiased(L, L)

    # Avoid division by zero or negative values (can happen due to numerical issues)
    if hsic_xx <= 0 or hsic_yy <= 0:
        return 0.0

    return float(hsic / np.sqrt(hsic_xx * hsic_yy))


def _hsic_unbiased(K: np.ndarray, L: np.ndarray) -> float:
    """
    Unbiased HSIC (Song et al., 2012) of Gram matrices with zeroed diagonals.

    Every term must exclude the diagonal; keeping it in ``tr(KL)`` reduces the
    estimator to the biased one.
    """
    n = K.shape[0]
    row_k = K.sum(axis=1)
    row_l = L.sum(axis=1)
    return float(
        (
            np.sum(K * L)
            + row_k.sum() * row_l.sum() / ((n - 1) * (n - 2))
            - 2.0 * (row_k @ row_l) / (n - 2)
        )
        / (n * (n - 3))
    )


def cka(
    X: ArrayLike2D,
    Y: ArrayLike2D,
    debiased: bool = False,
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    return_type: Literal["float", "result"] = "float",
    verbose: bool = False,
) -> Union[float, dict, StabilityResult]:
    """
    Centered Kernel Alignment (CKA) - Unified interface.

    Convenience function that selects between standard and debiased CKA.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        First representation matrix of shape (n_samples, n_features_x).
    Y : np.ndarray or pd.DataFrame
        Second representation matrix of shape (n_samples, n_features_y).
    debiased : bool, default=False
        If True, use debiased estimator. Recommended for small sample sizes.
    n_bootstrap_ci : int, optional
        If provided, compute bootstrap confidence interval by resampling
        the input data this many times.
    ci : float, default=0.95
        Confidence level for the interval.
    seed : int, optional
        Random seed for bootstrap reproducibility.
    return_type : {'float', 'result'}, default='float'
        ``'result'`` returns a :class:`~shesha.StabilityResult` with the
        full-data ``estimate`` and, when ``n_bootstrap_ci`` is set, its data
        interval.
    verbose : bool, default=False
        If True, print periodic progress updates during bootstrap CI
        computation.

    Returns
    -------
    float or dict
        If n_bootstrap_ci is None: CKA similarity score in [0, 1].
        If n_bootstrap_ci is set: dict with keys 'mean', 'ci_low', 'ci_high',
        'std', 'n_bootstraps', 'ci_level'.

    Examples
    --------
    >>> from shesha.sim import cka
    >>>
    >>> X = np.random.randn(100, 50)
    >>> Y = np.random.randn(100, 30)
    >>>
    >>> # Standard CKA (default, faster)
    >>> sim = cka(X, Y)
    >>>
    >>> # Debiased CKA (more accurate for small n)
    >>> sim_debiased = cka(X, Y, debiased=True)
    >>>
    >>> # With bootstrap CI
    >>> result = cka(X, Y, n_bootstrap_ci=1000)

    See Also
    --------
    cka_linear : Standard CKA implementation
    cka_debiased : Debiased CKA implementation
    """
    validate_return_type(return_type)
    validate_bool(verbose, "verbose")
    if return_type == "result":
        return data_interval_result(
            cka,
            "cka",
            (X, Y),
            {"debiased": debiased, "seed": seed},
            n_bootstrap_ci,
            ci,
            bounds=(-1.0, 1.0) if debiased else (0.0, 1.0),
            verbose=verbose,
        )

    if debiased:
        return cka_debiased(X, Y, n_bootstrap_ci=n_bootstrap_ci, ci=ci, seed=seed, verbose=verbose)
    else:
        return cka_linear(X, Y, n_bootstrap_ci=n_bootstrap_ci, ci=ci, seed=seed, verbose=verbose)


# =============================================================================
# Procrustes Similarity
# =============================================================================


def _validate_procrustes_inputs(X: np.ndarray, Y: np.ndarray) -> Optional[str]:
    """Return ``"degenerate"`` for constant features, otherwise ``None``."""
    if X.shape != Y.shape:
        raise ValueError(
            f"X and Y must have same shape for Procrustes: " f"X is {X.shape}, Y is {Y.shape}"
        )
    X_std = X.std(axis=0)
    Y_std = Y.std(axis=0)
    if np.any(X_std < 1e-12) or np.any(Y_std < 1e-12):
        return "degenerate"
    return None


def _preprocess_procrustes(
    X: np.ndarray, Y: np.ndarray, center: bool, scale: bool
) -> Optional[tuple]:
    """Center and/or scale X and Y. Returns (X_out, Y_out) or None if degenerate."""
    if center:
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)

    X_norm = np.linalg.norm(X, "fro")
    Y_norm = np.linalg.norm(Y, "fro")
    if X_norm < 1e-12 or Y_norm < 1e-12:
        return None

    if scale:
        X = X / X_norm
        Y = Y / Y_norm

    return X, Y


def procrustes_similarity(
    X: ArrayLike2D,
    Y: ArrayLike2D,
    center: bool = True,
    scale: bool = True,
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    return_type: Literal["float", "result"] = "float",
    verbose: bool = False,
) -> Union[float, dict, StabilityResult]:
    """
    Procrustes similarity between two representations.

    Finds the optimal orthogonal transformation that aligns Y to X. Similarity
    is one minus the squared alignment residual divided by the total energy of
    both representations. Unlike CKA, Procrustes attempts to directly align
    the representations in their original spaces.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        First representation matrix of shape (n_samples, n_features).
    Y : np.ndarray or pd.DataFrame
        Second representation matrix of shape (n_samples, n_features).
        Must have same shape as X.
    center : bool, default=True
        If True, center both matrices before alignment.
    scale : bool, default=True
        If True, scale to unit Frobenius norm before alignment.
    n_bootstrap_ci : int, optional
        If provided, compute bootstrap confidence interval by resampling
        the input data this many times.
    ci : float, default=0.95
        Confidence level for the interval.
    seed : int, optional
        Random seed for bootstrap reproducibility.
    return_type : {'float', 'result'}, default='float'
        ``'result'`` returns a :class:`~shesha.StabilityResult` with the
        full-data ``estimate`` and, when ``n_bootstrap_ci`` is set, its data
        interval.
    verbose : bool, default=False
        If True, print periodic progress updates during bootstrap CI
        computation.

    Returns
    -------
    float or dict
        If n_bootstrap_ci is None: Procrustes similarity in [0, 1].
        If n_bootstrap_ci is set: dict with keys 'mean', 'ci_low', 'ci_high',
        'std', 'n_bootstraps', 'ci_level'.

    Examples
    --------
    >>> import numpy as np
    >>> from shesha.sim import procrustes_similarity
    >>>
    >>> # Two representations that differ by a rotation
    >>> X = np.random.randn(100, 50)
    >>> Q = np.linalg.qr(np.random.randn(50, 50))[0]  # Random rotation
    >>> Y = X @ Q
    >>>
    >>> similarity = procrustes_similarity(X, Y)
    >>> print(f"Procrustes: {similarity:.3f}")  # Should be ~1.0

    Notes
    -----
    Procrustes is more sensitive to outliers and noise than CKA, which can
    be both an advantage (detects small changes) and disadvantage (more false
    alarms). The paper shows CKA is often preferred for representation analysis.

    Unlike CKA, Procrustes requires representations to live in the same
    dimensional space. Invalid shape or non-finite inputs raise ``ValueError``;
    valid but degenerate inputs may return NaN.

    See Also
    --------
    procrustes_disparity : Residual Frobenius norm after Procrustes alignment
        (supports different feature dimensions via zero-padding)

    References
    ----------
    Schönemann, P. H. (1966). A generalized solution of the orthogonal
    Procrustes problem. Psychometrika, 31(1), 1-10.
    """
    validate_return_type(return_type)
    validate_bool(verbose, "verbose")
    if return_type == "result":
        return data_interval_result(
            procrustes_similarity,
            "procrustes_similarity",
            (X, Y),
            {"center": center, "scale": scale, "seed": seed},
            n_bootstrap_ci,
            ci,
            bounds=(0.0, 1.0),
            verbose=verbose,
        )

    validate_positive_int(n_bootstrap_ci, "n_bootstrap_ci", allow_none=True)
    validate_ci(ci)
    X = as_2d_array(X, "X")
    Y = as_2d_array(Y, "Y")
    if _validate_procrustes_inputs(X, Y) == "degenerate":
        return np.nan

    if n_bootstrap_ci is not None:
        return bootstrap_ci_two_sample(
            procrustes_similarity,
            n_bootstrap_ci,
            ci,
            seed,
            X,
            Y,
            verbose=verbose,
            center=center,
            scale=scale,
        )
    try:
        result = _preprocess_procrustes(X, Y, center, scale)
        if result is None:
            return np.nan
        X_scaled, Y_scaled = result

        R, _ = orthogonal_procrustes(Y_scaled, X_scaled)
        residual_sq = float(np.sum((X_scaled - Y_scaled @ R) ** 2))
        total_energy = float(np.sum(X_scaled**2) + np.sum(Y_scaled**2))
        if total_energy < EPS:
            return np.nan
        similarity = 1.0 - residual_sq / total_energy

        if not np.isfinite(similarity):
            return np.nan
        return float(np.clip(similarity, 0.0, 1.0))

    except np.linalg.LinAlgError:
        return np.nan


# =============================================================================
# RDM-based Similarity
# =============================================================================


def rdm_similarity(
    X: ArrayLike2D,
    Y: ArrayLike2D,
    metric: Literal["cosine", "correlation", "euclidean"] = "cosine",
    method: Literal["spearman", "pearson"] = "spearman",
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    nan_policy: Literal["raise", "omit", "propagate", "replace"] = "raise",
    return_type: Literal["float", "result"] = "float",
    verbose: bool = False,
) -> Union[float, dict, StabilityResult]:
    """
    RDM-based similarity using correlation of pairwise distances.

    Computes Representational Dissimilarity Matrices (RDMs) for X and Y,
    then measures their correlation. This is the same approach used in
    shesha.rdm_similarity but available here for comparison with CKA.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        First representation matrix of shape (n_samples, n_features_x).
    Y : np.ndarray or pd.DataFrame
        Second representation matrix of shape (n_samples, n_features_y).
        Must have same number of samples as X.
    metric : str, default="cosine"
        Distance metric for RDM: 'cosine', 'correlation', or 'euclidean'.
    method : str, default="spearman"
        Correlation method: 'spearman' (rank-based) or 'pearson' (linear).
    n_bootstrap_ci : int, optional
        If provided, compute bootstrap confidence interval by resampling
        the input data this many times.
    ci : float, default=0.95
        Confidence level for the interval.
    seed : int, optional
        Random seed for bootstrap reproducibility.
    nan_policy : {'raise', 'omit', 'propagate', 'replace'}, default='raise'
        How to handle undefined distances. ``omit`` drops pairs undefined in
        either RDM, ``propagate`` returns NaN, and ``replace`` fills them with
        1.0 and warns.
    return_type : {'float', 'result'}, default='float'
        ``'result'`` returns a :class:`~shesha.StabilityResult` with the
        full-data ``estimate`` and, when ``n_bootstrap_ci`` is set, a data
        interval from an observation bootstrap that drops pairs referring
        to the same observation twice.
    verbose : bool, default=False
        If True, print periodic progress updates during bootstrap CI
        computation.

    Returns
    -------
    float or dict
        If n_bootstrap_ci is None: RDM similarity in [-1, 1].
        If n_bootstrap_ci is set: dict with keys 'mean', 'ci_low', 'ci_high',
        'std', 'n_bootstraps', 'ci_level'.
        Fewer than 3 samples is unestimable and returns NaN.

    Examples
    --------
    >>> import numpy as np
    >>> from shesha.sim import rdm_similarity
    >>>
    >>> X = np.random.randn(100, 50)
    >>> Y = np.random.randn(100, 30)
    >>>
    >>> # Spearman correlation (robust, rank-based)
    >>> sim_spearman = rdm_similarity(X, Y, method='spearman')
    >>>
    >>> # Pearson correlation (linear)
    >>> sim_pearson = rdm_similarity(X, Y, method='pearson')

    Notes
    -----
    RDM similarity is similar to RSA (Representational Similarity Analysis).
    Spearman correlation is preferred as it's robust to monotonic transformations
    of distances and less sensitive to outliers.

    Unlike CKA, RDM similarity operates on pairwise distances rather than
    Gram matrices, making it more interpretable but potentially less sensitive.

    See Also
    --------
    shesha.rdm_similarity : Same implementation with method-before-metric argument order
    cka : Alternative similarity metric using kernel alignment
    """
    return paired_rdm_estimator(
        "rdm_similarity",
        X,
        Y,
        metric,
        method,
        n_bootstrap_ci,
        ci,
        seed,
        nan_policy,
        return_type,
        verbose=verbose,
    )
