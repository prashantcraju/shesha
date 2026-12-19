"""
Multi-method diagnostic reports for representational geometry.

:func:`diagnostic_report` runs a coordinated suite of Shesha metrics in a
single call and returns a structured :class:`DiagnosticReport` with summary
formatting, tidy DataFrame export, JSON serialization, and aggregated warnings.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from ._rdm import validate_rdm_metric
from ._result import StabilityResult, _same_value, result_metadata
from ._validate import (
    ArrayLike2D,
    as_2d_array,
    as_label_array,
    validate_bool,
    validate_ci,
    validate_nan_policy,
    validate_paired_samples,
    validate_positive_int,
)
from .core import (
    class_separation_ratio,
    feature_split,
    lda_stability,
    participation_ratio,
    rdm_drift,
    rdm_similarity,
    supervised_alignment,
    variance_ratio,
)
from .diagnostics import SubsampleDiagnostic, subsample_convergence
from .profile import (
    PermutationNullResult,
    RotationProfile,
    SpectralProfile,
    feature_permutation_null,
    rotation_profile,
    spectral_profile,
)
from .replicate import replicate_stability
from .sim import cka_debiased, cka_linear, procrustes_similarity

__all__ = ["DiagnosticReport", "diagnostic_report", "AVAILABLE_METHODS"]

UNSUPERVISED_DEFAULT = (
    "feature_split",
    "spectral_profile",
    "rotation_profile",
    "feature_permutation_null",
)
UNSUPERVISED_FAST = ("feature_split", "spectral_profile")
SUPERVISED_METHODS = (
    "variance_ratio",
    "supervised_alignment",
    "class_separation_ratio",
    "lda_stability",
)
PAIRED_METHODS = (
    "rdm_similarity",
    "rdm_drift",
    "cka_linear",
    "cka_debiased",
    "procrustes_similarity",
    "replicate_stability",
)
PAIRED_DEFAULT = (
    "rdm_similarity",
    "rdm_drift",
    "cka_linear",
    "cka_debiased",
    "procrustes_similarity",
)
UNSUPERVISED_METHODS = UNSUPERVISED_DEFAULT + ("participation_ratio", "subsample_convergence")
AVAILABLE_METHODS = UNSUPERVISED_METHODS + SUPERVISED_METHODS + PAIRED_METHODS
METHOD_PRESETS = ("fast", "all")
DEPRECATED_METHODS = {
    "sample_split": "shesha.replicate_stability",
    "anchor_stability": "shesha.anchor_profile_stability",
}

_METHOD_CATEGORY = {
    **{name: "unsupervised" for name in UNSUPERVISED_METHODS},
    **{name: "supervised" for name in SUPERVISED_METHODS},
    **{name: "paired" for name in PAIRED_METHODS},
}
_CATEGORY_LABELS = (
    ("unsupervised", "Unsupervised"),
    ("supervised", "Supervised"),
    ("paired", "Paired / Comparison"),
)
_DF_COLUMNS = ["category", "method", "metric", "value", "ci_low", "ci_high", "se_or_sd", "detail"]


def _fmt_float(value: float, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def _fmt_ci(low: float, high: float) -> str:
    if np.isfinite(low) and np.isfinite(high):
        return f" [{low:.4f}, {high:.4f}]"
    return ""


def _serialize_result(result: Any) -> Any:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    return result


def _result_rows(name: str, result: Any) -> List[Dict[str, Any]]:
    """Convert one sub-result into tidy rows for ``DiagnosticReport.to_dataframe``."""
    category = _METHOD_CATEGORY.get(name, "other")

    def row(metric, value, ci_low=np.nan, ci_high=np.nan, se_or_sd=np.nan, detail=""):
        return {
            "category": category,
            "method": name,
            "metric": metric,
            "value": float(value) if value is not None else np.nan,
            "ci_low": float(ci_low) if ci_low is not None else np.nan,
            "ci_high": float(ci_high) if ci_high is not None else np.nan,
            "se_or_sd": float(se_or_sd) if se_or_sd is not None else np.nan,
            "detail": detail,
        }

    if isinstance(result, StabilityResult):
        detail = ""
        se_val = np.nan
        if result.n_valid_splits is not None:
            se_val = result.monte_carlo_se
            detail = (
                f"partition_sd={_fmt_float(result.partition_sd)}, "
                f"n_splits={result.n_valid_splits}"
            )
        return [
            row(
                "estimate", result.estimate, result.data_ci_low, result.data_ci_high, se_val, detail
            )
        ]

    if isinstance(result, SpectralProfile):
        k_items = ", ".join(
            f"top{k}={_fmt_float(v, 3)}" for k, v in result.top_k_variance_ratio.items() if k != 1
        )
        return [
            row(
                "participation_ratio",
                result.participation_ratio,
                detail=f"rank={result.rank}/{result.max_rank}",
            ),
            row("effective_dimension", result.effective_dimension),
            row("effective_rank", result.effective_rank),
            row("top1_variance_ratio", result.top1_variance_ratio, detail=k_items),
        ]

    if isinstance(result, RotationProfile):
        z_str = f"z={_fmt_float(result.z_score, 2)}" if np.isfinite(result.z_score) else ""
        return [
            row(
                "rotated_mean",
                result.rotated_mean,
                result.rotated_ci_low,
                result.rotated_ci_high,
                result.rotated_sd,
                f"observed={_fmt_float(result.observed)}, n={result.n_valid_rotations}",
            ),
            row("delta", result.delta, detail=z_str),
        ]

    if isinstance(result, PermutationNullResult):
        z_str = f"z={_fmt_float(result.z_score, 2)}, " if np.isfinite(result.z_score) else ""
        return [
            row(
                "null_mean",
                result.null_mean,
                result.null_ci_low,
                result.null_ci_high,
                result.null_sd,
                f"observed={_fmt_float(result.observed)}, n={result.n_valid_permutations}",
            ),
            row("excess", result.excess, detail=f"{z_str}p={_fmt_float(result.p_value, 4)}"),
            row("p_value", result.p_value, detail=f"n_perms={result.n_valid_permutations}"),
        ]

    if isinstance(result, SubsampleDiagnostic):
        detail = (
            f"converged={result.converged}, "
            f"bias_to_se={_fmt_float(result.bias_to_se, 2)}, "
            f"se_ratio={_fmt_float(result.se_ratio, 2)}"
        )
        return [row("convergence", result.estimate, se_or_sd=result.standard_error, detail=detail)]

    return [row("value", np.nan, detail=repr(result))]


def _format_result_line(name: str, result: Any) -> str:
    """Format a concise one-line summary for ``DiagnosticReport.summary``."""
    label = f"  {name:<26s}"
    if isinstance(result, StabilityResult):
        ci = _fmt_ci(result.data_ci_low, result.data_ci_high)
        extra = ""
        if result.n_valid_splits is not None:
            extra = (
                f" (MC SE={_fmt_float(result.monte_carlo_se)}, "
                f"partition SD={_fmt_float(result.partition_sd)})"
            )
        return f"{label}{_fmt_float(result.estimate)}{ci}{extra}"

    if isinstance(result, SpectralProfile):
        return (
            f"{label}PR={_fmt_float(result.participation_ratio, 2)}, "
            f"eff_dim={_fmt_float(result.effective_dimension, 2)}, "
            f"eff_rank={_fmt_float(result.effective_rank, 2)}, "
            f"rank={result.rank}/{result.max_rank}, "
            f"top1={_fmt_float(result.top1_variance_ratio, 3)}"
        )

    if isinstance(result, RotationProfile):
        ci = _fmt_ci(result.rotated_ci_low, result.rotated_ci_high)
        return (
            f"{label}obs={_fmt_float(result.observed)}, "
            f"rot={_fmt_float(result.rotated_mean)}{ci}, "
            f"delta={_fmt_float(result.delta)} (z={_fmt_float(result.z_score, 2)})"
        )

    if isinstance(result, PermutationNullResult):
        ci = _fmt_ci(result.null_ci_low, result.null_ci_high)
        return (
            f"{label}obs={_fmt_float(result.observed)}, "
            f"null={_fmt_float(result.null_mean)}{ci}, "
            f"p={_fmt_float(result.p_value, 4)} (z={_fmt_float(result.z_score, 2)})"
        )

    if isinstance(result, SubsampleDiagnostic):
        status = "converged" if result.converged else "NOT converged"
        return (
            f"{label}{status} (est={_fmt_float(result.estimate)}, "
            f"SE={_fmt_float(result.standard_error)}, "
            f"bias/SE={_fmt_float(result.bias_to_se, 2)})"
        )

    return f"{label}{result!r}"


@dataclass(frozen=True, eq=False)
class DiagnosticReport:
    """
    Structured multi-method diagnostic report returned by :func:`diagnostic_report`.

    Attributes
    ----------
    results : dict of {str: Any}
        Mapping from each executed method name to its structured result object
        (:class:`~shesha.StabilityResult`, :class:`~shesha.SpectralProfile`,
        :class:`~shesha.RotationProfile`,
        :class:`~shesha.PermutationNullResult`, or
        :class:`~shesha.SubsampleDiagnostic`).
    methods : tuple of str
        Names of the executed methods, in execution order.
    skipped : dict of {str: str}
        Methods automatically skipped in adaptive mode (for example
        ``lda_stability`` on multiclass labels or ``procrustes_similarity`` on
        mismatched feature dimensions) mapped to the reason.
    warnings : tuple of str
        Aggregated estimability and calibration warnings from all executed
        methods, prefixed with ``"[<method>] "``.
    metadata : dict
        Input shapes, configuration, derived seeds, and package version.
    """

    results: Dict[str, Any]
    methods: Tuple[str, ...]
    skipped: Dict[str, str] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return (
            _same_value(self.results, other.results)
            and self.methods == other.methods
            and _same_value(self.skipped, other.skipped)
            and self.warnings == other.warnings
            and _same_value(self.metadata, other.metadata)
        )

    def __getitem__(self, key: str) -> Any:
        return self.results[key]

    def __contains__(self, key: object) -> bool:
        return key in self.results

    def __str__(self) -> str:
        return self.summary()

    @property
    def feature_split(self) -> Optional[StabilityResult]:
        """Feature-split stability result, if computed."""
        return self.results.get("feature_split")

    @property
    def spectral_profile(self) -> Optional[SpectralProfile]:
        """Spectral profile result, if computed."""
        return self.results.get("spectral_profile")

    @property
    def rotation_profile(self) -> Optional[RotationProfile]:
        """Rotation profile result, if computed."""
        return self.results.get("rotation_profile")

    @property
    def feature_permutation_null(self) -> Optional[PermutationNullResult]:
        """Feature permutation null result, if computed."""
        return self.results.get("feature_permutation_null")

    @property
    def subsample_convergence(self) -> Optional[SubsampleDiagnostic]:
        """Subsample convergence diagnostic, if computed."""
        return self.results.get("subsample_convergence")

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the report."""
        return {
            "methods": list(self.methods),
            "results": {name: _serialize_result(res) for name, res in self.results.items()},
            "skipped": dict(self.skipped),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """
        Return a tidy ``pandas.DataFrame`` summarizing all executed methods.

        Columns are ``category``, ``method``, ``metric``, ``value``,
        ``ci_low``, ``ci_high``, ``se_or_sd``, and ``detail``.
        """
        rows: List[Dict[str, Any]] = []
        for name in self.methods:
            rows.extend(_result_rows(name, self.results[name]))
        if not rows:
            return pd.DataFrame(columns=_DF_COLUMNS)
        return pd.DataFrame(rows, columns=_DF_COLUMNS)

    def summary(self) -> str:
        """Return a formatted plain-text summary of the diagnostic report."""
        x_shape = self.metadata.get("x_shape")
        header_parts = [f"X: {x_shape[0]}x{x_shape[1]}"] if x_shape else []
        n_classes = self.metadata.get("n_classes")
        if n_classes is not None:
            noun = "class" if n_classes == 1 else "classes"
            header_parts.append(f"y: {n_classes} {noun}")
        y_shape = self.metadata.get("y_shape")
        if y_shape is not None:
            header_parts.append(f"Y: {y_shape[0]}x{y_shape[1]}")
        header = "Shesha Diagnostic Report"
        if header_parts:
            header += f" ({', '.join(header_parts)})"

        lines = [header, "=" * len(header)]
        for category, title in _CATEGORY_LABELS:
            cat_methods = [m for m in self.methods if _METHOD_CATEGORY.get(m) == category]
            if not cat_methods:
                continue
            lines.append(f"\n{title}:")
            for name in cat_methods:
                lines.append(_format_result_line(name, self.results[name]))

        if self.skipped:
            lines.append("\nSkipped:")
            for name, reason in self.skipped.items():
                lines.append(f"  {name:<26s}{reason}")

        if self.warnings:
            lines.append(f"\nWarnings ({len(self.warnings)}):")
            for note in self.warnings:
                lines.append(f"  - {note}")

        return "\n".join(lines)


def _validate_method_kwargs(
    method_kwargs: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    if method_kwargs is None:
        return {}
    if not isinstance(method_kwargs, dict):
        raise ValueError("method_kwargs must be a dict mapping method names to option dicts")
    validated: Dict[str, Dict[str, Any]] = {}
    for name, opts in method_kwargs.items():
        if name not in AVAILABLE_METHODS:
            raise ValueError(
                f"Unknown method in method_kwargs: {name!r}. "
                f"Available methods: {', '.join(AVAILABLE_METHODS)}"
            )
        if not isinstance(opts, dict):
            raise ValueError(f"method_kwargs[{name!r}] must be a dict, got {type(opts).__name__}")
        if "return_type" in opts:
            raise ValueError("method_kwargs cannot override 'return_type'")
        validated[name] = dict(opts)
    return validated


def _resolve_preset_methods(
    preset: Optional[str],
    include_convergence: bool,
    X_arr: np.ndarray,
    y_arr: Optional[np.ndarray],
    Y_arr: Optional[np.ndarray],
) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Resolve adaptive preset methods (None, 'fast', or 'all') and skipped entries."""
    skipped: Dict[str, str] = {}
    selected: List[str] = list(UNSUPERVISED_FAST if preset == "fast" else UNSUPERVISED_DEFAULT)
    if include_convergence or preset == "all":
        selected.append("subsample_convergence")
    if y_arr is not None:
        selected.extend(["variance_ratio", "supervised_alignment", "class_separation_ratio"])
        n_classes = int(np.unique(y_arr).size)
        if n_classes == 2:
            selected.append("lda_stability")
        else:
            skipped["lda_stability"] = f"Requires exactly 2 classes (got {n_classes})."
    if Y_arr is not None:
        selected.extend(["rdm_similarity", "rdm_drift", "cka_linear", "cka_debiased"])
        if X_arr.shape == Y_arr.shape:
            selected.append("procrustes_similarity")
        else:
            reason = f"Requires identical shapes (X is {X_arr.shape}, Y is {Y_arr.shape})."
            skipped["procrustes_similarity"] = reason
    return tuple(selected), skipped


def _validate_requested_method(
    name: Any,
    y_arr: Optional[np.ndarray],
    Y_arr: Optional[np.ndarray],
) -> str:
    """Validate a single explicit method name against available methods and inputs."""
    if not isinstance(name, str):
        raise ValueError(f"Method names must be strings, got {name!r}")
    if name in DEPRECATED_METHODS:
        raise ValueError(
            f"{name!r} is deprecated and excluded from diagnostic_report; "
            f"use {DEPRECATED_METHODS[name]} instead."
        )
    if name not in AVAILABLE_METHODS:
        raise ValueError(
            f"Unknown method: {name!r}. "
            f"Use a preset ({', '.join(METHOD_PRESETS)}) or methods from: "
            f"{', '.join(AVAILABLE_METHODS)}"
        )
    if name in SUPERVISED_METHODS and y_arr is None:
        raise ValueError(f"Method {name!r} requires labels 'y'")
    if name in PAIRED_METHODS and Y_arr is None:
        raise ValueError(f"Method {name!r} requires comparison matrix 'Y'")
    return name


def _resolve_methods(
    methods: Optional[Union[str, Sequence[str]]],
    include_convergence: bool,
    X_arr: np.ndarray,
    y_arr: Optional[np.ndarray],
    Y_arr: Optional[np.ndarray],
) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Resolve the ordered list of methods to run and any adaptively skipped ones."""
    if methods is None or (isinstance(methods, str) and methods in METHOD_PRESETS):
        return _resolve_preset_methods(methods, include_convergence, X_arr, y_arr, Y_arr)

    if isinstance(methods, str):
        requested: Tuple[Any, ...] = (methods,)
    else:
        try:
            requested = tuple(methods)
        except TypeError:
            raise ValueError(
                f"methods must be a preset name or sequence of method names, got {methods!r}"
            ) from None
    if not requested:
        raise ValueError("methods must not be empty")

    deduped = list(dict.fromkeys(_validate_requested_method(m, y_arr, Y_arr) for m in requested))
    if include_convergence and "subsample_convergence" not in deduped:
        deduped.append("subsample_convergence")
    return tuple(deduped), {}


def _spawn_method_seeds(
    seed: Optional[int], method_names: Sequence[str]
) -> Dict[str, Optional[int]]:
    if seed is None:
        return {name: None for name in method_names}
    children = np.random.SeedSequence(seed).spawn(len(method_names))
    return {
        name: int(child.generate_state(1, dtype=np.uint32)[0])
        for name, child in zip(method_names, children)
    }


def _run_method(
    name: str,
    X: np.ndarray,
    y: Optional[np.ndarray],
    Y: Optional[np.ndarray],
    *,
    method_seed: Optional[int],
    config: Dict[str, Any],
    overrides: Dict[str, Any],
) -> Any:
    """Dispatch a single diagnostic method with merged defaults and overrides."""
    verbose = config["verbose"]
    ci = config["ci"]
    n_bootstrap_ci = config["n_bootstrap_ci"]

    if name == "feature_split":
        kw = {
            "n_splits": config["n_splits"],
            "metric": config["metric"],
            "seed": method_seed,
            "max_samples": config["max_samples"],
            "n_bootstrap_ci": n_bootstrap_ci,
            "ci": ci,
            "nan_policy": config["nan_policy"],
            "verbose": verbose,
            **overrides,
            "return_type": "result",
        }
        return feature_split(X, **kw)

    if name == "spectral_profile":
        return spectral_profile(X, **overrides)

    if name == "participation_ratio":
        kw = {
            "n_bootstrap_ci": n_bootstrap_ci,
            "ci": ci,
            "seed": method_seed,
            "verbose": verbose,
            **overrides,
            "return_type": "result",
        }
        return participation_ratio(X, **kw)

    if name == "rotation_profile":
        kw = {
            "n_rotations": config["n_rotations"],
            "n_splits": config["n_splits"],
            "metric": config["metric"],
            "seed": method_seed,
            "max_samples": config["max_samples"],
            "nan_policy": config["nan_policy"],
            "ci": ci,
            "verbose": verbose,
            **overrides,
        }
        return rotation_profile(X, **kw)

    if name == "feature_permutation_null":
        kw = {
            "n_permutations": config["n_permutations"],
            "n_splits": config["n_splits"],
            "metric": config["metric"],
            "seed": method_seed,
            "max_samples": config["max_samples"],
            "nan_policy": config["nan_policy"],
            "ci": ci,
            "verbose": verbose,
            **overrides,
        }
        return feature_permutation_null(X, **kw)

    if name == "subsample_convergence":
        kw = {
            "n_resamples": config["n_convergence_resamples"],
            "resample_seed": method_seed,
            "verbose": verbose,
            "n_splits": config["n_splits"],
            "metric": config["metric"],
            "seed": method_seed,
            "max_samples": config["max_samples"],
            "nan_policy": config["nan_policy"],
            **overrides,
        }
        return subsample_convergence(feature_split, X, **kw)

    return _run_supervised_or_paired(
        name, X, y, Y, method_seed=method_seed, config=config, overrides=overrides
    )


def _run_supervised_or_paired(
    name: str,
    X: np.ndarray,
    y: Optional[np.ndarray],
    Y: Optional[np.ndarray],
    *,
    method_seed: Optional[int],
    config: Dict[str, Any],
    overrides: Dict[str, Any],
) -> Any:
    """Dispatch supervised (``X, y``) or paired (``X, Y``) diagnostic methods."""
    base = {
        "n_bootstrap_ci": config["n_bootstrap_ci"],
        "ci": config["ci"],
        "seed": method_seed,
        "verbose": config["verbose"],
    }
    if name == "variance_ratio":
        return variance_ratio(X, y, **{**base, **overrides, "return_type": "result"})

    if name == "supervised_alignment":
        max_samples = config["max_samples"]
        sa_max = max(X.shape[0], 1) if max_samples is None else min(max_samples, 300)
        kw = {
            **base,
            "metric": config["metric"],
            "max_samples": sa_max,
            **overrides,
            "return_type": "result",
        }
        return supervised_alignment(X, y, **kw)

    if name == "class_separation_ratio":
        return class_separation_ratio(X, y, **{**base, **overrides, "return_type": "result"})

    if name == "lda_stability":
        return lda_stability(X, y, **{**base, **overrides, "return_type": "result"})

    rdm_base = {
        **base,
        "metric": config["metric"],
        "nan_policy": config["nan_policy"],
        **overrides,
        "return_type": "result",
    }
    if name == "rdm_similarity":
        return rdm_similarity(X, Y, **rdm_base)
    if name == "rdm_drift":
        return rdm_drift(X, Y, **rdm_base)
    if name == "replicate_stability":
        return replicate_stability(X, Y, **rdm_base)
    if name == "cka_linear":
        return cka_linear(X, Y, **{**base, **overrides, "return_type": "result"})
    if name == "cka_debiased":
        return cka_debiased(X, Y, **{**base, **overrides, "return_type": "result"})
    if name == "procrustes_similarity":
        return procrustes_similarity(X, Y, **{**base, **overrides, "return_type": "result"})
    raise ValueError(f"Unknown method: {name!r}")


def diagnostic_report(
    X: ArrayLike2D,
    y: Optional[Sequence] = None,
    Y: Optional[ArrayLike2D] = None,
    *,
    methods: Optional[Union[str, Sequence[str]]] = None,
    include_convergence: bool = False,
    n_splits: int = 30,
    n_rotations: int = 10,
    n_permutations: int = 50,
    n_convergence_resamples: int = 40,
    metric: Literal["cosine", "correlation"] = "cosine",
    max_samples: Optional[int] = 1600,
    nan_policy: Literal["raise", "omit", "propagate", "replace"] = "raise",
    n_bootstrap_ci: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    method_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    verbose: bool = False,
) -> DiagnosticReport:
    """
    Run a coordinated suite of Shesha diagnostics in a single call.

    Adapts automatically to the supplied inputs when ``methods`` is None:

    - Always evaluates unsupervised geometry on ``X``:
      :func:`~shesha.feature_split`, :func:`~shesha.spectral_profile`,
      :func:`~shesha.rotation_profile`, and
      :func:`~shesha.feature_permutation_null`.
    - When class labels ``y`` are provided, also runs supervised metrics:
      :func:`~shesha.variance_ratio`, :func:`~shesha.supervised_alignment`,
      :func:`~shesha.class_separation_ratio`, and (for binary labels)
      :func:`~shesha.lda_stability`.
    - When a second representation ``Y`` is provided, also runs paired
      comparison metrics: :func:`~shesha.rdm_similarity`,
      :func:`~shesha.rdm_drift`, :func:`~shesha.sim.cka_linear`,
      :func:`~shesha.sim.cka_debiased`, and (when ``X`` and ``Y`` share shape)
      :func:`~shesha.sim.procrustes_similarity`.

    Set ``include_convergence=True`` or ``methods="all"`` to also run
    :func:`~shesha.subsample_convergence` on ``feature_split``, or pass
    ``methods="fast"`` to skip ``rotation_profile`` and
    ``feature_permutation_null``.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
        Primary representation matrix of shape (n_samples, n_features).
    y : array-like or pd.Series, optional
        Class labels of shape (n_samples,). Enables supervised diagnostics.
    Y : np.ndarray or pd.DataFrame, optional
        Second representation matrix of shape (n_samples, n_features_y) for
        paired similarity and drift diagnostics.
    methods : {'fast', 'all'} or sequence of str, optional
        Presets or explicit list of method names from
        :data:`AVAILABLE_METHODS`. Default (None) runs the adaptive geometry
        suite.
    include_convergence : bool, default=False
        If True, append :func:`~shesha.subsample_convergence` on
        ``feature_split`` to the report.
    n_splits : int, default=30
        Feature splits for ``feature_split``, ``rotation_profile``,
        ``feature_permutation_null``, and ``subsample_convergence``.
    n_rotations : int, default=10
        Random orthogonal rotations for ``rotation_profile``.
    n_permutations : int, default=50
        Column permutations for ``feature_permutation_null``.
    n_convergence_resamples : int, default=40
        Subsamples per fraction for ``subsample_convergence``.
    metric : {'cosine', 'correlation'}, default='cosine'
        Distance metric passed to RDM-based methods.
    max_samples : int, optional, default=1600
        Subsample cap for ``feature_split``, ``rotation_profile``,
        ``feature_permutation_null``, and ``subsample_convergence``.
    nan_policy : {'raise', 'omit', 'propagate', 'replace'}, default='raise'
        Undefined-distance handling passed to RDM-based methods.
    n_bootstrap_ci : int, optional
        If provided, compute structured ``StabilityResult`` data intervals for
        every metric that supports ``n_bootstrap_ci``.
    ci : float, default=0.95
        Confidence / quantile interval level.
    seed : int, optional
        Master random seed. Each executed method receives an independent
        deterministic child seed derived via ``np.random.SeedSequence``.
    method_kwargs : dict of {str: dict}, optional
        Per-method keyword overrides, e.g.
        ``{"spectral_profile": {"top_k": (1, 3, 10)}}``.
    verbose : bool, default=False
        If True, print per-method progress and forward ``verbose=True`` to
        underlying estimators.

    Returns
    -------
    DiagnosticReport
        Frozen report dataclass with ``.results``, ``.summary()``,
        ``.to_dataframe()``, ``.to_dict()``, ``.skipped``, and aggregated
        ``.warnings``.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((100, 4)) @ rng.standard_normal((4, 32))
    >>> report = diagnostic_report(X, seed=0)
    >>> print(report.summary())
    >>> df = report.to_dataframe()

    >>> # Fast preset with labels and comparison representation
    >>> y = np.repeat([0, 1], 50)
    >>> Y = X + 0.2 * rng.standard_normal(X.shape)
    >>> report = diagnostic_report(X, y=y, Y=Y, methods="fast", seed=0)
    >>> report["cka_linear"].estimate
    """
    validate_bool(include_convergence, "include_convergence")
    validate_positive_int(n_splits, "n_splits")
    validate_positive_int(n_rotations, "n_rotations")
    validate_positive_int(n_permutations, "n_permutations")
    validate_positive_int(n_convergence_resamples, "n_convergence_resamples", minimum=2)
    validate_rdm_metric(metric, ("cosine", "correlation"))
    validate_positive_int(max_samples, "max_samples", allow_none=True)
    validate_nan_policy(nan_policy)
    validate_positive_int(n_bootstrap_ci, "n_bootstrap_ci", allow_none=True)
    validate_ci(ci)
    validate_positive_int(seed, "seed", minimum=0, allow_none=True)
    seed = None if seed is None else int(seed)
    validate_bool(verbose, "verbose")
    overrides_map = _validate_method_kwargs(method_kwargs)

    X_arr = as_2d_array(X, "X")
    y_arr = as_label_array(y, X_arr.shape[0], "y") if y is not None else None
    Y_arr = as_2d_array(Y, "Y") if Y is not None else None
    if Y_arr is not None:
        validate_paired_samples(X_arr, Y_arr)

    selected, skipped = _resolve_methods(methods, include_convergence, X_arr, y_arr, Y_arr)
    method_seeds = _spawn_method_seeds(seed, selected)
    config = {
        "n_splits": n_splits,
        "n_rotations": n_rotations,
        "n_permutations": n_permutations,
        "n_convergence_resamples": n_convergence_resamples,
        "metric": metric,
        "max_samples": max_samples,
        "nan_policy": nan_policy,
        "n_bootstrap_ci": n_bootstrap_ci,
        "ci": ci,
        "verbose": verbose,
    }

    results: Dict[str, Any] = {}
    warnings_list: List[str] = []
    total = len(selected)
    for idx, name in enumerate(selected, start=1):
        start = time.perf_counter()
        if verbose:
            print(f"[report] ({idx}/{total}) running {name}...", flush=True)
        res = _run_method(
            name,
            X_arr,
            y_arr,
            Y_arr,
            method_seed=method_seeds[name],
            config=config,
            overrides=overrides_map.get(name, {}),
        )
        results[name] = res
        for note in getattr(res, "warnings", ()):
            warnings_list.append(f"[{name}] {note}")
        if verbose:
            elapsed = time.perf_counter() - start
            print(f"[report] ({idx}/{total}) {name} done ({elapsed:.2f}s)", flush=True)

    metadata = result_metadata(
        "diagnostic_report",
        methods=list(selected),
        seed=seed,
        method_seeds=dict(method_seeds),
        metric=metric,
        nan_policy=nan_policy,
        n_splits=n_splits,
        n_rotations=n_rotations,
        n_permutations=n_permutations,
        n_convergence_resamples=n_convergence_resamples,
        max_samples=max_samples,
        n_bootstrap_ci=n_bootstrap_ci,
        ci=ci,
        x_shape=list(X_arr.shape),
        y_shape=list(Y_arr.shape) if Y_arr is not None else None,
        n_classes=int(np.unique(y_arr).size) if y_arr is not None else None,
    )
    return DiagnosticReport(
        results=results,
        methods=selected,
        skipped=skipped,
        warnings=tuple(warnings_list),
        metadata=metadata,
    )
