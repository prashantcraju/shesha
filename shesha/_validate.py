"""
Shared input validation and NaN-policy helpers.

These helpers raise on invalid configuration. Valid-but-unestimable data
(for example too few samples) is left to the caller to return NaN.
"""

import warnings
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal


ArrayLike2D = Union[np.ndarray, pd.DataFrame]
NanPolicy = Literal["replace", "raise", "omit", "propagate"]

NAN_POLICIES = ("replace", "raise", "omit", "propagate")
NAN_REPLACE_FILL = 1.0
NAN_REPLACE_WARNING = (
    "Undefined distances were replaced with 1.0 (nan_policy='replace'). "
    "This treats undefined pairs as maximally dissimilar and can invent "
    "structure. Prefer nan_policy='omit' or 'propagate'."
)


def _dataframe_to_2d_float(df: pd.DataFrame, name: str) -> np.ndarray:
    """Convert a numeric DataFrame to a 2-D float64 array positionally."""
    bad_cols = [
        col
        for col, dtype in zip(df.columns, df.dtypes)
        if not (
            (pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype))
            and not pd.api.types.is_complex_dtype(dtype)
        )
    ]
    if bad_cols:
        preview = ", ".join(repr(col) for col in bad_cols[:5])
        suffix = f" (and {len(bad_cols) - 5} more)" if len(bad_cols) > 5 else ""
        raise ValueError(f"{name} contains non-numeric column(s): {preview}{suffix}")
    return np.ascontiguousarray(df.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def as_2d_array(
    X,
    name: str = "X",
    *,
    require_finite: bool = True,
) -> np.ndarray:
    """Convert ``X`` (array-like or numeric DataFrame) to a finite 2-D float64 array."""
    if isinstance(X, pd.DataFrame):
        array = _dataframe_to_2d_float(X, name)
    elif isinstance(X, pd.Series):
        raise ValueError(f"{name} must be a 2-dimensional array, got shape {X.shape}")
    else:
        array = np.asarray(X, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-dimensional array, got shape {array.shape}")
    if require_finite and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _is_missing_scalar(value: object) -> bool:
    """Return True if a single label/identifier value is None, NaN, pd.NA, or NaT."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    if isinstance(value, tuple):
        return any(_is_missing_scalar(part) for part in value)
    return False


def _validate_no_missing(raw, array: np.ndarray, name: str) -> None:
    """Reject missing values (None, NaN, pd.NA, NaT) in 1-D label/ID sequences."""
    if isinstance(raw, pd.MultiIndex):
        has_missing = any(
            bool(pd.isna(raw.get_level_values(level)).any()) for level in range(raw.nlevels)
        )
    elif isinstance(raw, (pd.Series, pd.Index)):
        has_missing = bool(pd.isna(raw).any())
        if not has_missing and array.dtype == object:
            has_missing = any(_is_missing_scalar(item) for item in array.tolist())
    elif isinstance(raw, (list, tuple)):
        has_missing = any(_is_missing_scalar(item) for item in raw)
    elif array.dtype.kind in ("i", "u", "b", "U", "S"):
        has_missing = False
    elif array.dtype.kind in ("f", "c", "m", "M"):
        has_missing = bool(pd.isna(array).any())
    else:
        has_missing = any(_is_missing_scalar(item) for item in array.tolist())
    if has_missing:
        raise ValueError(f"{name} must not contain missing values")


def as_label_array(y, n_samples: int, name: str = "y") -> np.ndarray:
    """Convert labels (array-like or pandas Series) to a 1-D array matching ``n_samples``."""
    if isinstance(y, pd.DataFrame):
        raise ValueError(f"{name} must be a 1-dimensional array, got shape {y.shape}")
    if isinstance(y, (pd.Series, pd.Index)):
        labels = y.to_numpy()
    else:
        labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError(f"{name} must be a 1-dimensional array, got shape {labels.shape}")
    _validate_no_missing(y, labels, name)
    if labels.shape[0] != n_samples:
        raise ValueError(
            f"{name} length ({labels.shape[0]}) must match number of samples ({n_samples})"
        )
    return labels


def as_resample_array(arg, name: str = "input") -> np.ndarray:
    """Convert a DataFrame, Series, Index, or array-like to a row-indexable ndarray."""
    if isinstance(arg, pd.DataFrame):
        return _dataframe_to_2d_float(arg, name)
    if isinstance(arg, (pd.Series, pd.Index)):
        return arg.to_numpy()
    return np.asarray(arg)


def validate_class_counts(y: np.ndarray, minimum: int = 2) -> None:
    """Require at least ``minimum`` observations in every represented class."""
    classes, counts = np.unique(y, return_counts=True)
    too_small = classes[counts < minimum]
    if too_small.size:
        details = ", ".join(
            f"{label!r} ({int(count)})"
            for label, count in zip(classes[counts < minimum], counts[counts < minimum])
        )
        raise ValueError(
            f"Each class must contain at least {minimum} observations; too small: {details}"
        )


def validate_paired_samples(
    X: np.ndarray, Y: np.ndarray, names: Tuple[str, str] = ("X", "Y")
) -> None:
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"{names[0]} and {names[1]} must have the same number of samples: "
            f"{names[0]} has {X.shape[0]}, {names[1]} has {Y.shape[0]}"
        )


def _as_id_array(ids, n_samples: int, name: str) -> np.ndarray:
    if isinstance(ids, pd.DataFrame):
        raise ValueError(f"{name} must be a 1-dimensional array, got shape {ids.shape}")
    if isinstance(ids, (pd.Series, pd.Index)):
        arr = ids.to_numpy()
    else:
        arr = np.asarray(ids)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-dimensional array, got shape {arr.shape}")
    _validate_no_missing(ids, arr, name)
    if arr.shape[0] != n_samples:
        raise ValueError(
            f"{name} length ({arr.shape[0]}) must match number of samples ({n_samples})"
        )
    if len(set(arr.tolist())) != arr.shape[0]:
        raise ValueError(f"{name} must not contain duplicate identifiers")
    return arr


def align_paired_ids(
    X_a: np.ndarray,
    X_b: np.ndarray,
    ids_a=None,
    ids_b=None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Align ``X_b`` rows to ``X_a`` rows by sample identifier.

    Without identifiers, rows are assumed to correspond and only the sample
    counts are checked. With identifiers, both sets must be unique and
    identical; ``X_b`` is reordered to follow ``ids_a``.
    """
    if ids_a is None and ids_b is None:
        validate_paired_samples(X_a, X_b, names=("X_a", "X_b"))
        return X_a, X_b, None
    if ids_a is None or ids_b is None:
        raise ValueError("ids_a and ids_b must be provided together")

    ids_a = _as_id_array(ids_a, X_a.shape[0], "ids_a")
    ids_b = _as_id_array(ids_b, X_b.shape[0], "ids_b")
    position_b = {key: index for index, key in enumerate(ids_b.tolist())}
    only_a = [key for key in ids_a.tolist() if key not in position_b]
    n_only_b = len(ids_b) - (len(ids_a) - len(only_a))
    if only_a or n_only_b:
        raise ValueError(
            "ids_a and ids_b must contain the same identifiers: "
            f"{len(only_a)} only in ids_a, {n_only_b} only in ids_b"
        )
    order = np.array([position_b[key] for key in ids_a.tolist()], dtype=int)
    return X_a, X_b[order], ids_a


def resolve_positions(selection, ids: Optional[np.ndarray], n_samples: int, name: str):
    """Map identifiers (or integer row indices when ``ids`` is None) to rows."""
    if isinstance(selection, pd.DataFrame):
        raise ValueError(f"{name} must be a non-empty 1-dimensional sequence")
    raw_selection = selection
    if isinstance(selection, (pd.Series, pd.Index)):
        selection = selection.to_numpy()
    else:
        selection = np.asarray(selection)
    if selection.ndim != 1 or selection.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-dimensional sequence")
    _validate_no_missing(raw_selection, selection, name)
    if ids is not None:
        lookup = {key: index for index, key in enumerate(ids.tolist())}
        missing = [key for key in selection.tolist() if key not in lookup]
        if missing:
            raise ValueError(f"{name} contains {len(missing)} unknown identifier(s): {missing[:5]}")
        positions = np.array([lookup[key] for key in selection.tolist()], dtype=int)
    else:
        if not np.issubdtype(selection.dtype, np.integer):
            raise ValueError(
                f"{name} must be integer row indices when ids_a/ids_b are not provided"
            )
        positions = selection.astype(int)
        if positions.min() < 0 or positions.max() >= n_samples:
            raise ValueError(f"{name} indices must be in [0, {n_samples})")
    if np.unique(positions).size != positions.size:
        raise ValueError(f"{name} must not contain duplicates")
    return positions


def validate_bool(value: object, name: str) -> bool:
    """Require an explicit boolean value."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return bool(value)


def validate_metric(metric: str, allowed: Sequence[str], name: str = "metric") -> None:
    if metric not in allowed:
        allowed_str = ", ".join(repr(item) for item in allowed)
        raise ValueError(f"Unknown {name}: {metric!r}. Use one of: {allowed_str}")


def validate_positive_int(
    value: Optional[int],
    name: str,
    *,
    minimum: int = 1,
    allow_none: bool = False,
) -> None:
    if value is None:
        if allow_none:
            return
        raise ValueError(f"{name} is required")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def validate_positive_float(value: float, name: str, *, allow_zero: bool = False) -> None:
    """Require a finite positive numeric value."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}") from None
    valid = np.isfinite(numeric) and (numeric >= 0.0 if allow_zero else numeric > 0.0)
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number, got {value!r}")


def validate_fraction(value: float, name: str, *, open_low: bool = True) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric, got {value!r}") from None
    if open_low:
        ok = 0.0 < numeric <= 1.0
        interval = "(0, 1]"
    else:
        ok = 0.0 <= numeric <= 1.0
        interval = "[0, 1]"
    if not ok:
        raise ValueError(f"{name} must be in {interval}, got {value!r}")


def validate_ci(ci: float) -> None:
    if isinstance(ci, (bool, np.bool_)):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")
    try:
        numeric = float(ci)
    except (TypeError, ValueError):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}") from None
    if not (0.0 < numeric < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")


def validate_nan_policy(nan_policy: str) -> None:
    if nan_policy not in NAN_POLICIES:
        allowed_str = ", ".join(repr(item) for item in NAN_POLICIES)
        raise ValueError(f"Unknown nan_policy: {nan_policy!r}. Use one of: {allowed_str}")


def apply_nan_policy(
    *arrays: np.ndarray,
    nan_policy: str = "raise",
    fill_value: float = NAN_REPLACE_FILL,
) -> Union[Tuple[np.ndarray, ...], None]:
    """
    Apply ``nan_policy`` to one or more aligned condensed distance arrays.

    Returns the processed arrays. For ``omit``, corresponding undefined
    entries are dropped from every array. Returns ``None`` when ``propagate``
    is requested and any entry is undefined, signalling that the caller's
    entire result must be NaN.
    """
    validate_nan_policy(nan_policy)
    processed = [np.asarray(array, dtype=np.float64) for array in arrays]
    if not processed:
        return tuple()

    nan_mask = np.zeros(processed[0].shape, dtype=bool)
    for array in processed:
        if array.shape != processed[0].shape:
            raise ValueError("All arrays passed to apply_nan_policy must have the same shape")
        nan_mask |= ~np.isfinite(array)

    if not nan_mask.any():
        return tuple(processed)

    if nan_policy == "raise":
        n_undefined = int(np.sum(nan_mask))
        raise ValueError(
            f"Undefined distances encountered ({n_undefined} entries). "
            "This often occurs with zero or constant vectors under cosine or "
            "correlation distance. Pass nan_policy='omit', 'propagate', or "
            "'replace' to handle them."
        )

    if nan_policy == "replace":
        warnings.warn(NAN_REPLACE_WARNING, UserWarning, stacklevel=3)
        filled = [
            np.nan_to_num(array, nan=fill_value, posinf=fill_value, neginf=fill_value)
            for array in processed
        ]
        return tuple(filled)

    if nan_policy == "propagate":
        return None

    omitted = int(np.sum(nan_mask))
    warnings.warn(
        f"Omitted {omitted} undefined distance pair(s) (nan_policy='omit').",
        UserWarning,
        stacklevel=3,
    )
    keep = ~nan_mask
    return tuple(array[keep] for array in processed)
