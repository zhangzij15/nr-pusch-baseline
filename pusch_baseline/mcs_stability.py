"""Windowed MCS and BLER diagnostics for online link adaptation."""

from collections.abc import Sequence
from math import fsum, isclose, isfinite
from numbers import Real


def _is_bool_flag(value: object) -> bool:
    return type(value) is bool or (
        type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_")
    )


def _is_finite_scalar(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(float(value))
    except OverflowError:
        return False


def assess_mcs_stability(
    samples: Sequence[tuple[int, bool]],
    *,
    window_tb: int,
    target_bler: float,
    bler_tolerance: float,
    max_mcs_spread: float | None,
) -> dict:
    """Assess the three most recent disjoint windows of (scheduled MCS, failed TB)."""
    if type(window_tb) is not int or window_tb < 1:
        raise ValueError("window_tb must be a positive integer")
    if not _is_finite_scalar(target_bler) or not 0 < target_bler < 1:
        raise ValueError("target_bler must be a finite number in (0, 1)")
    if not _is_finite_scalar(bler_tolerance) or bler_tolerance < 0:
        raise ValueError("bler_tolerance must be a finite nonnegative number")
    if max_mcs_spread is not None and (not _is_finite_scalar(max_mcs_spread) or max_mcs_spread < 0):
        raise ValueError("max_mcs_spread must be None or a finite nonnegative number")
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes, bytearray)):
        raise ValueError("samples must be a sequence of (mcs, failed) pairs")

    validated: list[tuple[float, bool]] = []
    for sample in samples:
        if isinstance(sample, (str, bytes, bytearray)) or not isinstance(sample, Sequence) or len(sample) != 2:
            raise ValueError("Each sample must be a (mcs, failed) pair")
        mcs, failed = sample
        if not _is_finite_real(mcs):
            raise ValueError("Each sample MCS must be a finite real number")
        if not _is_bool_flag(failed):
            raise ValueError("Each sample failed flag must be a boolean")
        validated.append((float(mcs), bool(failed)))

    required_tb = 3 * window_tb
    if len(validated) < required_tb:
        return {
            "stable": False,
            "status": "insufficient_samples",
            "window_tb": window_tb,
            "windows": [],
            "mcs_spread": None,
            "pooled_bler": None,
        }

    recent = validated[-required_tb:]
    windows = []
    total_errors = 0
    for start in range(0, required_tb, window_tb):
        window = recent[start:start + window_tb]
        errors = sum(failed for _, failed in window)
        total_errors += errors
        mcs_values = [mcs for mcs, _ in window]
        mean_mcs = float(sum(mcs_values) / window_tb)
        if not isfinite(mean_mcs):
            mean_mcs = float(fsum(mcs / window_tb for mcs in mcs_values))
        windows.append({
            "mean_mcs": mean_mcs,
            "bler": errors / window_tb,
        })

    means = [window["mean_mcs"] for window in windows]
    mcs_spread = max(means) - min(means)
    if not isfinite(mcs_spread):
        raise ValueError("MCS spread overflowed to a non-finite value")
    pooled_bler = total_errors / required_tb
    bler_deviation = abs(pooled_bler - target_bler)
    if max_mcs_spread is not None and mcs_spread > max_mcs_spread and not isclose(mcs_spread, max_mcs_spread):
        status = "mcs_drift"
    elif bler_deviation > bler_tolerance and not isclose(bler_deviation, bler_tolerance):
        status = "bler_outside_window"
    else:
        status = "stable"

    return {
        "stable": status == "stable",
        "status": status,
        "window_tb": window_tb,
        "windows": windows,
        "mcs_spread": mcs_spread,
        "pooled_bler": pooled_bler,
    }
