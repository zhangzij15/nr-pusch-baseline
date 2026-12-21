"""Select a single-UE PUSCH grant using a measured uplink channel."""

from collections.abc import Iterable, Mapping
import math

import numpy as np


GrantKey = tuple[int, int, int]  # Rank, TPMI, MCS index
GrantCandidate = tuple[np.ndarray, int]  # TX-port-by-layer precoder, TB size in bits


def _is_finite_real(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, (np.integer, np.floating)):
        return bool(np.isfinite(value))
    return False


def _is_nonneg_int(value) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer)) and int(value) >= 0


def _checked_thresholds(thresholds: Mapping[int, float]) -> None:
    if not isinstance(thresholds, Mapping) or not thresholds:
        raise ValueError("Link adaptation needs at least one MCS threshold.")
    if not all(_is_nonneg_int(mcs) for mcs in thresholds.keys()):
        raise ValueError("Link adaptation MCS indices must be nonnegative integers.")
    if not all(_is_finite_real(threshold) for threshold in thresholds.values()):
        raise ValueError("Link adaptation MCS thresholds must be finite.")


def _checked_tb_size(tb_size) -> None:
    if not _is_finite_real(tb_size) or float(tb_size) < 0.0:
        raise ValueError("Link adaptation candidate TB size must be a finite nonnegative number.")


def select_mcs_for_precoder(
    spatial_key: tuple[int, int], sinr_db: float,
    candidates: Mapping[GrantKey, GrantCandidate],
    thresholds: Mapping[int, float], margin_db: float,
) -> GrantKey:
    """Update MCS with the latest feedback while retaining the SRS precoder."""
    if (
        not isinstance(spatial_key, tuple)
        or len(spatial_key) != 2
        or not _is_nonneg_int(spatial_key[0])
        or int(spatial_key[0]) < 1
        or not _is_nonneg_int(spatial_key[1])
    ):
        raise ValueError(f"Spatial key must be a (rank, tpmi) integer tuple, got {spatial_key!r}.")
    rank_i, tpmi_i = int(spatial_key[0]), int(spatial_key[1])
    _checked_thresholds(thresholds)
    if not _is_finite_real(sinr_db) or not _is_finite_real(margin_db):
        raise ValueError("MCS selection needs finite SINR and margin values.")
    for mcs in thresholds:
        cand_key = (rank_i, tpmi_i, int(mcs))
        _checked_tb_size(candidates[cand_key][1])
    return max(
        ((rank_i, tpmi_i, int(mcs)) for mcs, threshold in thresholds.items()
         if sinr_db >= threshold + margin_db),
        key=lambda key: (candidates[key][1], -key[2]),
        default=(rank_i, tpmi_i, int(min(thresholds))),
    )


_GRAM_ROUNDOFF_MARGIN = 1e3
_RESCALE_LOW = 1e-60
_RESCALE_HIGH = 1e60
_F64_TINY = float(np.finfo(np.float64).tiny)


def _prb_channel_modes(scaled_channel, prb, precoder, shrink_filter, *, return_log_modes: bool = False):
    """Recover poorly resolved Gram modes directly from a single PRB."""
    tones = scaled_channel[prb * 12:(prb + 1) * 12]
    h_flat = tones.reshape(-1, tones.shape[-1])
    if shrink_filter is None:
        projection = precoder
        proj_abs = np.abs(precoder)
    else:
        sf_h = shrink_filter.conj().T
        projection = sf_h @ precoder
        proj_abs = np.abs(sf_h) @ np.abs(precoder)
    effective = h_flat @ projection
    eff_abs = np.abs(h_flat) @ proj_abs
    # A short final PRB may have fewer observations than layers. Keep its null space.
    rows, layers = effective.shape
    if rows < layers:
        effective = np.pad(effective, ((0, layers - rows), (0, 0)))
        eff_abs = np.pad(eff_abs, ((0, layers - rows), (0, 0)))
    _, singular_values, vh = np.linalg.svd(effective, full_matrices=False)
    # Bound cancellation through both channel projection and SVD for each right
    # singular vector separately, preserving weak independent layers.
    scale = np.linalg.norm(eff_abs @ np.abs(vh).T, axis=0)
    singular_values[singular_values <= np.finfo(np.float64).eps * len(effective) * scale] = 0.0
    eigenvalues = singular_values**2 / len(tones)
    if not return_log_modes:
        return eigenvalues, vh
    pos = singular_values > 0.0
    safe_sv = np.where(pos, singular_values, 1.0)
    log_modes = np.where(pos, 2.0 * np.log(safe_sv) - math.log(len(tones)), -np.inf)
    return eigenvalues, vh, log_modes


def _scale_noise_variance(raw_noise: float, channel_scale: float, w_scale: float) -> float:
    """Compute raw_noise / (channel_scale * w_scale)^2 without 0/0 or inf/inf."""
    if channel_scale == 1.0 and w_scale == 1.0:
        return raw_noise
    if channel_scale == 1.0:
        return (raw_noise / w_scale) / w_scale
    if w_scale == 1.0:
        return (raw_noise / channel_scale) / channel_scale
    if (channel_scale > 1.0) != (w_scale > 1.0):
        combined = channel_scale * w_scale
        return (raw_noise / combined) / combined
    return (((raw_noise / channel_scale) / channel_scale) / w_scale) / w_scale


def _normalize_precoder_batch(
    precoders: list[np.ndarray],
    noise_variance: float,
    *,
    raw_noise_variance: float | None = None,
    channel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate finiteness and rescale extreme precoders into [1e-60, 1e60]."""
    w = np.ascontiguousarray(precoders, dtype=np.complex128)
    real_view = w.view(np.float64).reshape(len(precoders), -1)
    lo = real_view.min(axis=1)
    hi = real_view.max(axis=1)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Link adaptation precoder matrices must contain only finite values.")
    scales = np.maximum(np.abs(lo), np.abs(hi))
    need_scale = (scales > _RESCALE_HIGH) | ((scales > 0.0) & (scales < _RESCALE_LOW))
    eff_noise = np.full(len(precoders), float(noise_variance), dtype=np.float64)
    w_scales = np.ones(len(precoders), dtype=np.float64)
    if need_scale.any():
        w = w.copy()
        w_real = w.view(np.float64).reshape(len(precoders), -1)
        base_noise = float(noise_variance if raw_noise_variance is None else raw_noise_variance)
        base_ch_scale = 1.0 if raw_noise_variance is None else float(channel_scale)
        for idx in np.flatnonzero(need_scale):
            s = float(scales[idx])
            w_real[idx] /= s
            w_scales[idx] = s
            eff_noise[idx] = _scale_noise_variance(base_noise, base_ch_scale, s)
    return w, eff_noise, w_scales


def _underflow_snr(
    eigenvalues: np.ndarray,
    raw_noise: float,
    log_scale_sq: float | np.ndarray,
    *,
    log_eigenvalues: np.ndarray | None = None,
) -> np.ndarray:
    """Recover mode SNR in log-space when scaled Gram modes or noise underflow float64."""
    snr = np.zeros_like(eigenvalues, dtype=np.float64)
    if log_eigenvalues is None:
        pos = eigenvalues > 0.0
        if not np.any(pos):
            return snr
        resolved_log = np.where(pos, np.log(np.where(pos, eigenvalues, 1.0)), -np.inf)
    else:
        has_log = ~np.isnan(log_eigenvalues)
        pos_eig = (~has_log) & (eigenvalues > 0.0)
        fallback_log = np.where(pos_eig, np.log(np.where(pos_eig, eigenvalues, 1.0)), -np.inf)
        resolved_log = np.where(has_log, log_eigenvalues, fallback_log)
    active = np.isfinite(resolved_log)
    if not np.any(active):
        return snr
    log_raw_noise = math.log(raw_noise)
    if np.ndim(log_scale_sq) == 0:
        log_snr = resolved_log[active] + (float(log_scale_sq) - log_raw_noise)
    else:
        log_offset = np.broadcast_to(
            np.asarray(log_scale_sq, dtype=np.float64) - log_raw_noise,
            eigenvalues.shape,
        )
        log_snr = resolved_log[active] + log_offset[active]
    snr[active] = np.where(
        log_snr < -745.0,
        0.0,
        np.where(log_snr > 709.0, np.inf, np.exp(np.clip(log_snr, -745.0, 709.0))),
    )
    return snr


def _mode_error_and_gain(
    eigenvalues: np.ndarray,
    noise_variance: float | np.ndarray,
    *,
    raw_noise_variance: float | None = None,
    channel_scale: float = 1.0,
    w_scale: float | np.ndarray = 1.0,
    log_eigenvalues: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (1/(1+snr), snr/(1+snr)) without overflow or catastrophic cancellation."""
    has_raw_noise = raw_noise_variance is not None and float(raw_noise_variance) > 0.0
    has_subnormal_modes = log_eigenvalues is not None and bool(np.any(~np.isnan(log_eigenvalues)))
    if np.ndim(noise_variance) == 0:
        nv = float(noise_variance)
        if not np.isfinite(nv):
            return np.ones_like(eigenvalues), np.zeros_like(eigenvalues)
        if has_raw_noise and nv >= 0.0 and (nv < _F64_TINY or has_subnormal_modes):
            log_scale_sq = 2.0 * (math.log(float(channel_scale)) + math.log(float(w_scale)))
            snr = _underflow_snr(
                eigenvalues, float(raw_noise_variance), log_scale_sq, log_eigenvalues=log_eigenvalues,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                mode_error = 1.0 / (1.0 + snr)
                mode_gain = np.where(np.isinf(snr), 1.0, snr / (1.0 + snr))
            return mode_error, mode_gain
        if nv > 0.0:
            with np.errstate(over="ignore", invalid="ignore"):
                snr = eigenvalues / nv
                mode_error = 1.0 / (1.0 + snr)
                mode_gain = np.where(np.isinf(snr), 1.0, snr / (1.0 + snr))
            return mode_error, mode_gain
        positive = eigenvalues > 0.0
        return np.where(positive, 0.0, 1.0), np.where(positive, 1.0, 0.0)

    noise_arr = np.asarray(noise_variance, dtype=np.float64)
    mode_error = np.ones_like(eigenvalues)
    mode_gain = np.zeros_like(eigenvalues)
    col_has_log = (
        np.any(~np.isnan(log_eigenvalues), axis=0)
        if has_subnormal_modes else np.zeros(noise_arr.shape, dtype=bool)
    )
    use_log = (
        np.isfinite(noise_arr) & (noise_arr >= 0.0) & ((noise_arr < _F64_TINY) | col_has_log)
        if has_raw_noise else np.zeros(noise_arr.shape, dtype=bool)
    )
    normal_pos = np.isfinite(noise_arr) & (noise_arr > 0.0) & (~use_log)
    if normal_pos.any():
        with np.errstate(over="ignore", invalid="ignore"):
            snr = eigenvalues[:, normal_pos] / noise_arr[None, normal_pos]
            mode_error[:, normal_pos] = 1.0 / (1.0 + snr)
            mode_gain[:, normal_pos] = np.where(np.isinf(snr), 1.0, snr / (1.0 + snr))
    if has_raw_noise:
        if use_log.any():
            w_arr = np.broadcast_to(np.asarray(w_scale, dtype=np.float64), noise_arr.shape)
            log_scale_sq = 2.0 * (math.log(float(channel_scale)) + np.log(w_arr[use_log]))[None, :]
            sub_logs = None if log_eigenvalues is None else log_eigenvalues[:, use_log]
            snr = _underflow_snr(
                eigenvalues[:, use_log], float(raw_noise_variance), log_scale_sq, log_eigenvalues=sub_logs,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                mode_error[:, use_log] = 1.0 / (1.0 + snr)
                mode_gain[:, use_log] = np.where(np.isinf(snr), 1.0, snr / (1.0 + snr))
        return mode_error, mode_gain
    zero_noise = noise_arr == 0.0
    if zero_noise.any():
        positive = eigenvalues[:, zero_noise] > 0.0
        mode_error[:, zero_noise] = np.where(positive, 0.0, 1.0)
        mode_gain[:, zero_noise] = np.where(positive, 1.0, 0.0)
    return mode_error, mode_gain


def _log_rate_from_error_and_gain(layer_error: np.ndarray, layer_gain: np.ndarray) -> np.ndarray:
    """Compute -log(layer_error) accurately at both high SNR (error->0) and null layers (gain->0)."""
    high_snr = -np.log(np.clip(layer_error, 1e-30, 1.0))
    use_low = layer_error > 0.5
    safe_gain = np.where(use_low, np.clip(layer_gain, 0.0, 1.0 - np.finfo(np.float64).eps), 0.0)
    low_snr = np.where(safe_gain > 0.0, -np.log1p(-safe_gain), 0.0)
    return np.where(use_low, low_snr, high_snr)


def _effective_sinr_metrics(
    gram: np.ndarray, noise_variance: float, tone_counts: np.ndarray | None,
    *, scaled_channel=None, precoder=None, shrink_filter=None, tx_gram_trace=None,
    raw_noise_variance: float | None = None, channel_scale: float = 1.0, w_scale: float = 1.0,
) -> tuple[float, float]:
    # The diagonal of (I + H_eff^H H_eff / noise)^-1 is the per-layer
    # MMSE error variance, equal to 1 / (1 + SINR) for white noise.
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    log_eigs = None
    if scaled_channel is not None:
        rows = np.maximum(tone_counts * scaled_channel.shape[1], gram.shape[-1])
        gram_scale = eigenvalues[:, -1]
        if tx_gram_trace is not None and precoder is not None:
            w_power = float(np.sum(precoder.real**2 + precoder.imag**2))
            gram_scale = np.maximum(gram_scale, tx_gram_trace * w_power)
        gram_eps = np.finfo(np.float64).eps * rows * gram_scale
        roundoff = _GRAM_ROUNDOFF_MARGIN * gram_eps
        unresolved = (
            ((eigenvalues[:, 0] < roundoff) & (noise_variance < roundoff))
            | ((eigenvalues[:, 0] < _F64_TINY) & (noise_variance < _F64_TINY))
        )
        if (~unresolved).any():
            eigenvalues[~unresolved] = np.where(
                eigenvalues[~unresolved] <= gram_eps[~unresolved, None],
                0.0,
                eigenvalues[~unresolved],
            )
        if unresolved.any():
            need_logs = raw_noise_variance is not None and float(raw_noise_variance) > 0.0
            if need_logs:
                log_eigs = np.full_like(eigenvalues, np.nan)
            for prb in np.flatnonzero(unresolved):
                if need_logs:
                    eigenvalues[prb], vh, log_eigs[prb] = _prb_channel_modes(
                        scaled_channel, prb, precoder, shrink_filter, return_log_modes=True,
                    )
                else:
                    eigenvalues[prb], vh = _prb_channel_modes(scaled_channel, prb, precoder, shrink_filter)
                eigenvectors[prb] = vh.conj().T
    mode_error, mode_gain = _mode_error_and_gain(
        eigenvalues, noise_variance,
        raw_noise_variance=raw_noise_variance, channel_scale=channel_scale, w_scale=w_scale,
        log_eigenvalues=log_eigs,
    )
    weights_sq = np.abs(eigenvectors)**2
    layer_error = np.sum(weights_sq * mode_error[:, None, :], axis=-1)
    layer_gain = np.sum(weights_sq * mode_gain[:, None, :], axis=-1)

    # A Gaussian-input abstraction: average log(1 + SINR) over frequency
    # and layers, then map to an equivalent single SINR. Also track the
    # multi-layer sum mutual information for thresholdless multi-rank choice.
    rank = gram.shape[-1]
    log_rate = _log_rate_from_error_and_gain(layer_error, layer_gain).mean(axis=-1)
    log_rate = float(np.average(log_rate, weights=tone_counts))
    linear_sinr = max(np.expm1(log_rate), 1e-30)
    return float(10.0 * np.log10(linear_sinr)), rank * log_rate


def _score_rank1_precoders(
    tx_gram: np.ndarray,
    tone_counts: np.ndarray,
    noise_variance: float,
    precoders: list[np.ndarray],
    scaled_channel: np.ndarray | None = None,
    shrink_filter: np.ndarray | None = None,
    tx_gram_trace: np.ndarray | None = None,
    *,
    raw_noise_variance: float | None = None,
    channel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vectorized Rank-1 SINR and log-rate across all PRBs and TPMIs."""
    w_batch, eff_noise, w_scales = _normalize_precoder_batch(
        precoders, noise_variance, raw_noise_variance=raw_noise_variance, channel_scale=channel_scale,
    )
    w = w_batch[:, :, 0]
    num_tx = tx_gram.shape[-1]
    proj = (w.conj()[:, :, None] * w[:, None, :]).reshape(len(precoders), num_tx * num_tx)
    g_pm = np.maximum((tx_gram.reshape(len(tx_gram), num_tx * num_tx) @ proj.T).real, 0.0)
    log_g_pm = None
    if scaled_channel is not None:
        tx_trace = (
            np.maximum(np.trace(tx_gram, axis1=-2, axis2=-1).real, 0.0)
            if tx_gram_trace is None else tx_gram_trace
        )
        w_power = np.sum(w.real**2 + w.imag**2, axis=-1)
        gram_scale = np.maximum(g_pm, tx_trace[:, None] * w_power[None, :])
        rows = tone_counts * scaled_channel.shape[1]
        gram_eps = np.finfo(np.float64).eps * rows[:, None] * gram_scale
        roundoff = _GRAM_ROUNDOFF_MARGIN * gram_eps
        unresolved = (
            ((g_pm < roundoff) & (eff_noise[None, :] < roundoff))
            | ((g_pm < _F64_TINY) & (eff_noise[None, :] < _F64_TINY))
        )
        g_pm = np.where((~unresolved) & (g_pm <= gram_eps), 0.0, g_pm)
        if unresolved.any():
            need_logs = raw_noise_variance is not None and float(raw_noise_variance) > 0.0
            if need_logs:
                log_g_pm = np.full_like(g_pm, np.nan)
            for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
                if need_logs:
                    values, _, log_vals = _prb_channel_modes(
                        scaled_channel, prb, w[candidate][:, None], shrink_filter, return_log_modes=True,
                    )
                    log_g_pm[prb, candidate] = log_vals[0]
                else:
                    values, _ = _prb_channel_modes(scaled_channel, prb, w[candidate][:, None], shrink_filter)
                g_pm[prb, candidate] = values[0]
    layer_error, layer_gain = _mode_error_and_gain(
        g_pm, eff_noise,
        raw_noise_variance=raw_noise_variance, channel_scale=channel_scale, w_scale=w_scales,
        log_eigenvalues=log_g_pm,
    )
    log_rate = _log_rate_from_error_and_gain(layer_error, layer_gain)
    mean_log = (tone_counts / float(tone_counts.sum())) @ log_rate
    linear_sinr = np.maximum(np.expm1(mean_log), 1e-30)
    return 10.0 * np.log10(linear_sinr), mean_log


def _score_rank2_precoders(
    tx_gram: np.ndarray,
    tone_counts: np.ndarray,
    noise_variance: float,
    precoders: list[np.ndarray],
    scaled_channel: np.ndarray,
    shrink_filter: np.ndarray | None,
    tx_gram_trace: np.ndarray | None = None,
    *,
    raw_noise_variance: float | None = None,
    channel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic 2x2 Hermitian MMSE scoring across all PRBs and Rank-2 TPMIs."""
    w, eff_noise, w_scales = _normalize_precoder_batch(
        precoders, noise_variance, raw_noise_variance=raw_noise_variance, channel_scale=channel_scale,
    )  # [M, N_tx, 2]
    gram = w.conj().swapaxes(-1, -2)[None] @ (tx_gram[:, None] @ w[None])  # [P, M, 2, 2]
    a = gram[..., 0, 0].real
    d = gram[..., 1, 1].real
    coupling = np.abs(gram[..., 0, 1])
    half_gap = 0.5 * np.abs(a - d)
    # Jacobi rotation with |tan(theta)| <= 1. Its eigenvalue shift preserves
    # a weak diagonal mode even when it is tiny relative to the larger mode.
    denominator = half_gap + np.hypot(half_gap, coupling)
    tangent = np.divide(coupling, denominator, out=np.zeros_like(coupling), where=denominator > 0)
    shift = coupling * tangent
    lam1 = np.maximum(np.maximum(a, d) + shift, 0.0)
    lam2 = np.maximum(np.minimum(a, d) - shift, 0.0)
    tan_sq = tangent**2

    # At very high SNR, even Gram formation can erase a weak mode in
    # nearly collinear layers or leak roundoff on null precoders.
    tx_trace = (
        np.maximum(np.trace(tx_gram, axis1=-2, axis2=-1).real, 0.0)
        if tx_gram_trace is None else tx_gram_trace
    )
    w_power = np.sum(w.real**2 + w.imag**2, axis=(-2, -1))
    rows = np.maximum(tone_counts * scaled_channel.shape[1], 2)
    gram_scale = np.maximum(lam1, tx_trace[:, None] * w_power[None, :])
    gram_eps = np.finfo(np.float64).eps * rows[:, None] * gram_scale
    roundoff = _GRAM_ROUNDOFF_MARGIN * gram_eps
    unresolved = (
        ((lam2 < roundoff) & (eff_noise[None, :] < roundoff))
        | ((lam2 < _F64_TINY) & (eff_noise[None, :] < _F64_TINY))
    )
    if (~unresolved).any():
        resolved = ~unresolved
        lam1 = np.where(resolved & (lam1 <= gram_eps), 0.0, lam1)
        lam2 = np.where(resolved & (lam2 <= gram_eps), 0.0, lam2)
    log_lam1 = log_lam2 = None
    if unresolved.any():
        need_logs = raw_noise_variance is not None and float(raw_noise_variance) > 0.0
        if need_logs:
            log_lam1 = np.full_like(lam1, np.nan)
            log_lam2 = np.full_like(lam2, np.nan)
        for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
            if need_logs:
                values, vh, log_vals = _prb_channel_modes(
                    scaled_channel, prb, w[candidate], shrink_filter, return_log_modes=True,
                )
                log_lam1[prb, candidate], log_lam2[prb, candidate] = log_vals
            else:
                values, vh = _prb_channel_modes(scaled_channel, prb, w[candidate], shrink_filter)
            lam1[prb, candidate], lam2[prb, candidate] = values
            mixing = np.abs(vh[0])**2
            tan_sq[prb, candidate] = mixing.min() / mixing.max()
    e1, g1 = _mode_error_and_gain(
        lam1, eff_noise,
        raw_noise_variance=raw_noise_variance, channel_scale=channel_scale, w_scale=w_scales,
        log_eigenvalues=log_lam1,
    )
    e2, g2 = _mode_error_and_gain(
        lam2, eff_noise,
        raw_noise_variance=raw_noise_variance, channel_scale=channel_scale, w_scale=w_scales,
        log_eigenvalues=log_lam2,
    )
    # The two diagonal MMSEs are nonnegative mixtures of the mode errors.
    # Layer order drops out when their log rates are summed.
    denom = 1.0 + tan_sq
    err0 = (e1 + tan_sq * e2) / denom
    err1 = (e2 + tan_sq * e1) / denom
    gain0 = (g1 + tan_sq * g2) / denom
    gain1 = (g2 + tan_sq * g1) / denom
    log_rate = 0.5 * (
        _log_rate_from_error_and_gain(err0, gain0)
        + _log_rate_from_error_and_gain(err1, gain1)
    )
    mean_log = (tone_counts / float(tone_counts.sum())) @ log_rate
    linear_sinr = np.maximum(np.expm1(mean_log), 1e-30)
    return 10.0 * np.log10(linear_sinr), 2.0 * mean_log


def _wideband_shrunk_prb_grams(
    channel: np.ndarray,
    srs_error_variance: float | np.ndarray | None,
    noise_variance: float,
    *,
    max_abs: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray | None]:
    """Return per-PRB Grams, tone counts, noise, scaled channel and its Wiener filter."""
    if max_abs is None:
        real_view = np.ascontiguousarray(channel, dtype=np.complex128).view(np.float64)
        max_abs = float(max(abs(float(real_view.min())), abs(float(real_view.max()))))
    if max_abs > _RESCALE_HIGH or (0.0 < max_abs < _RESCALE_LOW):
        scale = max_abs
        # Divide the real float64 view so subnormal scales do not overflow 1/scale in complex division.
        scaled_channel = (
            np.ascontiguousarray(channel, dtype=np.complex128).view(np.float64) / scale
        ).view(np.complex128)
        scaled_noise = (float(noise_variance) / scale) / scale
    else:
        scale = 1.0
        scaled_channel = channel
        scaled_noise = float(noise_variance)

    n_sc, n_rx, n_tx = scaled_channel.shape
    n_full, n_rem = divmod(n_sc, 12)
    if n_rem == 0:
        grouped = scaled_channel.reshape(n_full, 12 * n_rx, n_tx)
        prb_raw = (grouped.conj().swapaxes(-1, -2) @ grouped) / 12.0
        tone_counts = np.full(n_full, 12, dtype=np.intp)
    else:
        prb_raw = np.empty((n_full + 1, n_tx, n_tx), dtype=np.complex128)
        tone_counts = np.empty(n_full + 1, dtype=np.intp)
        if n_full > 0:
            grouped = scaled_channel[:n_full * 12].reshape(n_full, 12 * n_rx, n_tx)
            prb_raw[:n_full] = (grouped.conj().swapaxes(-1, -2) @ grouped) / 12.0
            tone_counts[:n_full] = 12
        tail = scaled_channel[n_full * 12:].reshape(n_rem * n_rx, n_tx)
        prb_raw[-1] = (tail.conj().T @ tail) / float(n_rem)
        tone_counts[-1] = n_rem

    if srs_error_variance is None:
        return prb_raw, tone_counts, scaled_noise, scaled_channel, None

    if isinstance(srs_error_variance, (bool, np.bool_)):
        raise ValueError("SRS error variance must be finite and nonnegative, scalar or per tone.")
    raw_err = srs_error_variance if isinstance(srs_error_variance, np.ndarray) else np.asarray(srs_error_variance)
    if raw_err.dtype.kind not in ("f", "i", "u"):
        raise ValueError("SRS error variance must be finite and nonnegative, scalar or per tone.")
    error_variance = raw_err.astype(np.float64, copy=False)
    if (error_variance.shape not in ((), (n_sc,))
            or not np.all(np.isfinite(error_variance) & (error_variance >= 0.0))):
        raise ValueError("SRS error variance must be finite and nonnegative, scalar or per tone.")

    if error_variance.ndim == 0:
        wb_error = float(error_variance)
    else:
        n_tones = max(len(error_variance), 1)
        if float(error_variance.max()) <= np.finfo(np.float64).max / n_tones:
            wb_error = float(np.mean(error_variance))
        else:
            wb_error = float(np.sum(error_variance / float(n_tones)))
    if wb_error == 0.0:
        return prb_raw, tone_counts, scaled_noise, scaled_channel, None
    if scale == 1.0:
        wb_noise = n_rx * wb_error
    elif scale > 1.0:
        wb_noise = (float(n_rx) / scale) * (wb_error / scale)
    else:
        wb_noise = float(n_rx) * ((wb_error / scale) / scale)
    if not np.isfinite(wb_noise):
        return np.zeros_like(prb_raw), tone_counts, scaled_noise, scaled_channel, np.zeros_like(prb_raw[0])

    wb_raw = np.average(prb_raw, axis=0, weights=tone_counts)
    eigenvalues, eigenvectors = np.linalg.eigh(wb_raw)
    wb_rows = max(n_sc * n_rx, n_tx)
    wb_roundoff = max(
        _GRAM_ROUNDOFF_MARGIN * np.finfo(np.float64).eps * wb_rows * max(float(eigenvalues[-1]), 0.0),
        _F64_TINY,
    )
    if float(eigenvalues[0]) < wb_roundoff or wb_noise < _F64_TINY:
        h_wb = scaled_channel.reshape(n_sc * n_rx, n_tx)
        if h_wb.shape[0] < n_tx:
            h_wb = np.pad(h_wb, ((0, n_tx - h_wb.shape[0]), (0, 0)))
        _, s_wb, vh_wb = np.linalg.svd(h_wb, full_matrices=False)
        eigenvectors = vh_wb.conj().T
        wb_scale = np.linalg.norm(np.abs(h_wb) @ np.abs(vh_wb).T, axis=0)
        s_wb[s_wb <= np.finfo(np.float64).eps * len(h_wb) * wb_scale] = 0.0
        shrink = np.zeros_like(s_wb)
        pos_sv = s_wb > 0.0
        if np.any(pos_sv):
            log_wb_noise = math.log(float(n_rx)) + math.log(wb_error)
            log_mode_eig = 2.0 * np.log(s_wb[pos_sv]) - math.log(float(n_sc)) + 2.0 * math.log(scale)
            log_ratio_sq = log_wb_noise - log_mode_eig
            surviving = log_ratio_sq < 0.0
            if np.any(surviving):
                ratio_sq = np.exp(np.maximum(log_ratio_sq[surviving], -745.0))
                surv_shrink = np.zeros_like(log_ratio_sq)
                surv_shrink[surviving] = np.sqrt(np.maximum(1.0 - ratio_sq, 0.0))
                shrink[pos_sv] = surv_shrink
    else:
        shrink = np.zeros_like(eigenvalues)
        positive = eigenvalues > wb_noise
        shrink[positive] = np.sqrt((eigenvalues[positive] - wb_noise) / eigenvalues[positive])
    shrink_mat = (eigenvectors * shrink[None, :]) @ eigenvectors.conj().T
    prb_est = shrink_mat[None] @ prb_raw @ shrink_mat.conj().T[None]
    return prb_est, tone_counts, scaled_noise, scaled_channel, shrink_mat


def select_grant(
    channel: np.ndarray,
    noise_variance: float,
    candidates: Mapping[GrantKey, GrantCandidate],
    mcs_thresholds_db: Mapping[int, float],
    margin_db: float,
    *,
    srs_error_variance: float | np.ndarray | None = None,
) -> tuple[GrantKey, float]:
    """Return the selected (rank, TPMI, MCS) and its predicted effective SINR.

    The channel estimate has shape [subcarrier, RX port, TX port]. Noise
    variance is per receive antenna and complex RE. A rank/TPMI pair uses
    the same precoder across its candidates, including any TX power scaling.
    Thresholds are policy parameters to calibrate for the intended BLER,
    receiver, channel estimation and grant size.

    Both ideal and estimated SRS channels use Gram matrices averaged within
    each 12-tone PRB. An optional scalar or per-tone error variance applies
    wideband-eigenbasis Wiener shrinkage to keep every per-PRB Gram matrix
    positive semidefinite while removing expected SRS estimation-error energy.
    """
    return select_grants(
        channel, noise_variance, candidates, mcs_thresholds_db, margin_db,
        {"": candidates}, srs_error_variance=srs_error_variance,
    )[""]


def select_grants(
    channel: np.ndarray,
    noise_variance: float,
    candidates: Mapping[GrantKey, GrantCandidate],
    mcs_thresholds_db: Mapping[int, float] | None,
    margin_db: float,
    codebook_keys: Mapping[str | None, Iterable[GrantKey]],
    *,
    srs_error_variance: float | np.ndarray | None = None,
    margin_offsets_db: Mapping[str | None, float] | None = None,
) -> dict[str | None, tuple[GrantKey, float]]:
    """Apply the same grant policy to each subset of a shared candidate table.

    Score a rank and TPMI pair once on the common SRS estimate, including
    when the pair supports multiple MCS indices or belongs to several subsets.
    Without MCS thresholds, use the sum of the estimated rates over layers.
    """
    subsets = {name: tuple(keys) for name, keys in codebook_keys.items()}
    if not subsets or any(not keys for keys in subsets.values()):
        raise ValueError("Link adaptation needs at least one PUSCH grant candidate.")
    if not _is_finite_real(noise_variance) or float(noise_variance) <= 0.0:
        raise ValueError("Link adaptation needs finite positive noise variance.")
    noise_variance = float(noise_variance)
    if not _is_finite_real(margin_db):
        raise ValueError("Link adaptation needs a finite SINR margin.")
    margin_db = float(margin_db)
    if mcs_thresholds_db is not None:
        _checked_thresholds(mcs_thresholds_db)
        if margin_offsets_db is not None:
            for name in subsets:
                if not _is_finite_real(margin_offsets_db[name]):
                    raise ValueError("Link adaptation margin offsets must be finite.")

    raw_channel = channel if isinstance(channel, np.ndarray) else np.asarray(channel)
    if raw_channel.dtype.kind not in ("f", "c", "i", "u"):
        raise ValueError("Link adaptation channel must have a numeric dtype.")
    channel = np.ascontiguousarray(raw_channel, dtype=np.complex128)
    if channel.ndim != 3 or channel.shape[0] < 1 or channel.shape[1] < 1 or channel.shape[2] < 1:
        raise ValueError("Link adaptation channel must have non-empty shape [subcarrier, RX port, TX port].")
    real_view = channel.view(np.float64)
    lo = float(real_view.min())
    hi = float(real_view.max())
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("Link adaptation channel must contain finite values.")
    max_abs = max(abs(lo), abs(hi))
    channel_scale = max_abs if (max_abs > _RESCALE_HIGH or (0.0 < max_abs < _RESCALE_LOW)) else 1.0
    n_tx = channel.shape[2]

    tx_gram, tone_counts, scaled_noise, scaled_channel, shrink_filter = _wideband_shrunk_prb_grams(
        channel, srs_error_variance, noise_variance, max_abs=max_abs,
    )
    tx_gram_trace = np.maximum(np.trace(tx_gram, axis1=-2, axis2=-1).real, 0.0)
    sinr_by_precoder = {}
    sum_rate_by_precoder = {}
    rank1_keys: list[tuple[int, int]] = []
    rank1_precoders: list[np.ndarray] = []
    rank2_keys: list[tuple[int, int]] = []
    rank2_precoders: list[np.ndarray] = []
    seen_spatial: dict[tuple[int, int], np.ndarray] = {}
    for key in dict.fromkeys(key for keys in subsets.values() for key in keys):
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or not _is_nonneg_int(key[0])
            or int(key[0]) < 1
            or not _is_nonneg_int(key[1])
            or not _is_nonneg_int(key[2])
        ):
            raise ValueError(f"Grant key must be a (rank, tpmi, mcs) integer tuple, got {key!r}.")
        spatial_key = key[:2]
        precoder, tb_size = candidates[key]
        _checked_tb_size(tb_size)
        if not isinstance(precoder, np.ndarray):
            precoder = np.asarray(precoder)
        if (
            precoder.ndim != 2
            or precoder.shape[0] != n_tx
            or precoder.shape[1] < 1
            or precoder.shape[1] != int(spatial_key[0])
            or precoder.dtype.kind not in ("f", "c", "i", "u")
        ):
            raise ValueError(
                f"Link adaptation precoder for {spatial_key} must be a numeric 2D array "
                f"with {n_tx} rows and {spatial_key[0]} layer(s), got shape {precoder.shape} and dtype {precoder.dtype}."
            )
        if spatial_key in seen_spatial:
            if not np.array_equal(precoder, seen_spatial[spatial_key]):
                raise ValueError(f"Inconsistent precoder matrices registered for {spatial_key}.")
            continue
        seen_spatial[spatial_key] = precoder
        layers = precoder.shape[1]
        if layers == 1:
            rank1_keys.append(spatial_key)
            rank1_precoders.append(precoder)
        elif layers == 2:
            rank2_keys.append(spatial_key)
            rank2_precoders.append(precoder)
        else:
            w_norm, eff_noise_arr, w_scale_arr = _normalize_precoder_batch(
                [precoder], scaled_noise, raw_noise_variance=noise_variance, channel_scale=channel_scale,
            )
            precoder_c128 = w_norm[0]
            gram = precoder_c128.conj().T @ tx_gram @ precoder_c128
            sinr_by_precoder[spatial_key], sum_rate_by_precoder[spatial_key] = (
                _effective_sinr_metrics(
                    gram, float(eff_noise_arr[0]), tone_counts, scaled_channel=scaled_channel,
                    precoder=precoder_c128, shrink_filter=shrink_filter, tx_gram_trace=tx_gram_trace,
                    raw_noise_variance=noise_variance, channel_scale=channel_scale,
                    w_scale=float(w_scale_arr[0]),
                )
            )
    if rank1_keys:
        sinrs, rates = _score_rank1_precoders(
            tx_gram, tone_counts, scaled_noise, rank1_precoders,
            scaled_channel=scaled_channel, shrink_filter=shrink_filter, tx_gram_trace=tx_gram_trace,
            raw_noise_variance=noise_variance, channel_scale=channel_scale,
        )
        for spatial_key, sinr_val, rate_val in zip(rank1_keys, sinrs.tolist(), rates.tolist(), strict=True):
            sinr_by_precoder[spatial_key] = sinr_val
            sum_rate_by_precoder[spatial_key] = rate_val
    if rank2_keys:
        sinrs, rates = _score_rank2_precoders(
            tx_gram, tone_counts, scaled_noise, rank2_precoders, scaled_channel, shrink_filter,
            tx_gram_trace=tx_gram_trace,
            raw_noise_variance=noise_variance, channel_scale=channel_scale,
        )
        for spatial_key, sinr_val, rate_val in zip(rank2_keys, sinrs.tolist(), rates.tolist(), strict=True):
            sinr_by_precoder[spatial_key] = sinr_val
            sum_rate_by_precoder[spatial_key] = rate_val

    def spatial_order(key: GrantKey):
        # NumPy unsigned indices wrap on negation and can put index zero last.
        rank, tpmi, _ = key
        return sinr_by_precoder[rank, tpmi], -int(rank), -int(tpmi)

    decisions = {}
    for name, keys in subsets.items():
        if mcs_thresholds_db is None:
            best_rate = max(sum_rate_by_precoder[key[:2]] for key in keys)
            rate_tol = 1e-12 * best_rate
            selected = max(
                (key for key in keys if best_rate - sum_rate_by_precoder[key[:2]] <= rate_tol),
                key=lambda key: (*spatial_order(key), -int(key[2])),
            )
            decisions[name] = (selected, sinr_by_precoder[selected[:2]])
            continue
        margin = margin_db if margin_offsets_db is None else margin_db + margin_offsets_db[name]
        selected = max(
            (key for key in keys if sinr_by_precoder[key[:2]] >= mcs_thresholds_db[key[2]] + margin),
            key=lambda key: (candidates[key][1], *spatial_order(key), -int(key[2])),
            default=None,
        )
        if selected is None:
            selected = max(keys, key=lambda key: (-int(key[2]), *spatial_order(key)))
        decisions[name] = (selected, sinr_by_precoder[selected[:2]])
    return decisions
