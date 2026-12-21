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


def _prb_channel_modes(scaled_channel, prb, precoder, shrink_filter):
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
    return singular_values**2 / len(tones), vh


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
) -> tuple[np.ndarray, np.ndarray]:
    """Validate finiteness and rescale extreme precoders into [1e-100, 1e100]."""
    w = np.ascontiguousarray(precoders, dtype=np.complex128)
    real_view = w.view(np.float64).reshape(len(precoders), -1)
    lo = real_view.min(axis=1)
    hi = real_view.max(axis=1)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Link adaptation precoder matrices must contain only finite values.")
    scales = np.maximum(np.abs(lo), np.abs(hi))
    need_scale = (scales > 1e100) | ((scales > 0.0) & (scales < 1e-100))
    eff_noise = np.full(len(precoders), float(noise_variance), dtype=np.float64)
    if need_scale.any():
        w = w.copy()
        w_real = w.view(np.float64).reshape(len(precoders), -1)
        base_noise = float(noise_variance if raw_noise_variance is None else raw_noise_variance)
        base_ch_scale = 1.0 if raw_noise_variance is None else float(channel_scale)
        for idx in np.flatnonzero(need_scale):
            s = float(scales[idx])
            w_real[idx] /= s
            eff_noise[idx] = _scale_noise_variance(base_noise, base_ch_scale, s)
    return w, eff_noise


def _mode_error_and_gain(
    eigenvalues: np.ndarray,
    noise_variance: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (1/(1+snr), snr/(1+snr)) without overflow or catastrophic cancellation."""
    if np.ndim(noise_variance) == 0:
        nv = float(noise_variance)
        if not np.isfinite(nv):
            return np.ones_like(eigenvalues), np.zeros_like(eigenvalues)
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
    finite_pos = np.isfinite(noise_arr) & (noise_arr > 0.0)
    if finite_pos.any():
        with np.errstate(over="ignore", invalid="ignore"):
            snr = eigenvalues[:, finite_pos] / noise_arr[None, finite_pos]
            mode_error[:, finite_pos] = 1.0 / (1.0 + snr)
            mode_gain[:, finite_pos] = np.where(np.isinf(snr), 1.0, snr / (1.0 + snr))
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
) -> tuple[float, float]:
    # The diagonal of (I + H_eff^H H_eff / noise)^-1 is the per-layer
    # MMSE error variance, equal to 1 / (1 + SINR) for white noise.
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    if scaled_channel is not None:
        rows = np.maximum(tone_counts * scaled_channel.shape[1], gram.shape[-1])
        gram_scale = eigenvalues[:, -1]
        if tx_gram_trace is not None and precoder is not None:
            w_power = float(np.sum(precoder.real**2 + precoder.imag**2))
            gram_scale = np.maximum(gram_scale, tx_gram_trace * w_power)
        gram_eps = np.finfo(np.float64).eps * rows * gram_scale
        roundoff = _GRAM_ROUNDOFF_MARGIN * gram_eps
        unresolved = (eigenvalues[:, 0] < roundoff) & (noise_variance < roundoff)
        if (~unresolved).any():
            eigenvalues[~unresolved] = np.where(
                eigenvalues[~unresolved] <= gram_eps[~unresolved, None],
                0.0,
                eigenvalues[~unresolved],
            )
        for prb in np.flatnonzero(unresolved):
            eigenvalues[prb], vh = _prb_channel_modes(scaled_channel, prb, precoder, shrink_filter)
            eigenvectors[prb] = vh.conj().T
    mode_error, mode_gain = _mode_error_and_gain(eigenvalues, noise_variance)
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
    w_batch, eff_noise = _normalize_precoder_batch(
        precoders, noise_variance, raw_noise_variance=raw_noise_variance, channel_scale=channel_scale,
    )
    w = w_batch[:, :, 0]
    num_tx = tx_gram.shape[-1]
    proj = (w.conj()[:, :, None] * w[:, None, :]).reshape(len(precoders), num_tx * num_tx)
    g_pm = np.maximum((tx_gram.reshape(len(tx_gram), num_tx * num_tx) @ proj.T).real, 0.0)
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
        unresolved = (g_pm < roundoff) & (eff_noise[None, :] < roundoff)
        g_pm = np.where((~unresolved) & (g_pm <= gram_eps), 0.0, g_pm)
        for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
            values, _ = _prb_channel_modes(scaled_channel, prb, w[candidate][:, None], shrink_filter)
            g_pm[prb, candidate] = values[0]
    layer_error, layer_gain = _mode_error_and_gain(g_pm, eff_noise)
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
    w, eff_noise = _normalize_precoder_batch(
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
    unresolved = (lam2 < roundoff) & (eff_noise[None, :] < roundoff)
    if (~unresolved).any():
        resolved = ~unresolved
        lam1 = np.where(resolved & (lam1 <= gram_eps), 0.0, lam1)
        lam2 = np.where(resolved & (lam2 <= gram_eps), 0.0, lam2)
    for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
        values, vh = _prb_channel_modes(scaled_channel, prb, w[candidate], shrink_filter)
        lam1[prb, candidate], lam2[prb, candidate] = values
        mixing = np.abs(vh[0])**2
        tan_sq[prb, candidate] = mixing.min() / mixing.max()
    e1, g1 = _mode_error_and_gain(lam1, eff_noise)
    e2, g2 = _mode_error_and_gain(lam2, eff_noise)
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
    if max_abs > 1e100 or (0.0 < max_abs < 1e-100):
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

    wb_error = float(error_variance) if error_variance.ndim == 0 else float(np.mean(error_variance))
    wb_noise = n_rx * ((wb_error / scale) / scale)
    if wb_noise == 0.0:
        return prb_raw, tone_counts, scaled_noise, scaled_channel, None
    if not np.isfinite(wb_noise):
        return np.zeros_like(prb_raw), tone_counts, scaled_noise, scaled_channel, np.zeros_like(prb_raw[0])

    wb_raw = np.average(prb_raw, axis=0, weights=tone_counts)
    eigenvalues, eigenvectors = np.linalg.eigh(wb_raw)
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
    channel_scale = max_abs if (max_abs > 1e100 or (0.0 < max_abs < 1e-100)) else 1.0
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
            w_norm, eff_noise_arr = _normalize_precoder_batch(
                [precoder], scaled_noise, raw_noise_variance=noise_variance, channel_scale=channel_scale,
            )
            precoder_c128 = w_norm[0]
            gram = precoder_c128.conj().T @ tx_gram @ precoder_c128
            sinr_by_precoder[spatial_key], sum_rate_by_precoder[spatial_key] = (
                _effective_sinr_metrics(
                    gram, float(eff_noise_arr[0]), tone_counts, scaled_channel=scaled_channel,
                    precoder=precoder_c128, shrink_filter=shrink_filter, tx_gram_trace=tx_gram_trace,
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
                key=spatial_order,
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
