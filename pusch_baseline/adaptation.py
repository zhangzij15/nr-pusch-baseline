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
        roundoff = _GRAM_ROUNDOFF_MARGIN * np.finfo(np.float64).eps * rows * gram_scale
        unresolved = (eigenvalues[:, 0] < roundoff) & (noise_variance < roundoff)
        for prb in np.flatnonzero(unresolved):
            eigenvalues[prb], vh = _prb_channel_modes(scaled_channel, prb, precoder, shrink_filter)
            eigenvectors[prb] = vh.conj().T
    if not np.isfinite(noise_variance):
        mode_error = np.ones_like(eigenvalues)
    elif noise_variance > 0.0:
        with np.errstate(over="ignore"):
            mode_error = 1.0 / (1.0 + eigenvalues / noise_variance)
    else:
        mode_error = np.where(eigenvalues > 0.0, 0.0, 1.0)
    layer_error = np.sum(np.abs(eigenvectors)**2 * mode_error[:, None, :], axis=-1)
    # Exact 1.0 when every mode is fully noise/null-limited so eigenvector ULP
    # roundoff (~1e-16 -> -156 dB) never elevates Rank 3/4 above Rank 1/2 (-300 dB).
    layer_error = np.where(np.all(mode_error == 1.0, axis=-1, keepdims=True), 1.0, layer_error)

    # A Gaussian-input abstraction: average log(1 + SINR) over frequency
    # and layers, then map to an equivalent single SINR. Also track the
    # multi-layer sum mutual information for thresholdless multi-rank choice.
    rank = gram.shape[-1]
    log_rate = -np.log(np.clip(layer_error, 1e-30, 1.0)).mean(axis=-1)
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
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form vectorized Rank-1 SINR and log-rate across all PRBs and TPMIs."""
    w = np.asarray([precoder[:, 0] for precoder in precoders], dtype=np.complex128)
    if not np.isfinite(w.view(np.float64)).all():
        raise ValueError("Link adaptation precoder matrices must contain only finite values.")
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
        roundoff = _GRAM_ROUNDOFF_MARGIN * np.finfo(np.float64).eps * rows[:, None] * gram_scale
        unresolved = (g_pm < roundoff) & (noise_variance < roundoff)
        for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
            values, _ = _prb_channel_modes(scaled_channel, prb, w[candidate][:, None], shrink_filter)
            g_pm[prb, candidate] = values[0]
    if not np.isfinite(noise_variance):
        layer_error = np.ones_like(g_pm)
    elif noise_variance > 0.0:
        with np.errstate(over="ignore"):
            layer_error = 1.0 / (1.0 + g_pm / noise_variance)
    else:
        layer_error = np.where(g_pm > 0.0, 0.0, 1.0)
    log_rate = -np.log(np.clip(layer_error, 1e-30, 1.0))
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
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic 2x2 Hermitian MMSE scoring across all PRBs and Rank-2 TPMIs."""
    w = np.asarray(precoders, dtype=np.complex128)  # [M, N_tx, 2]
    if not np.isfinite(w.view(np.float64)).all():
        raise ValueError("Link adaptation precoder matrices must contain only finite values.")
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
    roundoff = _GRAM_ROUNDOFF_MARGIN * np.finfo(np.float64).eps * rows[:, None] * gram_scale
    unresolved = (lam2 < roundoff) & (noise_variance < roundoff)
    for prb, candidate in zip(*np.nonzero(unresolved), strict=True):
        values, vh = _prb_channel_modes(scaled_channel, prb, w[candidate], shrink_filter)
        lam1[prb, candidate], lam2[prb, candidate] = values
        mixing = np.abs(vh[0])**2
        tan_sq[prb, candidate] = mixing.min() / mixing.max()
    if not np.isfinite(noise_variance):
        e1 = np.ones_like(lam1)
        e2 = np.ones_like(lam2)
    elif noise_variance > 0.0:
        with np.errstate(over="ignore"):
            e1 = 1.0 / (1.0 + lam1 / noise_variance)
            e2 = 1.0 / (1.0 + lam2 / noise_variance)
    else:
        e1 = np.where(lam1 > 0.0, 0.0, 1.0)
        e2 = np.where(lam2 > 0.0, 0.0, 1.0)
    # The two diagonal MMSEs are nonnegative mixtures of the mode errors.
    # Layer order drops out when their log rates are summed.
    err0 = (e1 + tan_sq * e2) / (1.0 + tan_sq)
    err1 = (e2 + tan_sq * e1) / (1.0 + tan_sq)
    log_rate = -0.5 * (np.log(np.clip(err0, 1e-30, 1.0)) + np.log(np.clip(err1, 1e-30, 1.0)))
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
            precoder_c128 = np.ascontiguousarray(precoder, dtype=np.complex128)
            if not np.isfinite(precoder_c128.view(np.float64)).all():
                raise ValueError("Link adaptation precoder matrices must contain only finite values.")
            gram = precoder_c128.conj().T @ tx_gram @ precoder_c128
            sinr_by_precoder[spatial_key], sum_rate_by_precoder[spatial_key] = (
                _effective_sinr_metrics(
                    gram, scaled_noise, tone_counts, scaled_channel=scaled_channel,
                    precoder=precoder_c128, shrink_filter=shrink_filter, tx_gram_trace=tx_gram_trace,
                )
            )
    if rank1_keys:
        sinrs, rates = _score_rank1_precoders(
            tx_gram, tone_counts, scaled_noise, rank1_precoders,
            scaled_channel=scaled_channel, shrink_filter=shrink_filter, tx_gram_trace=tx_gram_trace,
        )
        for spatial_key, sinr_val, rate_val in zip(rank1_keys, sinrs.tolist(), rates.tolist(), strict=True):
            sinr_by_precoder[spatial_key] = sinr_val
            sum_rate_by_precoder[spatial_key] = rate_val
    if rank2_keys:
        sinrs, rates = _score_rank2_precoders(
            tx_gram, tone_counts, scaled_noise, rank2_precoders, scaled_channel, shrink_filter,
            tx_gram_trace=tx_gram_trace,
        )
        for spatial_key, sinr_val, rate_val in zip(rank2_keys, sinrs.tolist(), rates.tolist(), strict=True):
            sinr_by_precoder[spatial_key] = sinr_val
            sum_rate_by_precoder[spatial_key] = rate_val

    def spatial_order(key: GrantKey):
        # NumPy unsigned indices wrap on negation and can put index zero last.
        rank, tpmi, _ = key
        return sinr_by_precoder[rank, tpmi], -int(rank), -int(tpmi)

    def sum_rate_order(key: GrantKey):
        rank, tpmi, _ = key
        return sum_rate_by_precoder[rank, tpmi], *spatial_order(key)

    decisions = {}
    for name, keys in subsets.items():
        if mcs_thresholds_db is None:
            selected = max(keys, key=sum_rate_order)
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
