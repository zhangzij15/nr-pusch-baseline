"""Select a single-UE PUSCH grant using a measured uplink channel."""

from collections.abc import Iterable, Mapping

import numpy as np


GrantKey = tuple[int, int, int]  # Rank, TPMI, MCS index
GrantCandidate = tuple[np.ndarray, int]  # TX-port-by-layer precoder, TB size in bits


def _checked_thresholds(thresholds: Mapping[int, float]) -> None:
    if not thresholds:
        raise ValueError("Link adaptation needs at least one MCS threshold.")
    if not all(np.isfinite(threshold) for threshold in thresholds.values()):
        raise ValueError("Link adaptation MCS thresholds must be finite.")


def select_mcs_for_precoder(
    spatial_key: tuple[int, int], sinr_db: float,
    candidates: Mapping[GrantKey, GrantCandidate],
    thresholds: Mapping[int, float], margin_db: float,
) -> GrantKey:
    """Update MCS with the latest feedback while retaining the SRS precoder."""
    _checked_thresholds(thresholds)
    if not np.isfinite(sinr_db) or not np.isfinite(margin_db):
        raise ValueError("MCS selection needs finite SINR and margin values.")
    return max(
        ((*spatial_key, mcs) for mcs, threshold in thresholds.items()
         if sinr_db >= threshold + margin_db),
        key=lambda key: (candidates[key][1], -key[2]),
        default=(*spatial_key, min(thresholds)),
    )


def _effective_sinr_metrics(
    gram: np.ndarray, noise_variance: float, tone_counts: np.ndarray | None
) -> tuple[float, float]:
    # The diagonal of (I + H_eff^H H_eff / noise)^-1 is the per-layer
    # MMSE error variance, equal to 1 / (1 + SINR) for white noise.
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    if not np.isfinite(noise_variance):
        mode_error = np.ones_like(eigenvalues)
    elif noise_variance > 0.0:
        with np.errstate(over="ignore"):
            mode_error = 1.0 / (1.0 + eigenvalues / noise_variance)
    else:
        mode_error = np.where(eigenvalues > 0.0, 0.0, 1.0)
    layer_error = np.sum(np.abs(eigenvectors)**2 * mode_error[:, None, :], axis=-1)

    # A Gaussian-input abstraction: average log(1 + SINR) over frequency
    # and layers, then map to an equivalent single SINR. Also track the
    # multi-layer sum mutual information for thresholdless multi-rank choice.
    rank = gram.shape[-1]
    log_rate = -np.log(np.clip(layer_error, 1e-30, 1.0)).mean(axis=-1)
    log_rate = float(np.average(log_rate, weights=tone_counts))
    linear_sinr = max(np.expm1(log_rate), 1e-30)
    return float(10.0 * np.log10(linear_sinr)), rank * log_rate


def _wideband_shrunk_prb_grams(
    channel: np.ndarray,
    srs_error_variance: float | np.ndarray | None,
    noise_variance: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Form PSD per-PRB TX Gram matrices with wideband-eigenbasis Wiener shrinkage."""
    max_abs = float(max(np.max(np.abs(channel.real)), np.max(np.abs(channel.imag))))
    if max_abs > 1e100 or (0.0 < max_abs < 1e-100):
        scale = max_abs
        scaled_channel = channel / scale
        scaled_noise = (float(noise_variance) / scale) / scale
    else:
        scale = 1.0
        scaled_channel = channel
        scaled_noise = float(noise_variance)

    raw_gram = scaled_channel.conj().swapaxes(-1, -2) @ scaled_channel
    prb_starts = np.arange(0, len(raw_gram), 12)
    tone_counts = np.diff(prb_starts, append=len(raw_gram))
    prb_raw = np.add.reduceat(raw_gram, prb_starts, axis=0) / tone_counts[:, None, None]

    if srs_error_variance is None:
        return prb_raw, tone_counts, scaled_noise

    error_variance = np.asarray(srs_error_variance, dtype=float)
    if (error_variance.shape not in ((), (len(raw_gram),))
            or not np.all(np.isfinite(error_variance) & (error_variance >= 0.0))):
        raise ValueError("SRS error variance must be finite and nonnegative, scalar or per tone.")

    wb_error = float(error_variance) if error_variance.ndim == 0 else float(np.mean(error_variance))
    wb_noise = channel.shape[1] * ((wb_error / scale) / scale)
    if wb_noise == 0.0:
        return prb_raw, tone_counts, scaled_noise
    if not np.isfinite(wb_noise):
        return np.zeros_like(prb_raw), tone_counts, scaled_noise

    wb_raw = np.average(prb_raw, axis=0, weights=tone_counts)
    eigenvalues, eigenvectors = np.linalg.eigh(wb_raw)
    shrink = np.zeros_like(eigenvalues)
    positive = eigenvalues > wb_noise
    shrink[positive] = np.sqrt((eigenvalues[positive] - wb_noise) / eigenvalues[positive])
    shrink_mat = (eigenvectors * shrink[None, :]) @ eigenvectors.conj().T
    prb_est = shrink_mat[None] @ prb_raw @ shrink_mat.conj().T[None]
    return prb_est, tone_counts, scaled_noise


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
    if not np.isfinite(noise_variance) or noise_variance <= 0.0:
        raise ValueError("Link adaptation needs finite positive noise variance.")
    if not np.isfinite(margin_db):
        raise ValueError("Link adaptation needs a finite SINR margin.")
    if mcs_thresholds_db is not None:
        _checked_thresholds(mcs_thresholds_db)
        if margin_offsets_db is not None:
            for name in subsets:
                if not np.isfinite(margin_offsets_db[name]):
                    raise ValueError("Link adaptation margin offsets must be finite.")

    channel = np.asarray(channel, dtype=np.complex128)
    if channel.ndim != 3 or channel.shape[0] < 1 or channel.shape[1] < 1 or channel.shape[2] < 1:
        raise ValueError("Link adaptation channel must have non-empty shape [subcarrier, RX port, TX port].")
    if not np.all(np.isfinite(channel)):
        raise ValueError("Link adaptation channel must contain finite values.")

    tx_gram, tone_counts, scaled_noise = _wideband_shrunk_prb_grams(
        channel, srs_error_variance, noise_variance,
    )
    sinr_by_precoder = {}
    sum_rate_by_precoder = {}
    for key in dict.fromkeys(key for keys in subsets.values() for key in keys):
        precoder, _ = candidates[key]
        spatial_key = key[:2]
        if spatial_key not in sinr_by_precoder:
            gram = precoder.conj().T @ tx_gram @ precoder
            sinr_by_precoder[spatial_key], sum_rate_by_precoder[spatial_key] = (
                _effective_sinr_metrics(gram, scaled_noise, tone_counts)
            )

    def spatial_order(key: GrantKey):
        rank, tpmi, _ = key
        return sinr_by_precoder[rank, tpmi], -rank, -tpmi

    def sum_rate_order(key: GrantKey):
        rank, tpmi, _ = key
        return sum_rate_by_precoder[rank, tpmi], sinr_by_precoder[rank, tpmi], -rank, -tpmi

    decisions = {}
    for name, keys in subsets.items():
        if mcs_thresholds_db is None:
            selected = max(keys, key=sum_rate_order)
            decisions[name] = (selected, sinr_by_precoder[selected[:2]])
            continue
        margin = margin_db if margin_offsets_db is None else margin_db + margin_offsets_db[name]
        selected = max(
            (key for key in keys if sinr_by_precoder[key[:2]] >= mcs_thresholds_db[key[2]] + margin),
            key=lambda key: (candidates[key][1], *spatial_order(key), -key[2]),
            default=None,
        )
        if selected is None:
            selected = max(keys, key=lambda key: (-key[2], *spatial_order(key)))
        decisions[name] = (selected, sinr_by_precoder[selected[:2]])
    return decisions
