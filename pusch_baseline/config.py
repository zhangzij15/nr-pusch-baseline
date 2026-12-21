"""Typed settings for a single-UE NR PUSCH link and SNR sweep."""

from __future__ import annotations

from bisect import bisect_left
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
import numbers
from pathlib import Path
from sys import float_info
from typing import Any


# Distinct m_SRS,0 values from 3GPP TS 38.211 Table 6.4.1.4.3-1.
SRS_BANDWIDTHS_PRB = (
    4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 52, 56, 60, 64, 72, 76, 80,
    88, 96, 104, 112, 120, 128, 132, 136, 144, 152, 160, 168, 176, 184, 192,
    208, 216, 224, 240, 256, 264, 272,
)

# 3GPP TS 38.214 Tables 5.1.3.1-1, 5.1.3.1-2, and 5.1.3.1-3: (Q_m, R * 1024).
_MCS_TABLES: dict[int, tuple[tuple[int, float], ...]] = {
    1: (
        (2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449),
        (2, 526), (2, 602), (2, 679), (4, 340), (4, 378), (4, 434), (4, 490),
        (4, 553), (4, 616), (4, 658), (6, 438), (6, 466), (6, 517), (6, 567),
        (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (6, 910),
        (6, 948),
    ),
    2: (
        (2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 434),
        (4, 490), (4, 553), (4, 616), (4, 658), (6, 466), (6, 517), (6, 567),
        (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (8, 682.5),
        (8, 711), (8, 754), (8, 797), (8, 841), (8, 885), (8, 916.5), (8, 948),
    ),
    3: (
        (2, 30), (2, 40), (2, 50), (2, 64), (2, 78), (2, 99), (2, 120),
        (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526),
        (2, 602), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616),
        (6, 438), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719),
        (6, 772),
    ),
}

# 3GPP TS 38.214 Table 5.1.3.2-1.
_TBS_TABLE_5_1_3_2_1 = (
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128,
    136, 144, 152, 160, 168, 176, 184, 192, 208, 224, 240, 256,
    272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480,
    504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848,
    888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256,
    1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
    1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536,
    2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496,
    3624, 3752, 3824,
)

# Number of l_bar positions from TS 38.211 Tables 6.4.1.1.3-3 and 6.4.1.1.3-4.
# Indexed by (mapping_type, dmrs.length), row = 0 if l_d < 4 else l_d - 3, col = additional_position.
_DMRS_POS_COUNT: dict[tuple[str, int], tuple[tuple[int, ...], ...]] = {
    ("A", 1): (
        (0, 0, 0, 0),
        (1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1),
        (1, 2, 2, 2), (1, 2, 2, 2),
        (1, 2, 3, 3), (1, 2, 3, 3),
        (1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4),
    ),
    ("A", 2): (
        (0, 0),
        (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1),
        (1, 2), (1, 2), (1, 2), (1, 2), (1, 2),
    ),
    ("B", 1): (
        (1, 1, 1, 1), (1, 1, 1, 1),
        (1, 2, 2, 2), (1, 2, 2, 2), (1, 2, 2, 2),
        (1, 2, 3, 3), (1, 2, 3, 3),
        (1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4),
    ),
    ("B", 2): (
        (0, 0), (0, 0),
        (1, 1), (1, 1), (1, 1),
        (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2),
    ),
}
_MAX_LDPC_CODERATE = 0.95
_MAX_ANTENNAS = 65536
_MIN_PANEL_SPACING_LAMBDA = 1e-6
_MAX_PANEL_SPAN_LAMBDA = 1e6
_MAX_ORIENTATION_DEG = 1e6
_MIN_CARRIER_FREQ_GHZ = 1e-6
_MAX_CARRIER_FREQ_GHZ = 1e6
_MIN_DELAY_SPREAD_NS = 1e-6
_MAX_DELAY_SPREAD_NS = 1e9
_MAX_UE_SPEED_KMH = 1e6


def _num_data_res_per_prb(pusch: PuschSettings) -> int:
    symbol_count = pusch.symbol_allocation[1]
    dmrs = pusch.dmrs
    row = 0 if symbol_count < 4 else symbol_count - 3
    num_dmrs = _DMRS_POS_COUNT[pusch.mapping_type, dmrs.length][row][dmrs.additional_position] * dmrs.length
    num_data = symbol_count - num_dmrs
    re_per_dmrs = 12 - (6 if dmrs.config_type == 1 else 4) * dmrs.num_cdm_groups_without_data
    return num_data * 12 + num_dmrs * re_per_dmrs


def effective_ldpc_coderate(
    n_size_grid: int,
    pusch: PuschSettings,
    *,
    rank: int | None = None,
    mcs_index: int | None = None,
) -> float:
    """Compute cb_size / max(cw_lengths) per TS 38.214 and TS 38.212 in pure Python."""
    if not isinstance(pusch, PuschSettings):
        raise ValueError("pusch must be a PuschSettings instance")
    _int_range("n_size_grid", n_size_grid, 1, 275)
    _int_range("pusch.mcs_table", pusch.mcs_table, 1, 3)
    layers = pusch.rank if rank is None else rank
    _int_range("rank", layers, 1, 4)
    mcs = pusch.mcs_index if mcs_index is None else mcs_index
    _int_range("mcs_index", mcs, 0, (28, 27, 28)[pusch.mcs_table - 1])
    num_res_per_prb = _num_data_res_per_prb(pusch)
    if num_res_per_prb <= 0:
        raise ValueError("The configured grant has no data resource elements.")
    qam, rate_x1024 = _MCS_TABLES[pusch.mcs_table][mcs]
    rate = rate_x1024 / 1024.0
    num_re_tbs = min(156, num_res_per_prb) * n_size_grid
    info = num_re_tbs * layers * qam * rate
    if info <= 3824:
        n_small = max(3, math.floor(math.log2(max(1.0, info))) - 6)
        step = 1 << n_small
        n_info_q = max(24, step * (int(info) // step))
        tbs = _TBS_TABLE_5_1_3_2_1[bisect_left(_TBS_TABLE_5_1_3_2_1, n_info_q)]
        num_cb = 1
        tb_crc = 16
        cb_crc = 0
    else:
        quantum = 1 << (math.floor(math.log2(info - 24)) - 5)
        quantized = max(3840, quantum * math.floor((info - 24) / quantum + 0.5))
        if rate <= 0.25:
            num_cb = math.ceil((quantized + 24) / 3816)
        elif quantized > 8424:
            num_cb = math.ceil((quantized + 24) / 8424)
        else:
            num_cb = 1
        tbs = 8 * num_cb * math.ceil((quantized + 24) / (8 * num_cb)) - 24
        tb_crc = 24
        cb_crc = 24 if num_cb > 1 else 0
    cb_size = (tbs + tb_crc) // num_cb + cb_crc
    num_re_total = num_res_per_prb * n_size_grid
    max_cw_length = layers * qam * ((num_re_total + num_cb - 1) // num_cb)
    return cb_size / max_cw_length


def validate_grant_coderate(
    n_size_grid: int,
    pusch: PuschSettings,
    *,
    rank: int | None = None,
    mcs_index: int | None = None,
) -> None:
    """Reject grants whose effective LDPC code rate exceeds Sionna's 0.95 limit."""
    effective_rate = effective_ldpc_coderate(n_size_grid, pusch, rank=rank, mcs_index=mcs_index)
    if effective_rate > _MAX_LDPC_CODERATE:
        layers = pusch.rank if rank is None else rank
        mcs = pusch.mcs_index if mcs_index is None else mcs_index
        raise ValueError(
            f"Unsupported effective LDPC code rate {effective_rate:.3f} (> {_MAX_LDPC_CODERATE}) "
            f"for PRB={n_size_grid}, rank={layers}, MCS table {pusch.mcs_table} index {mcs}"
        )


def _int_range(name: str, value: Any, lower: int, upper: int) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")


def _positive_int(name: str, value: Any) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def is_finite_number(value: Any) -> bool:
    """Check JSON numbers without converting arbitrarily large integers to float."""
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _finite(name: str, value: Any) -> None:
    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number")


def checked_noise_variance(snr_db: float, precision: str) -> float:
    """Use the same normal floating-point range for --check and the receiver."""
    # Keep configuration validation independent of PyTorch and NumPy.
    _choice("precision", precision, ("single", "double"))
    if isinstance(snr_db, bool) or not isinstance(snr_db, numbers.Real):
        raise ValueError("SNR must be a finite real number")
    try:
        snr = float(snr_db)
    except OverflowError as exc:
        raise ValueError(f"SNR is outside the numeric range for {precision} precision") from exc
    if not math.isfinite(snr):
        raise ValueError(f"SNR {snr_db} dB is outside the numeric range for {precision} precision")
    lower, upper = ((float_info.min, float_info.max) if precision == "double"
                    else (2.0**-126, (2.0 - 2.0**-23) * 2.0**127))
    try:
        variance = 10.0 ** (-snr / 10.0)
    except OverflowError as exc:
        raise ValueError(f"SNR {snr_db} dB is outside the numeric range for {precision} precision") from exc
    if not lower <= variance <= upper:
        raise ValueError(f"SNR {snr_db} dB is outside the numeric range for {precision} precision")
    return variance


def _choice(name: str, value: Any, choices: tuple) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


def _sequence(name: str, value: Any, length: int | None = None) -> None:
    if not isinstance(value, (list, tuple)) or (
        length is not None and len(value) != length
    ):
        suffix = f" of length {length}" if length is not None else ""
        raise ValueError(f"{name} must be an array{suffix}")


@dataclass(frozen=True)
class CarrierSettings:
    subcarrier_spacing_khz: int = 30
    n_size_grid: int = 24
    cell_id: int = 1
    slot_number: int = 0

    def validate(self) -> None:
        if type(self.subcarrier_spacing_khz) is not int:
            raise ValueError("carrier.subcarrier_spacing_khz must be an integer")
        _choice(
            "carrier.subcarrier_spacing_khz", self.subcarrier_spacing_khz,
            (15, 30, 60, 120),
        )
        _int_range("carrier.n_size_grid", self.n_size_grid, 1, 275)
        _int_range("carrier.cell_id", self.cell_id, 0, 1007)
        slots_per_frame = 10 * self.subcarrier_spacing_khz // 15
        _int_range("carrier.slot_number", self.slot_number, 0, slots_per_frame - 1)


@dataclass(frozen=True)
class DmrsSettings:
    config_type: int = 1
    length: int = 1
    additional_position: int = 1
    num_cdm_groups_without_data: int = 2
    type_a_position: int = 2
    port_set: tuple[int, ...] | None = None
    n_id: int | tuple[int, int] | None = None
    n_scid: int = 0

    def validate(self, rank: int) -> None:
        _int_range("dmrs.config_type", self.config_type, 1, 2)
        _int_range("dmrs.length", self.length, 1, 2)
        _int_range("dmrs.additional_position", self.additional_position, 0,
                   3 if self.length == 1 else 1)
        _int_range("dmrs.type_a_position", self.type_a_position, 2, 3)
        _int_range("dmrs.n_scid", self.n_scid, 0, 1)
        groups = self.config_type + 1
        _int_range("dmrs.num_cdm_groups_without_data",
                   self.num_cdm_groups_without_data, 1, groups)
        if type(self.n_id) is int:
            _int_range("dmrs.n_id", self.n_id, 0, 65535)
        elif self.n_id is not None:
            _sequence("dmrs.n_id", self.n_id, 2)
            for item in self.n_id:
                _int_range("dmrs.n_id", item, 0, 65535)

        ports = self.port_set if self.port_set is not None else tuple(range(rank))
        _sequence("dmrs.port_set", ports, rank)
        port_stride = 2 * groups
        for port in ports:
            _int_range("dmrs.port_set entry", port, 0, port_stride * self.length - 1)
            if port % port_stride // 2 >= self.num_cdm_groups_without_data:
                raise ValueError(f"DMRS port {port} uses a CDM group reserved for data")
        if len(set(ports)) != rank:
            raise ValueError("dmrs.port_set must contain distinct ports")


@dataclass(frozen=True)
class PuschSettings:
    num_antenna_ports: int = 1
    rank: int = 1
    precoding: str = "non-codebook"
    tpmi: int = 0
    mcs_table: int = 1
    mcs_index: int = 5
    rnti: int = 1
    data_scrambling_id: int | None = None
    mapping_type: str = "A"
    symbol_allocation: tuple[int, int] = (0, 14)
    dmrs: DmrsSettings = field(default_factory=DmrsSettings)

    @property
    def dmrs_ports(self) -> list[int]:
        if self.dmrs.port_set is None:
            return list(range(self.rank))
        return list(self.dmrs.port_set)

    def validate(self) -> None:
        _int_range("pusch.num_antenna_ports", self.num_antenna_ports, 1, 4)
        _choice("pusch.num_antenna_ports", self.num_antenna_ports, (1, 2, 4))
        _int_range("pusch.rank", self.rank, 1, self.num_antenna_ports)
        _choice("pusch.precoding", self.precoding, ("codebook", "non-codebook"))
        if self.precoding == "codebook":
            if self.num_antenna_ports == 1:
                raise ValueError("Codebook precoding requires at least two TX ports")
            max_tpmi = {(2, 1): 5, (2, 2): 2, (4, 1): 27,
                        (4, 2): 21, (4, 3): 6, (4, 4): 4}
            _int_range("pusch.tpmi", self.tpmi, 0,
                       max_tpmi[self.num_antenna_ports, self.rank])
        else:
            if self.rank != self.num_antenna_ports:
                raise ValueError("Non-codebook precoding requires rank equal to TX ports")
            _int_range("pusch.tpmi with non-codebook precoding", self.tpmi, 0, 0)

        _int_range("pusch.mcs_table", self.mcs_table, 1, 3)
        _int_range("pusch.mcs_index", self.mcs_index, 0, (28, 27, 28)[self.mcs_table - 1])
        _int_range("pusch.rnti", self.rnti, 1, 65519)
        if self.data_scrambling_id is not None:
            _int_range("pusch.data_scrambling_id", self.data_scrambling_id, 0, 1023)
        self.dmrs.validate(self.rank)

        _choice("pusch.mapping_type", self.mapping_type, ("A", "B"))
        _sequence("pusch.symbol_allocation", self.symbol_allocation, 2)
        start, length = self.symbol_allocation
        # Sionna indexes the DM-RS sequence locally for mapping type B.
        _int_range("pusch.symbol_allocation start", start, 0, 0)
        if self.mapping_type == "A":
            _int_range("mapping type A symbol count", length, 4, 14)
            if self.dmrs.type_a_position == 3 and (
                (length == 4 and self.dmrs.length == 2) or self.dmrs.additional_position == 3
            ):
                raise ValueError("Mapping type A requires DMRS position 2 for a 4-symbol "
                                 "double-symbol DMRS allocation or additional_position 3")
        else:
            min_length = 1 if self.dmrs.length == 1 else 5
            _int_range("mapping type B symbol count", length, min_length, 14)
        if _num_data_res_per_prb(self) <= 0:
            raise ValueError("The configured grant has no data resource elements.")


@dataclass(frozen=True)
class PanelSettings:
    rows: int = 1
    cols: int = 1
    polarization: str = "single"
    polarization_type: str = "V"
    pattern: str = "omni"
    horizontal_spacing_lambda: float = 0.5
    vertical_spacing_lambda: float = 0.5
    orientation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def num_antennas(self) -> int:
        return self.rows * self.cols * (2 if self.polarization == "dual" else 1)

    def validate(self, name: str) -> None:
        _positive_int(f"{name}.rows", self.rows)
        _positive_int(f"{name}.cols", self.cols)
        _choice(f"{name}.polarization", self.polarization, ("single", "dual"))
        if self.num_antennas > _MAX_ANTENNAS:
            raise ValueError(f"{name} antenna count ({self.num_antennas}) must not exceed {_MAX_ANTENNAS}")
        polarizations = ("V", "H") if self.polarization == "single" else ("VH", "cross")
        _choice(f"{name}.polarization_type", self.polarization_type, polarizations)
        _choice(f"{name}.pattern", self.pattern, ("omni", "38.901"))
        for spacing in ("horizontal_spacing_lambda", "vertical_spacing_lambda"):
            value = getattr(self, spacing)
            _finite(f"{name}.{spacing}", value)
            if value <= 0:
                raise ValueError(f"{name}.{spacing} must be positive")
            if not _MIN_PANEL_SPACING_LAMBDA <= value <= _MAX_PANEL_SPAN_LAMBDA:
                raise ValueError(
                    f"{name}.{spacing} must be in [{_MIN_PANEL_SPACING_LAMBDA:g}, {_MAX_PANEL_SPAN_LAMBDA:g}] wavelengths"
                )
        if self.cols * self.horizontal_spacing_lambda > _MAX_PANEL_SPAN_LAMBDA:
            raise ValueError(f"{name} horizontal span exceeds {_MAX_PANEL_SPAN_LAMBDA:g} wavelengths")
        if self.rows * self.vertical_spacing_lambda > _MAX_PANEL_SPAN_LAMBDA:
            raise ValueError(f"{name} vertical span exceeds {_MAX_PANEL_SPAN_LAMBDA:g} wavelengths")
        _sequence(f"{name}.orientation_deg", self.orientation_deg, 3)
        for angle in self.orientation_deg:
            _finite(f"{name}.orientation_deg entry", angle)
            if abs(angle) > _MAX_ORIENTATION_DEG:
                raise ValueError(f"{name}.orientation_deg entry magnitude must not exceed {_MAX_ORIENTATION_DEG:g} deg")


SUPPORTED_RX_ANTENNAS: tuple[int, ...] = (32, 64, 128, 256)

CANONICAL_BS_PANELS: dict[str, dict[int, tuple[int, int]]] = {
    "single": {32: (4, 8), 64: (8, 8), 128: (8, 16), 256: (16, 16)},
    "dual": {32: (4, 4), 64: (4, 8), 128: (8, 8), 256: (8, 16)},
}

_PANEL_POL_TOKENS: dict[str, tuple[str, str]] = {
    "single": ("single", "V"),
    "1": ("single", "V"),
    "v": ("single", "V"),
    "h": ("single", "H"),
    "dual": ("dual", "cross"),
    "2": ("dual", "cross"),
    "cross": ("dual", "cross"),
    "vh": ("dual", "VH"),
}


def rx_array_gain_shift_db(num_rx_ant: int, ref_rx_ant: int = 64) -> int:
    """Return rounded array-gain shift in dB for num_rx_ant relative to ref_rx_ant."""
    _positive_int("num_rx_ant", num_rx_ant)
    _positive_int("ref_rx_ant", ref_rx_ant)
    return int(round(10.0 * math.log10(num_rx_ant / ref_rx_ant)))


def canonical_bs_panel(
    num_rx_ant: int,
    base: PanelSettings | None = None,
    *,
    polarization: str | None = None,
    polarization_type: str | None = None,
) -> PanelSettings:
    """Build a canonical CDL BS PanelSettings for 32/64/128/256 RX antennas."""
    _positive_int("num_rx_ant", num_rx_ant)
    if base is not None and not isinstance(base, PanelSettings):
        raise ValueError("base must be a PanelSettings instance or None")
    pol = polarization if polarization is not None else (base.polarization if base is not None else "single")
    _choice("polarization", pol, ("single", "dual"))
    table = CANONICAL_BS_PANELS[pol]
    if num_rx_ant not in table:
        raise ValueError(
            f"Unsupported canonical CDL RX antenna count {num_rx_ant}; "
            f"supported counts are {SUPPORTED_RX_ANTENNAS}. "
            "Use --bs-panel ROWSxCOLS[xPOL] for custom CDL geometries."
        )
    rows, cols = table[num_rx_ant]
    if polarization_type is not None:
        pol_type = polarization_type
    elif base is not None and base.polarization == pol:
        pol_type = base.polarization_type
    else:
        pol_type = "cross" if pol == "dual" else "V"
    if base is not None:
        panel = replace(base, rows=rows, cols=cols, polarization=pol, polarization_type=pol_type)
    else:
        panel = PanelSettings(rows=rows, cols=cols, polarization=pol, polarization_type=pol_type)
    panel.validate("channel.bs_panel")
    return panel


def parse_bs_panel_spec(spec: str, base: PanelSettings | None = None) -> PanelSettings:
    """Parse 'ROWSxCOLS' or 'ROWSxCOLSxPOL' into a validated PanelSettings."""
    if not isinstance(spec, str):
        raise ValueError("BS panel spec must be a string in 'ROWSxCOLS[xPOL]' format")
    if base is not None and not isinstance(base, PanelSettings):
        raise ValueError("base must be a PanelSettings instance or None")
    cleaned = spec.strip()
    normalized = cleaned.replace("\u00d7", "x").replace("X", "x")
    parts = [part.strip() for part in normalized.split("x")]
    if len(parts) not in (2, 3) or any(not part for part in parts):
        raise ValueError(
            f"Invalid BS panel spec {spec!r}; expected 'ROWSxCOLS' or 'ROWSxCOLSxPOL' "
            "(e.g. '4x8', '8x16', '8x8xdual', '8x16xcross')."
        )
    if not (parts[0].isascii() and parts[0].isdigit() and parts[1].isascii() and parts[1].isdigit()):
        raise ValueError(f"Invalid BS panel dimensions in {spec!r}; rows and cols must be positive integers.")
    rows, cols = int(parts[0]), int(parts[1])
    if rows < 1 or cols < 1:
        raise ValueError(f"Invalid BS panel dimensions in {spec!r}; rows and cols must be positive integers.")
    if len(parts) == 3:
        token = parts[2].lower()
        if token not in _PANEL_POL_TOKENS:
            raise ValueError(
                f"Unsupported polarization {parts[2]!r} in BS panel spec {spec!r}; "
                "expected one of single, 1, V, H, dual, 2, cross, VH."
            )
        pol, pol_type = _PANEL_POL_TOKENS[token]
    elif base is not None:
        pol, pol_type = base.polarization, base.polarization_type
    else:
        pol, pol_type = "single", "V"
    if base is not None:
        panel = replace(base, rows=rows, cols=cols, polarization=pol, polarization_type=pol_type)
    else:
        panel = PanelSettings(rows=rows, cols=cols, polarization=pol, polarization_type=pol_type)
    panel.validate("channel.bs_panel")
    return panel


@dataclass(frozen=True)
class ChannelSettings:
    kind: str = "awgn"
    profile: str = "C"
    delay_spread_ns: float = 100.0
    carrier_frequency_ghz: float = 3.5
    ue_speed_kmh: float = 3.0
    normalize: bool = True
    num_rx_ant: int = 1
    estimator: str = "ls"
    ue_panel: PanelSettings = field(default_factory=PanelSettings)
    bs_panel: PanelSettings = field(default_factory=PanelSettings)
    ue_yaw_offsets_deg: tuple[float, ...] = ()

    def validate(self, pusch: PuschSettings) -> None:
        _choice("channel.kind", self.kind, ("awgn", "tdl", "cdl", "custom"))
        _choice("channel.estimator", self.estimator, ("perfect", "ls", "lmmse"))
        _sequence("channel.ue_yaw_offsets_deg", self.ue_yaw_offsets_deg)
        if self.ue_yaw_offsets_deg and self.kind != "cdl":
            raise ValueError("channel.ue_yaw_offsets_deg requires CDL")
        for angle in self.ue_yaw_offsets_deg:
            _finite("channel.ue_yaw_offsets_deg entry", angle)
            if abs(angle) > _MAX_ORIENTATION_DEG:
                raise ValueError(
                    f"channel.ue_yaw_offsets_deg entry magnitude must not exceed {_MAX_ORIENTATION_DEG:g} deg"
                )
        _choice("channel.profile", self.profile, ("A", "B", "C", "D", "E"))
        for name in ("delay_spread_ns", "carrier_frequency_ghz", "ue_speed_kmh"):
            _finite(f"channel.{name}", getattr(self, name))
        if self.delay_spread_ns < 0 or self.carrier_frequency_ghz < 0 or self.ue_speed_kmh < 0:
            raise ValueError("Channel delay spread, carrier frequency, and UE speed must be nonnegative")
        if self.delay_spread_ns > _MAX_DELAY_SPREAD_NS:
            raise ValueError(f"channel.delay_spread_ns must not exceed {_MAX_DELAY_SPREAD_NS:g} ns")
        if self.carrier_frequency_ghz > _MAX_CARRIER_FREQ_GHZ:
            raise ValueError(f"channel.carrier_frequency_ghz must not exceed {_MAX_CARRIER_FREQ_GHZ:g} GHz")
        if self.ue_speed_kmh > _MAX_UE_SPEED_KMH:
            raise ValueError(f"channel.ue_speed_kmh must not exceed {_MAX_UE_SPEED_KMH:g} km/h")
        if self.kind in ("tdl", "cdl") or (self.kind == "custom" and self.estimator == "lmmse"):
            if self.delay_spread_ns <= 0 or self.carrier_frequency_ghz <= 0:
                raise ValueError("Channel delay spread and carrier frequency must be positive")
            if self.delay_spread_ns < _MIN_DELAY_SPREAD_NS:
                raise ValueError(f"channel.delay_spread_ns must be at least {_MIN_DELAY_SPREAD_NS:g} ns")
            if self.carrier_frequency_ghz < _MIN_CARRIER_FREQ_GHZ:
                raise ValueError(f"channel.carrier_frequency_ghz must be at least {_MIN_CARRIER_FREQ_GHZ:g} GHz")
        if type(self.normalize) is not bool:
            raise ValueError("channel.normalize must be true or false")
        _positive_int("channel.num_rx_ant", self.num_rx_ant)
        if self.num_rx_ant > _MAX_ANTENNAS:
            raise ValueError(f"channel.num_rx_ant must not exceed {_MAX_ANTENNAS}")
        self.ue_panel.validate("channel.ue_panel")
        self.bs_panel.validate("channel.bs_panel")
        if self.kind == "cdl":
            if self.ue_panel.num_antennas != pusch.num_antenna_ports:
                raise ValueError("CDL UE panel antenna count must equal PUSCH TX ports")
            rx_count = self.bs_panel.num_antennas
        else:
            if self.kind == "awgn" and pusch.num_antenna_ports != 1:
                raise ValueError("AWGN supports one TX port; use TDL or CDL for MIMO")
            rx_count = self.num_rx_ant
        if rx_count < pusch.rank:
            raise ValueError("RX antenna count must be at least the PUSCH rank")


@dataclass(frozen=True)
class SweepSettings:
    snr_db: tuple[float, ...] = (-6, -4, -2, 0, 2, 4, 6)
    num_tb_per_snr: int = 100
    batch_size: int = 8
    seed: int = 20261112
    target_block_errors: int | None = None
    min_tb_per_snr: int = 20
    ul_duty_cycle: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.snr_db, (list, tuple)) and any(
            type(item) is float and item == 0.0 and math.copysign(1.0, item) < 0.0
            for item in self.snr_db
        ):
            normalized = (0.0 if type(item) is float and item == 0.0 else item for item in self.snr_db)
            object.__setattr__(
                self, "snr_db", list(normalized) if isinstance(self.snr_db, list) else tuple(normalized),
            )

    def validate(self) -> None:
        _sequence("sweep.snr_db", self.snr_db)
        if not self.snr_db:
            raise ValueError("sweep.snr_db must contain at least one SNR point")
        for snr in self.snr_db:
            _finite("sweep.snr_db entry", snr)
        if len(set(self.snr_db)) != len(self.snr_db):
            raise ValueError("sweep.snr_db must contain distinct points")
        _positive_int("sweep.num_tb_per_snr", self.num_tb_per_snr)
        _positive_int("sweep.batch_size", self.batch_size)
        _positive_int("sweep.min_tb_per_snr", self.min_tb_per_snr)
        _int_range("sweep.seed", self.seed, 0, 2**32 - 1)
        if self.target_block_errors is not None:
            _int_range("sweep.target_block_errors", self.target_block_errors, 1,
                       self.num_tb_per_snr)
            _int_range("sweep.min_tb_per_snr", self.min_tb_per_snr, 1,
                       self.num_tb_per_snr)
        _finite("sweep.ul_duty_cycle", self.ul_duty_cycle)
        if not 0 <= self.ul_duty_cycle <= 1:
            raise ValueError("sweep.ul_duty_cycle must be in [0, 1]")


@dataclass(frozen=True)
class OllaSettings:
    target_bler: float = 0.1
    warmup_tb: int = 100
    window_tb: int = 40
    tolerance: float = 0.05
    step_db: float = 1.0
    max_offset_db: float = 20.0
    control: str = "mcs_index"
    step_mcs: float = 1.0
    max_mcs_spread: float | None = None
    mcs_axis: str = "index"

    def validate(self) -> None:
        _choice("adaptation.olla.control", self.control, ("mcs_index", "sinr_margin"))
        _choice("adaptation.olla.mcs_axis", self.mcs_axis, ("index", "ladder"))
        if self.mcs_axis == "ladder" and self.control != "mcs_index":
            raise ValueError("adaptation.olla.mcs_axis=ladder requires mcs_index control")
        _finite("adaptation.olla.target_bler", self.target_bler)
        if not 0 < self.target_bler < 1:
            raise ValueError("adaptation.olla.target_bler must be between 0 and 1 exclusive")
        _positive_int("adaptation.olla.warmup_tb", self.warmup_tb)
        _int_range("adaptation.olla.window_tb", self.window_tb, 1, self.warmup_tb)
        _finite("adaptation.olla.tolerance", self.tolerance)
        if not 0 <= self.tolerance < 1:
            raise ValueError("adaptation.olla.tolerance must be in [0, 1)")
        if self.max_mcs_spread is not None:
            _finite("adaptation.olla.max_mcs_spread", self.max_mcs_spread)
            if self.control != "mcs_index" or self.max_mcs_spread <= 0:
                raise ValueError("adaptation.olla.max_mcs_spread requires mcs_index control and a positive spread")
            if self.warmup_tb < 3 * self.window_tb:
                raise ValueError("MCS stability requires at least three warmup windows")
        for field_name in ("step_db", "max_offset_db", "step_mcs"):
            name = f"adaptation.olla.{field_name}"
            value = getattr(self, field_name)
            _finite(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be positive")

    def in_target_window(self, bler: float) -> bool:
        if isinstance(bler, bool) or not isinstance(bler, numbers.Real):
            raise ValueError("bler must be a finite real number")
        try:
            bler_val = float(bler)
        except OverflowError as exc:
            raise ValueError("bler must be a finite real number") from exc
        if not math.isfinite(bler_val):
            raise ValueError("bler must be a finite real number")
        deviation = abs(bler_val - self.target_bler)
        return deviation <= self.tolerance or math.isclose(deviation, self.tolerance)

    def fit_budget(self, num_tb_per_snr: int, warmup_tb: int | None = None) -> OllaSettings:
        """Override the warmup and shrink window_tb so the TB budgets stay valid.

        A stability gate needs three windows in both stages; when warmup is
        overridden, reserve the first half for initial MCS ramp-up so the three
        windows evaluate post-ramp behavior.
        """
        _positive_int("sweep.num_tb_per_snr", num_tb_per_snr)
        if warmup_tb is not None:
            _positive_int("adaptation.olla.warmup_tb", warmup_tb)
        warmup = self.warmup_tb if warmup_tb is None else warmup_tb
        _positive_int("adaptation.olla.warmup_tb", warmup)
        _positive_int("adaptation.olla.window_tb", self.window_tb)
        max_window = warmup
        if self.max_mcs_spread is not None:
            warmup_cap = warmup // 6 if (warmup_tb is not None and warmup >= 6) else warmup // 3
            max_window = min(warmup_cap, num_tb_per_snr // 3)
        return replace(self, warmup_tb=warmup, window_tb=max(1, min(self.window_tb, max_window)))


@dataclass(frozen=True)
class AdaptationSettings:
    srs_period_slots: int = 4
    srs_sequence_id: int = 0
    rank_tpmi_candidates: tuple[tuple[int, int], ...] | None = None
    mcs_thresholds_db: tuple[tuple[int, float], ...] = ((5, 2.0), (9, 6.0), (14, 10.0))
    sinr_margin_db: float = 1.0
    tdd_pattern: str | None = None
    srs_start_symbol: int = 10
    olla: OllaSettings | None = None
    mcs_indices: tuple[int, ...] | None = None
    tx_power_mode: str = "full_power"
    srs_estimator: str = "real"
    channel_evolution: str = "per_period"

    def rank_tpmi(self, pusch: PuschSettings) -> tuple[tuple[int, int], ...]:
        if self.rank_tpmi_candidates is None:
            return ((pusch.rank, pusch.tpmi),)
        return self.rank_tpmi_candidates

    def validate(self, cfg: SimulationConfig) -> None:
        _choice("adaptation.tx_power_mode", self.tx_power_mode, ("full_power", "per_port"))
        _choice("adaptation.srs_estimator", self.srs_estimator, ("real", "perfect"))
        _choice("adaptation.channel_evolution", self.channel_evolution, ("per_period", "continuous"))
        if self.olla is not None:
            self.olla.validate()
            if cfg.sweep.target_block_errors is not None:
                raise ValueError("adaptation.olla requires fixed TB counts; remove sweep.target_block_errors")
            if self.olla.max_mcs_spread is not None and cfg.sweep.num_tb_per_snr < 3 * self.olla.window_tb:
                raise ValueError("MCS stability requires at least three evaluation windows")
        _int_range("adaptation.srs_start_symbol", self.srs_start_symbol, 0, 10)
        self.validate_sounding_schedule()
        if self.tdd_pattern is None:
            if self.srs_start_symbol != 10:
                raise ValueError("adaptation.srs_start_symbol requires adaptation.tdd_pattern")
        else:
            self._validate_tdd(cfg)
        _int_range("adaptation.srs_sequence_id", self.srs_sequence_id, 0, 1023)
        _finite("adaptation.sinr_margin_db", self.sinr_margin_db)
        if self.sinr_margin_db < 0:
            raise ValueError("adaptation.sinr_margin_db must be nonnegative")
        if cfg.carrier.n_size_grid < 4:
            raise ValueError("SRS requires a grid with at least 4 PRBs")

        max_mcs_index = (28, 27, 28)[cfg.pusch.mcs_table - 1]
        if self.mcs_indices is not None:
            name = "adaptation.mcs_indices"
            if self.olla is None or self.olla.control != "mcs_index":
                raise ValueError(f"{name} requires adaptation.olla.control=mcs_index")
            _sequence(name, self.mcs_indices)
            if not self.mcs_indices:
                raise ValueError(f"{name} must contain at least one MCS")
            for mcs in self.mcs_indices:
                _int_range(f"{name} entry", mcs, 0, max_mcs_index)
            if len(set(self.mcs_indices)) != len(self.mcs_indices):
                raise ValueError(f"{name} contains a duplicate MCS")

        thresholds = self.mcs_thresholds_db
        _sequence("adaptation.mcs_thresholds_db", thresholds)
        if not thresholds and self.mcs_indices is None:
            raise ValueError("adaptation.mcs_thresholds_db must contain at least one MCS")
        mcs_indices = set()
        for entry in thresholds:
            _sequence("adaptation.mcs_thresholds_db entry", entry, 2)
            mcs, threshold = entry
            _int_range("adaptation MCS index", mcs, 0, max_mcs_index)
            _finite("adaptation MCS threshold", threshold)
            if mcs in mcs_indices:
                raise ValueError("adaptation.mcs_thresholds_db contains a duplicate MCS")
            mcs_indices.add(mcs)

        pairs = self.rank_tpmi(cfg.pusch)
        _sequence("adaptation.rank_tpmi_candidates", pairs)
        if not pairs:
            raise ValueError("adaptation.rank_tpmi_candidates must contain at least one pair")
        valid_pairs = set()
        for entry in pairs:
            _sequence("adaptation.rank_tpmi_candidates entry", entry, 2)
            rank, tpmi = entry
            _int_range("adaptation rank", rank, 1, min(cfg.num_rx_ant, cfg.pusch.num_antenna_ports))
            replace(cfg.pusch, rank=rank, tpmi=tpmi).validate()
            if (rank, tpmi) in valid_pairs:
                raise ValueError("adaptation.rank_tpmi_candidates contains a duplicate pair")
            valid_pairs.add((rank, tpmi))

        direct_mcs = self.olla is not None and self.olla.control == "mcs_index"
        candidate_mcs = (
            tuple(sorted(self.mcs_indices))
            if direct_mcs and self.mcs_indices is not None
            else tuple(mcs for mcs, _ in thresholds)
        )
        for rank in sorted({rank for rank, _ in valid_pairs}):
            for mcs in candidate_mcs:
                validate_grant_coderate(cfg.carrier.n_size_grid, cfg.pusch, rank=rank, mcs_index=mcs)

    def validate_sounding_schedule(self) -> None:
        """Check the slot pattern and period even when streaming without a full simulation."""
        if self.tdd_pattern is None:
            _int_range("adaptation.srs_period_slots", self.srs_period_slots, 2, 20)
            _choice("adaptation.srs_period_slots", self.srs_period_slots, (2, 4, 5, 8, 10, 16, 20))
            return
        name = "adaptation.tdd_pattern"
        if (not isinstance(self.tdd_pattern, str) or set(self.tdd_pattern) - {"D", "S", "U"}
                or "S" not in self.tdd_pattern or "U" not in self.tdd_pattern):
            raise ValueError(f"{name} must contain S and U and use only D, S, and U")
        _positive_int("adaptation.srs_period_slots", self.srs_period_slots)

    def _validate_tdd(self, cfg: SimulationConfig) -> None:
        if cfg.pusch.num_antenna_ports != 4 or cfg.pusch.precoding != "codebook":
            raise ValueError("TDD sounding requires four TX ports and codebook PUSCH precoding")
        if cfg.carrier.n_size_grid not in SRS_BANDWIDTHS_PRB:
            raise ValueError("TDD sounding requires a standard B_SRS=0 bandwidth that covers the full grid")
        if cfg.sweep.ul_duty_cycle != 1.0:
            raise ValueError("TDD goodput already counts the pattern; sweep.ul_duty_cycle must be 1")


@dataclass(frozen=True)
class SimulationConfig:
    carrier: CarrierSettings = field(default_factory=CarrierSettings)
    pusch: PuschSettings = field(default_factory=PuschSettings)
    channel: ChannelSettings = field(default_factory=ChannelSettings)
    sweep: SweepSettings = field(default_factory=SweepSettings)
    precision: str = "single"
    adaptation: AdaptationSettings | None = None

    @property
    def slot_duration_s(self) -> float:
        return 0.001 * 15 / self.carrier.subcarrier_spacing_khz

    @property
    def occupied_bandwidth_hz(self) -> int:
        return 12_000 * self.carrier.subcarrier_spacing_khz * self.carrier.n_size_grid

    @property
    def num_rx_ant(self) -> int:
        if self.channel.kind == "cdl":
            return self.channel.bs_panel.num_antennas
        return self.channel.num_rx_ant

    def validate(self) -> None:
        _choice("precision", self.precision, ("single", "double"))
        self.carrier.validate()
        self.pusch.validate()
        self.channel.validate(self.pusch)
        self.sweep.validate()
        for snr_db in self.sweep.snr_db:
            checked_noise_variance(snr_db, self.precision)
        if self.adaptation is None:
            validate_grant_coderate(self.carrier.n_size_grid, self.pusch)
        else:
            self.adaptation.validate(self)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if self.adaptation is None:
            del values["adaptation"]
        else:
            if self.adaptation.olla is None:
                del values["adaptation"]["olla"]
            if self.adaptation.srs_estimator == "real":
                del values["adaptation"]["srs_estimator"]
            if self.adaptation.channel_evolution == "per_period":
                del values["adaptation"]["channel_evolution"]
        return values


_SECTIONS = {
    SimulationConfig: {
        "carrier": CarrierSettings,
        "pusch": PuschSettings,
        "channel": ChannelSettings,
        "sweep": SweepSettings,
        "adaptation": AdaptationSettings,
    },
    PuschSettings: {"dmrs": DmrsSettings},
    ChannelSettings: {"ue_panel": PanelSettings, "bs_panel": PanelSettings},
    AdaptationSettings: {"olla": OllaSettings},
}
_ARRAY_FIELDS = {
    PuschSettings: ("symbol_allocation",),
    DmrsSettings: ("port_set", "n_id"),
    PanelSettings: ("orientation_deg",),
    ChannelSettings: ("ue_yaw_offsets_deg",),
    SweepSettings: ("snr_db",),
    AdaptationSettings: ("rank_tpmi_candidates", "mcs_thresholds_db", "mcs_indices"),
}


def _settings(data: Any, cls, name: str):
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    unknown = data.keys() - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {name} field(s): {', '.join(sorted(unknown))}")
    values = dict(data)
    if cls is PanelSettings and values.get("polarization") == "dual" and "polarization_type" not in values:
        values["polarization_type"] = "cross"
    if cls is AdaptationSettings:
        olla = values.get("olla")
        if isinstance(olla, dict) and "control" not in olla:
            uses_mcs_state = (
                "step_mcs" in olla
                or "mcs_axis" in olla
                or olla.get("max_mcs_spread") is not None
                or values.get("mcs_indices") is not None
            )
            values["olla"] = {**olla, "control": "mcs_index" if uses_mcs_state else "sinr_margin"}
    for key, child_class in _SECTIONS.get(cls, {}).items():
        if key in values:
            if child_class in (AdaptationSettings, OllaSettings) and values[key] is None:
                continue
            values[key] = _settings(values[key], child_class, f"{name}.{key}")
    for key in _ARRAY_FIELDS.get(cls, ()):
        if isinstance(values.get(key), list):
            values[key] = tuple(values[key])
            if cls is SweepSettings and key == "snr_db":
                values[key] = tuple(
                    0.0 if type(item) is float and item == 0.0 else item
                    for item in values[key]
                )
            if cls is AdaptationSettings:
                values[key] = tuple(tuple(entry) if isinstance(entry, list) else entry
                                    for entry in values[key])
    return cls(**values)


def normalize_config_value(value):
    """Compare live settings and JSON summaries without rounding large integers."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (list, tuple)):
        return [normalize_config_value(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize_config_value(item) for key, item in value.items()}
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant is not allowed: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON object key is not allowed: {key!r}")
        obj[key] = value
    return obj


def _validate_json_tree(value: Any, depth: int = 0) -> None:
    # The C decoder can accept deeper structures than subsequent recursive
    # normalization and comparison. Keep a margin for those operations.
    if isinstance(value, (dict, list)):
        if depth >= 128:
            raise ValueError("JSON nesting exceeds 128 levels")
        for item in value.values() if isinstance(value, dict) else value:
            _validate_json_tree(item, depth + 1)
    elif type(value) in (int, float):
        _finite("JSON number", value)


def loads_strict_json(text: str) -> Any:
    """Reject excessive nesting, duplicate keys and out-of-range numbers."""
    try:
        data = json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        _validate_json_tree(data)
        return data
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc


def with_rx_antennas(
    cfg: SimulationConfig,
    *,
    rx_ant: int | None = None,
    bs_panel: PanelSettings | None = None,
    shift_snr: bool = False,
) -> SimulationConfig:
    """Return a validated copy of cfg with updated RX antenna count or CDL BS panel."""
    if not isinstance(cfg, SimulationConfig):
        raise ValueError("cfg must be a SimulationConfig instance")
    if type(shift_snr) is not bool:
        raise ValueError("shift_snr must be true or false")
    if rx_ant is not None and bs_panel is not None:
        raise ValueError("Specify at most one of rx_ant and bs_panel")
    if rx_ant is None and bs_panel is None:
        return cfg
    if bs_panel is not None and not isinstance(bs_panel, PanelSettings):
        raise ValueError("bs_panel must be a PanelSettings instance")

    old_rx = cfg.num_rx_ant
    if cfg.channel.kind == "cdl":
        if bs_panel is not None:
            panel = bs_panel
            panel.validate("channel.bs_panel")
        else:
            panel = canonical_bs_panel(rx_ant, cfg.channel.bs_panel)
        updated_channel = replace(cfg.channel, bs_panel=panel)
        new_rx = panel.num_antennas
    else:
        if bs_panel is not None:
            raise ValueError(
                f"BS panel geometry override requires channel.kind='cdl', got {cfg.channel.kind!r}; "
                "use --rx-ant instead."
            )
        _positive_int("channel.num_rx_ant", rx_ant)
        updated_channel = replace(cfg.channel, num_rx_ant=rx_ant)
        new_rx = rx_ant

    updated_sweep = cfg.sweep
    if shift_snr and cfg.channel.kind == "cdl" and new_rx != old_rx:
        delta = float(rx_array_gain_shift_db(new_rx, old_rx))
        shifted = tuple(0.0 if (float(snr) - delta) == 0.0 else float(snr) - delta for snr in cfg.sweep.snr_db)
        updated_sweep = replace(cfg.sweep, snr_db=shifted)

    updated = replace(cfg, channel=updated_channel, sweep=updated_sweep)
    updated.validate()
    return updated


def load_config(path: str | Path | None = None) -> SimulationConfig:
    """Load strictly named settings from JSON, filling omitted fields with defaults."""
    if path is None:
        config = SimulationConfig()
    else:
        data = loads_strict_json(Path(path).read_text(encoding="utf-8-sig"))
        config = _settings(data, SimulationConfig, "configuration")
    config.validate()
    return config
