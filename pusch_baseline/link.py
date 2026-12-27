"""Frequency-domain NR PUSCH link using Sionna PHY."""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor, isfinite, isnan, log2, radians, sqrt

import numpy as np
import torch
from numpy import random
from scipy.constants import speed_of_light
from sionna.phy import Block, config as sionna_config
from sionna.phy.channel import AWGN, ApplyOFDMChannel, cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.nr import (
    LayerMapper,
    PUSCHConfig,
    PUSCHPilotPattern,
    PUSCHPrecoder,
    PUSCHReceiver,
    PUSCHTransmitter,
    TBEncoder,
)
from sionna.phy.nr.pusch_config import check_pusch_configs
from sionna.phy.ofdm import BasePilotChannelEstimator, ResourceGrid, ResourceGridMapper
from sionna.phy.utils import expand_to_rank

from .config import SimulationConfig, checked_noise_variance
from .dmrs_lmmse import DmrsLmmseEstimator
from .fast_ldpc import FastTBDecoder
from .low_rate_tb import low_rate_plan, low_rate_tb
from .multi_rank_detector import MultiRankLmmseDetector
from .rank_one_detector import RankOneDetector


class _OrientationSampledCdl:
    """Choose one of the configured UE yaws for each CIR trajectory in a batch."""

    def __init__(self, models, seed):
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        model_tuple = tuple(models)
        if not model_tuple or not all(callable(item) for item in model_tuple):
            raise ValueError("models must be a non-empty sequence of callable CIR models")
        self._models = model_tuple
        self._seed = int(seed) ^ 0x594157
        self.rewind()

    @property
    def device(self):
        return self._models[0].device

    def rewind(self):
        # Keep orientation draws independent of the Sionna fading stream.
        self._rng = random.default_rng(self._seed)

    def __call__(self, batch_size, num_time_steps, sampling_frequency):
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
            raise ValueError("batch_size must be a positive integer")
        batch_size = int(batch_size)
        if batch_size == 1:
            model = self._models[int(self._rng.integers(len(self._models)))]
            return model(1, num_time_steps, sampling_frequency)
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        choices = self._rng.integers(len(self._models), size=batch_size).tolist()
        groups: dict[int, list[int]] = {}
        for index, choice in enumerate(choices):
            groups.setdefault(choice, []).append(index)
        if len(groups) == 1:
            choice = next(iter(groups))
            return self._models[choice](batch_size, num_time_steps, sampling_frequency)
        out_a = out_tau = None
        for choice in sorted(groups):
            positions = groups[choice]
            sub_a, sub_tau = self._models[choice](len(positions), num_time_steps, sampling_frequency)
            if out_a is None:
                out_a = torch.empty((batch_size, *sub_a.shape[1:]), dtype=sub_a.dtype, device=sub_a.device)
                out_tau = torch.empty((batch_size, *sub_tau.shape[1:]), dtype=sub_tau.dtype, device=sub_tau.device)
            idx = torch.as_tensor(positions, dtype=torch.long, device=sub_a.device)
            out_a.index_copy_(0, idx, sub_a)
            out_tau.index_copy_(0, idx, sub_tau)
        return out_a, out_tau


class PairedCir:
    """Give an eager CIR model its own rewindable Sionna PyTorch RNG stream.

    Custom models using other random generators or mutable state must manage
    their own replay. The caller's PUSCH random stream is restored after each
    invocation.
    """

    def __init__(self, model, seed: int):
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        self._model = model
        device = getattr(model, "device", None)
        self._device = None if device is None else str(device)
        channel_seed = int(seed) ^ 0x9E3779B9
        self._initial_state = torch.Generator(
            device=sionna_config.torch_rng(self._device).device,
        ).manual_seed(channel_seed).get_state()
        self.rewind()

    def rewind(self) -> None:
        self._state = self._initial_state
        if isinstance(self._model, _OrientationSampledCdl):
            self._model.rewind()

    def __call__(self, batch_size, num_time_steps, sampling_frequency):
        rng = sionna_config.torch_rng(self._device)
        caller_state = rng.get_state()
        rng.set_state(self._state)
        try:
            response = self._model(batch_size, num_time_steps, sampling_frequency)
            self._state = rng.get_state()
            return response
        finally:
            rng.set_state(caller_state)

    def sample(self, batch_size, sample_times, sampling_frequency, *, precision: str | None = None):
        """Sample a single-slot CIR batch on exact NR normal-CP symbol starts."""
        from .continuous_channel import sample_slot_cir

        rng = sionna_config.torch_rng(self._device)
        caller_state = rng.get_state()
        rng.set_state(self._state)
        try:
            response = sample_slot_cir(
                self._model, batch_size, sample_times, sampling_frequency, precision=precision,
            )
            self._state = rng.get_state()
            return response
        finally:
            rng.set_state(caller_state)


def _fast_prng_seq(length: int, c_init: int) -> np.ndarray:
    """Exact 3GPP TS 38.211 §5.2.1 Gold PRNG sequence using 28-bit parallel shifts."""
    if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)):
        raise ValueError("PRNG length must be a nonnegative integer")
    if isinstance(c_init, (bool, np.bool_)) or not isinstance(c_init, (int, np.integer)):
        raise ValueError("PRNG c_init must be an integer")
    length = int(length)
    if length < 0:
        raise ValueError("PRNG length must be nonnegative")
    if length == 0:
        return np.empty(0, dtype=np.int32)
    mask28 = 0x0FFFFFFF
    s1 = 1
    s2 = int(c_init) & 0x7FFFFFFF
    # Advance by N_C = 1600 = 57 * 28 + 4 bits.
    for _ in range(57):
        n1 = (s1 ^ (s1 >> 3)) & mask28
        n2 = (s2 ^ (s2 >> 1) ^ (s2 >> 2) ^ (s2 >> 3)) & mask28
        s1 = (s1 >> 28) | (n1 << 3)
        s2 = (s2 >> 28) | (n2 << 3)
    n1 = (s1 ^ (s1 >> 3)) & 0xF
    n2 = (s2 ^ (s2 >> 1) ^ (s2 >> 2) ^ (s2 >> 3)) & 0xF
    s1 = (s1 >> 4) | (n1 << 27)
    s2 = (s2 >> 4) | (n2 << 27)

    num_words = (length + 27) // 28
    words = np.empty(num_words, dtype="<u4")
    for idx in range(num_words):
        words[idx] = (s1 ^ s2) & mask28
        n1 = (s1 ^ (s1 >> 3)) & mask28
        n2 = (s2 ^ (s2 >> 1) ^ (s2 >> 2) ^ (s2 >> 3)) & mask28
        s1 = (s1 >> 28) | (n1 << 3)
        s2 = (s2 >> 28) | (n2 << 3)
    bits = np.unpackbits(words.view(np.uint8).reshape(num_words, 4), axis=1, bitorder="little")
    return bits[:, :28].reshape(-1)[:length].astype(np.int32, copy=False)


@lru_cache(maxsize=512)
def _cached_prng_seq(length: int, c_init: int) -> np.ndarray:
    seq = _fast_prng_seq(length, c_init)
    seq.setflags(write=False)
    return seq


def _prime_tb_scrambler(scrambler, length: int) -> None:
    """Pre-populate a TB5GScrambler using the fast cached Gold PRNG."""
    c_inits = getattr(scrambler, "_c_init", None)
    if scrambler is None or not c_inits or length <= 0:
        return
    num_streams = len(c_inits)
    if num_streams == 1:
        seq = _cached_prng_seq(length, int(c_inits[0]))
        scrambler._sequence = torch.tensor(seq, dtype=scrambler.dtype, device=scrambler.device)
        scrambler._input_shape = torch.Size((1, 1, length))
    else:
        seqs = [_cached_prng_seq(length, int(c)) for c in c_inits]
        stacked = np.stack(seqs, axis=0)
        scrambler._sequence = torch.tensor(stacked, dtype=scrambler.dtype, device=scrambler.device)
        scrambler._input_shape = torch.Size((num_streams, length))
    scrambler._built = True
    if getattr(scrambler, "_multi_stream", False) and not getattr(scrambler, "_fast_stream_checked", False):
        orig_call = scrambler.call

        def checked_call(x, binary=None):
            if x.ndim < 2 or x.shape[-2] != num_streams:
                raise ValueError("Dimension of axis=-2 must be equal to len(n_rnti).")
            return orig_call(x, binary=binary)

        scrambler.call = checked_call
        scrambler._fast_stream_checked = True


class _NrPuschConfig(PUSCHConfig):
    """Keep the grant, Sionna waveform and scheduler on the same NR TBS."""

    def _dmrs_cache_key(self):
        return (
            self.carrier.slot_number,
            self.carrier.n_cell_id,
            self.carrier.n_size_grid,
            self.carrier.cyclic_prefix,
            self.carrier.subcarrier_spacing,
            self.n_size_bwp,
            getattr(self, "n_start_bwp", None),
            self.transform_precoding,
            self.num_layers,
            self.mapping_type,
            tuple(self.symbol_allocation),
            self.dmrs.config_type,
            self.dmrs.length,
            self.dmrs.additional_position,
            self.dmrs.num_cdm_groups_without_data,
            tuple(self.dmrs.dmrs_port_set),
            tuple(self.dmrs.n_id) if isinstance(self.dmrs.n_id, (list, tuple)) else self.dmrs.n_id,
            self.dmrs.n_scid,
            self.dmrs.type_a_position,
        )

    @property
    def dmrs_grid(self):
        key = self._dmrs_cache_key()
        cached = getattr(self, "_cached_dmrs_grid", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        self.check_config()
        reset_dmrs_port_set = False
        if len(self.dmrs.dmrs_port_set) == 0:
            self.dmrs.dmrs_port_set = list(range(self.num_layers))
            reset_dmrs_port_set = True
        try:
            num_ports = len(self.dmrs.dmrs_port_set)
            a_tilde = np.zeros(
                (num_ports, self.num_subcarriers, self.carrier.num_symbols_per_slot),
                dtype=complex,
            )
            n = np.asarray(self.n, dtype=np.intp)
            deltas = self.dmrs.deltas
            w_f = self.dmrs.w_f
            w_t = self.dmrs.w_t
            cfg_type = self.dmrs.config_type
            stride = 4 if cfg_type == 1 else 6
            kp_step = 2 if cfg_type == 1 else 1
            inv_sqrt2 = 1.0 / sqrt(2.0)
            for l_bar in self.l_bar:
                for l_prime in self.l_prime:
                    sym = self.l_ref + l_bar + l_prime
                    c = _cached_prng_seq(2 * self.num_subcarriers, int(self.c_init(sym)))
                    r = inv_sqrt2 * ((1 - 2 * c[::2]) + 1j * (1 - 2 * c[1::2]))
                    r0 = r[2 * n]
                    r1 = r[2 * n + 1]
                    for j_ind in range(num_ports):
                        base_k = stride * n + deltas[j_ind]
                        wt_val = w_t[l_prime][j_ind]
                        a_tilde[j_ind, base_k, sym] = r0 * (w_f[0][j_ind] * wt_val)
                        a_tilde[j_ind, base_k + kp_step, sym] = r1 * (w_f[1][j_ind] * wt_val)
            grid = self.dmrs.beta * a_tilde
        finally:
            if reset_dmrs_port_set:
                self.dmrs.dmrs_port_set = []
        grid.setflags(write=False)
        self._cached_dmrs_grid = (key, grid)
        return grid

    @property
    def tb_size(self):
        re_per_prb = min(156, self.num_res_per_prb - self.num_ov)
        num_re = re_per_prb * self.num_resource_blocks
        rate = float(self.tb.target_coderate)
        info = num_re * self.num_layers * self.tb.num_bits_per_symbol * rate * self.tb.tb_scaling
        if info <= 3824:
            # Step 3 uses floor and the native 38.214 Table 5.1.3.2-1 lookup.
            return super().tb_size

        # TS 38.214 §§6.1.4.2 and 5.1.3.2 step 4: retain fractional N_info
        # and round positive half-integers upwards before determining C.
        quantum = 2 ** (floor(log2(info - 24)) - 5)
        quantized = max(3840, quantum * floor((info - 24) / quantum + 0.5))
        if rate <= 0.25:
            blocks = ceil((quantized + 24) / 3816)
        elif quantized > 8424:
            blocks = ceil((quantized + 24) / 8424)
        else:
            blocks = 1
        return 8 * blocks * ceil((quantized + 24) / (8 * blocks)) - 24


def _pusch_config(cfg: SimulationConfig) -> _NrPuschConfig:
    carrier = cfg.carrier
    grant = cfg.pusch
    dmrs = grant.dmrs
    pc = _NrPuschConfig()
    pc.carrier.cyclic_prefix = "normal"
    pc.carrier.subcarrier_spacing = carrier.subcarrier_spacing_khz
    pc.carrier.n_size_grid = carrier.n_size_grid
    pc.carrier.n_cell_id = carrier.cell_id
    pc.carrier.slot_number = carrier.slot_number
    pc.num_antenna_ports = grant.num_antenna_ports
    pc.num_layers = grant.rank
    pc.precoding = grant.precoding
    pc.tpmi = grant.tpmi
    pc.n_rnti = grant.rnti
    pc.mapping_type = grant.mapping_type
    pc.symbol_allocation = list(grant.symbol_allocation)
    pc.transform_precoding = False
    pc.dmrs.config_type = dmrs.config_type
    pc.dmrs.length = dmrs.length
    pc.dmrs.additional_position = dmrs.additional_position
    pc.dmrs.num_cdm_groups_without_data = dmrs.num_cdm_groups_without_data
    pc.dmrs.dmrs_port_set = grant.dmrs_ports
    pc.dmrs.n_id = dmrs.n_id
    pc.dmrs.n_scid = dmrs.n_scid
    pc.dmrs.type_a_position = dmrs.type_a_position
    pc.tb.mcs_index = grant.mcs_index
    pc.tb.mcs_table = grant.mcs_table
    pc.tb.n_id = grant.data_scrambling_id
    pc.check_config()
    if pc.num_coded_bits <= 0:
        raise ValueError("The configured grant has no data resource elements.")
    low_rate_plan(pc, allow_low_rate=True)
    return pc


def _panel(panel, carrier_frequency, precision):
    return PanelArray(
        num_rows_per_panel=panel.rows,
        num_cols_per_panel=panel.cols,
        polarization=panel.polarization,
        polarization_type=panel.polarization_type,
        antenna_pattern=panel.pattern,
        carrier_frequency=carrier_frequency,
        element_vertical_spacing=panel.vertical_spacing_lambda,
        element_horizontal_spacing=panel.horizontal_spacing_lambda,
        precision=precision,
    )


def build_cir_model(cfg, resource_grid, channel_model_factory):
    params = cfg.channel
    if params.kind == "custom":
        model = channel_model_factory(cfg, resource_grid)
        if not callable(model):
            raise TypeError("channel_model_factory must return a callable CIR model.")
        return model

    frequency = params.carrier_frequency_ghz * 1e9
    speed = params.ue_speed_kmh / 3.6
    model_args = dict(
        model=params.profile,
        delay_spread=params.delay_spread_ns * 1e-9,
        carrier_frequency=frequency,
        min_speed=speed,
        max_speed=speed,
        spec_version="16.1",
        precision=cfg.precision,
    )
    if params.kind == "tdl":
        return TDL(
            **model_args,
            los_angle_of_arrival=np.pi / 4,
            num_rx_ant=cfg.num_rx_ant,
            num_tx_ant=cfg.pusch.num_antenna_ports,
        )
    ut_array = _panel(params.ue_panel, frequency, cfg.precision)
    bs_array = _panel(params.bs_panel, frequency, cfg.precision)
    yaw, pitch, roll = params.ue_panel.orientation_deg
    bs_orientation = [radians(angle) for angle in params.bs_panel.orientation_deg]

    def cdl(yaw_offset):
        return CDL(
            **model_args,
            ut_array=ut_array,
            bs_array=bs_array,
            direction="uplink",
            ut_orientation=[radians(yaw + yaw_offset), radians(pitch), radians(roll)],
            bs_orientation=bs_orientation,
        )

    if params.ue_yaw_offsets_deg:
        models = tuple(cdl(offset) for offset in params.ue_yaw_offsets_deg)
        return _OrientationSampledCdl(models, cfg.sweep.seed)
    return cdl(0.0)


def precoder_amplitude_scale(matrix, num_tx_ports, mode):
    """Set the data-RE power of the precoder to the configured power budget."""
    if mode not in ("full_power", "per_port"):
        raise ValueError(f"Unsupported tx_power_mode {mode!r}; expected 'full_power' or 'per_port'.")
    if isinstance(num_tx_ports, (bool, np.bool_)) or not isinstance(num_tx_ports, (int, np.integer)) or int(num_tx_ports) < 1:
        raise ValueError("num_tx_ports must be a positive integer.")
    num_tx_ports = int(num_tx_ports)
    if matrix is not None:
        arr = np.asarray(matrix)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1 or arr.dtype.kind not in ("f", "c", "i", "u"):
            raise ValueError("Precoder matrix must be a non-empty numeric 2D array.")
        arr_c = np.ascontiguousarray(arr, dtype=np.complex128)
        if not np.isfinite(arr_c.view(np.float64)).all():
            raise ValueError("Precoder matrix must contain only finite values.")
        port_powers = (arr_c.real**2 + arr_c.imag**2).sum(axis=1)
    else:
        port_powers = None
    if mode == "per_port":
        # Independent, unit-energy layers give each port the energy in its row.
        peak_port_power = float(port_powers.max()) if port_powers is not None else 1.0
        if not isfinite(peak_port_power) or peak_port_power <= 0.0:
            raise ValueError("Precoder matrix must have positive finite per-port power.")
        return 1 / sqrt(num_tx_ports * peak_port_power)
    total_power = float(port_powers.sum()) if port_powers is not None else float(num_tx_ports)
    if not isfinite(total_power) or total_power <= 0.0:
        raise ValueError("Precoder matrix must have positive finite total power.")
    return 1 / sqrt(total_power)


def _build_channel(cfg, resource_grid, cir_model):
    params = cfg.channel
    perfect_csi = params.estimator == "perfect"
    precision = cfg.precision
    if params.kind == "awgn":
        noise = AWGN(precision=precision)

        def apply_awgn(x, no):
            # One TX port into identical unit-gain links, with independent RX noise.
            y = noise(x.expand(-1, -1, cfg.num_rx_ant, -1, -1), no)
            if perfect_csi:
                h = torch.ones(
                    [x.shape[0], 1, cfg.num_rx_ant, 1, 1,
                     resource_grid.num_ofdm_symbols, resource_grid.fft_size],
                    dtype=x.dtype, device=x.device,
                )
                return y, h
            return y

        return apply_awgn

    from .continuous_channel import _normal_cp_symbol_starts

    first_symbol = 14 * cfg.carrier.slot_number + cfg.pusch.symbol_allocation[0]
    num_symbols = resource_grid.num_ofdm_symbols
    times = _normal_cp_symbol_starts(first_symbol + np.arange(num_symbols), cfg.carrier.subcarrier_spacing_khz)
    times = times - _normal_cp_symbol_starts(first_symbol, cfg.carrier.subcarrier_spacing_khz)
    frequencies = subcarrier_frequencies(
        resource_grid.fft_size, resource_grid.subcarrier_spacing, precision=precision,
    )
    sampling_frequency = 14 / cfg.slot_duration_s
    apply_ofdm = ApplyOFDMChannel(precision=precision)

    def apply_channel(x, no):
        a, tau = cir_model.sample(x.shape[0], times, sampling_frequency, precision=precision)
        h = cir_to_ofdm_channel(frequencies, a, tau, normalize=params.normalize)
        y = apply_ofdm(x, h, no)
        return (y, h) if perfect_csi else y

    return apply_channel


def _tb_codec_key(pc, precision, device):
    return (
        int(pc.tb_size),
        int(pc.num_coded_bits),
        float(pc.tb.target_coderate),
        int(pc.tb.num_bits_per_symbol),
        pc.num_layers,
        pc.n_rnti,
        pc.carrier.n_cell_id if pc.tb.n_id is None else pc.tb.n_id,
        precision,
        device,
    )


def _shared_tb_codec(pc, precision, cache):
    """Build or reuse a native (TBEncoder, FastTBDecoder) pair."""
    device = sionna_config.device
    key = _tb_codec_key(pc, precision, device)
    if cache is not None and key in cache:
        tb_decoder = cache[key]
        return tb_decoder._tb_encoder, tb_decoder
    n_id = pc.carrier.n_cell_id if pc.tb.n_id is None else pc.tb.n_id
    encoder = TBEncoder(
        target_tb_size=int(pc.tb_size),
        num_coded_bits=int(pc.num_coded_bits),
        target_coderate=float(pc.tb.target_coderate),
        num_bits_per_symbol=int(pc.tb.num_bits_per_symbol),
        num_layers=pc.num_layers,
        n_rnti=[pc.n_rnti],
        n_id=[n_id],
        channel_type="PUSCH",
        codeword_index=0,
        use_scrambler=True,
        verbose=False,
        precision=precision,
        device=device,
    )
    _prime_tb_scrambler(encoder.scrambler, int(encoder.cw_lengths_sum))
    tb_decoder = FastTBDecoder(encoder, precision=precision, device=device)
    if cache is not None:
        # Store decoder directly under key (matching legacy tb_decoder_cache shape);
        # TBEncoder is recovered via tb_decoder._tb_encoder without adding extra keys.
        cache[key] = tb_decoder
    return encoder, tb_decoder


class _SharedPuschTransmitter(PUSCHTransmitter):
    """PUSCHTransmitter subclass that accepts prebuilt/shared TB and grid blocks."""

    def __init__(
        self,
        pusch_config: PUSCHConfig,
        *,
        tb_encoder,
        layer_mapper,
        mapper,
        pilot_pattern,
        resource_grid,
        resource_grid_mapper,
        precision: str | None = None,
        device: str | None = None,
    ):
        Block.__init__(self, precision=precision, device=device)
        self._return_bits = False
        self._output_domain = "freq"
        self._verbose = False
        pusch_configs = [pusch_config]
        params = check_pusch_configs(pusch_configs)
        for key, value in params.items():
            setattr(self, f"_{key}", value)
        self._pusch_configs = pusch_configs
        self._tb_encoder = tb_encoder
        self._layer_mapper = layer_mapper
        self._mapper = mapper
        self._pilot_pattern = pilot_pattern
        self._resource_grid = resource_grid
        self._resource_grid_mapper = resource_grid_mapper
        if self._precoding == "codebook":
            self._precoder = PUSCHPrecoder(
                self._precoding_matrices, precision=self.precision, device=self.device,
            )
        else:
            self._precoder = None
        self._ofdm_modulator = None


def _value_batch_size(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    shape = getattr(value, "shape", None)
    if shape:
        return int(shape[0])
    if value is not None:
        try:
            return len(value)
        except TypeError:
            return None
    return None


def _graph_batch_key(args, kwargs=None):
    for arg in args:
        batch = _value_batch_size(arg)
        if batch is not None:
            return batch
    if kwargs:
        for name in ("tx_grid", "noiseless_signal", "channel_response", "payload"):
            batch = _value_batch_size(kwargs.get(name))
            if batch is not None:
                return batch
    return None


def make_adaptive_phy_graph_cache():
    """Capture warmed-up PHY operations and limit the number of live wrappers."""
    @lru_cache(maxsize=128)
    def compile_operation(operation):
        # The first call builds Sionna's shape-dependent scramblers and buffers.
        # Capture subsequent calls per batch size so varying batches do not hit
        # Dynamo's per-function recompile limit, falling back cleanly if needed.
        compiled_by_key = {}
        primed = set()

        def execute(*args, **kwargs):
            uses_shared_signal = kwargs.get("noiseless_signal") is not None
            uses_tx_grid = kwargs.get("tx_grid") is not None
            key = (_graph_batch_key(args, kwargs), uses_shared_signal, uses_tx_grid)
            if key not in primed:
                result = operation(*args, **kwargs)
                primed.add(key)
                return result
            runner = compiled_by_key.get(key)
            if runner is None:
                if len(compiled_by_key) >= 4:
                    return operation(*args, **kwargs)
                runner = torch.compile(
                    operation, backend="eager", fullgraph=True, dynamic=False, isolate_recompiles=True,
                )
                compiled_by_key[key] = runner
            try:
                return runner(*args, **kwargs)
            except torch._dynamo.exc.FailOnRecompileLimitHit:
                compiled_by_key[key] = operation
                return operation(*args, **kwargs)

        return execute

    return compile_operation


def _grid_cache_key(cfg: SimulationConfig, pc: _NrPuschConfig, device):
    return (
        "grid",
        cfg.carrier.subcarrier_spacing_khz,
        pc.precoding,
        pc._dmrs_cache_key(),
        cfg.precision,
        device,
    )


def _mask_cache_key(cfg: SimulationConfig, pc: PUSCHConfig, device):
    return (
        "mask",
        cfg.carrier.subcarrier_spacing_khz,
        cfg.carrier.n_size_grid,
        pc.num_layers,
        pc.mapping_type,
        tuple(pc.symbol_allocation),
        pc.dmrs.config_type,
        pc.dmrs.length,
        pc.dmrs.additional_position,
        pc.dmrs.num_cdm_groups_without_data,
        pc.dmrs.type_a_position,
        cfg.precision,
        device,
    )


class _DmrsLsEstimator(BasePilotChannelEstimator):
    """PUSCH LS despreading with Sionna pilot extraction and linear interpolation."""

    def __init__(self, resource_grid, pc, *, precision):
        super().__init__(
            resource_grid, interpolation_type="lin", precision=precision, device=resource_grid.device,
        )
        pilots = resource_grid.pilot_pattern.pilots.to(dtype=self.cdtype, device=self.device)
        self._length = pc.dmrs.length
        # Each frequency block contains two tones per CDM group. Short grants
        # may use fewer DM-RS pairs than the configured maximum.
        width = 2 * pc.dmrs.num_cdm_groups_without_data
        num_symbols = len(pc.dmrs_symbol_indices)
        self._occ_shape = (
            num_symbols // self._length, self._length, pilots.shape[-1] // (num_symbols * width), width,
        )
        active = pilots != 0
        self.register_buffer("_active_pilots", active)
        self.register_buffer("_divisor", torch.where(active, pilots, 1.0))
        self.register_buffer("_pilot_power", self._divisor.abs().square())
        finfo = torch.finfo(self.dtype)
        self._max_val = float(finfo.max)
        min_pilot_amp = float(self._divisor.abs().amin().item()) if self._divisor.numel() > 0 else 1.0
        self._max_safe_y = self._max_val / (16.0 * max(1.0, 1.0 / max(min_pilot_amp, float(finfo.tiny))))

    def call(self, y, no):
        y_pilots = self._extract_pilots(y)
        if y_pilots.numel() == 0:
            h_hat, err_var = self.estimate_at_pilot_locations(y_pilots, no)
            return self._interpol(h_hat, err_var)
        compiling = torch.compiler.is_compiling()
        y_real = torch.view_as_real(y_pilots.resolve_conj())
        if y_pilots.shape[0] == 1 and y_pilots.shape[1] == 1:
            y_min, y_max = y_real.aminmax()
            y_peak = y_max.abs().maximum(y_min.abs())
            no_prescale = not compiling and (
                not torch.isfinite(y_peak).item() or y_peak.item() <= self._max_safe_y
            )
            if not no_prescale:
                pre_scale = torch.where(
                    torch.isfinite(y_peak) & (y_peak > self._max_safe_y),
                    y_peak / self._max_safe_y,
                    torch.ones_like(y_peak),
                )
        else:
            y_min, y_max = y_real.flatten(2).aminmax(dim=-1)
            y_peak = y_max.abs().maximum(y_min.abs())
            no_prescale = not compiling and not bool(
                (torch.isfinite(y_peak) & (y_peak > self._max_safe_y)).any()
            )
            if not no_prescale:
                pre_scale = torch.where(
                    torch.isfinite(y_peak) & (y_peak > self._max_safe_y),
                    y_peak / self._max_safe_y,
                    torch.ones_like(y_peak),
                )
        if no_prescale:
            h_hat, err_var = self.estimate_at_pilot_locations(y_pilots, no)
            return self._interpol(h_hat, err_var)
        scale_pilots = pre_scale if pre_scale.ndim == 0 else pre_scale[:, :, None, None, None, None]
        scaled_y = torch.where(scale_pilots > 1.0, y_pilots / scale_pilots, y_pilots)
        h_hat, err_var = self.estimate_at_pilot_locations(scaled_y, no)
        h_hat, err_var = self._interpol(h_hat, err_var)
        scale_grid = pre_scale if pre_scale.ndim == 0 else pre_scale[:, :, None, None, None, None, None]
        active_scale = scale_grid > 1.0
        cap = self._max_val / scale_grid
        h_r = torch.where(active_scale, h_hat.real.clamp(min=-cap, max=cap) * scale_grid, h_hat.real)
        h_i = torch.where(active_scale, h_hat.imag.clamp(min=-cap, max=cap) * scale_grid, h_hat.imag)
        return torch.complex(h_r, h_i), err_var

    def estimate_at_pilot_locations(self, y_pilots, no):
        h = torch.where(self._active_pilots, y_pilots / self._divisor, 0.0)
        h = h.unflatten(-1, self._occ_shape)
        if self._length == 2:
            h = h.mean(dim=-3, keepdim=True)
        # Each port occupies two tones per frequency block. A valid tone can
        # have zero observed amplitude when superposed pilots cancel.
        h = h.sum(dim=-1, keepdim=True) * 0.5
        h = torch.where(self._active_pilots.unflatten(-1, self._occ_shape), h, 0.0).flatten(-4)
        # Keep uniform noise compact so the rank-one detector can share weights.
        no = expand_to_rank(no, y_pilots.ndim, -1)
        err_var = torch.where(self._active_pilots, (no / self._pilot_power).clamp_max(self._max_val), 0.0)
        return h, err_var / (2 * self._length)


def _build_channel_estimator(cfg: SimulationConfig, pc: PUSCHConfig, resource_grid, *,
                             grid_key=None, component_cache=None):
    estimator = cfg.channel.estimator
    if estimator == "perfect":
        return "perfect"
    if estimator == "lmmse":
        channel = cfg.channel
        delay_spread_s = 0.0
        doppler_hz = 0.0
        if channel.kind != "awgn":
            delay_spread_s = channel.delay_spread_ns * 1e-9
            doppler_hz = channel.ue_speed_kmh / 3.6 * channel.carrier_frequency_ghz * 1e9 / speed_of_light
        symbol_duration_s = cfg.slot_duration_s / 14
        est_key = ("estimator", "lmmse", grid_key, delay_spread_s, doppler_hz, symbol_duration_s)
        if component_cache is not None and est_key in component_cache:
            return component_cache[est_key]
        built = DmrsLmmseEstimator(
            resource_grid, delay_spread_s, doppler_hz,
            precision=cfg.precision, symbol_duration_s=symbol_duration_s,
        )
        if component_cache is not None:
            component_cache[est_key] = built
        return built
    if estimator == "ls":
        est_key = ("estimator", "ls", grid_key)
        if component_cache is not None and est_key in component_cache:
            return component_cache[est_key]
        built = _DmrsLsEstimator(resource_grid, pc, precision=cfg.precision)
        if component_cache is not None:
            component_cache[est_key] = built
        return built
    raise ValueError(f"Unsupported channel estimator {estimator!r}.")


def _check_noise_variance_shape(no_shape: tuple[int, ...], target_shape: tuple[int, ...] | None) -> None:
    if target_shape is None:
        return
    if len(no_shape) > len(target_shape) or any(
        dim not in (1, target) for dim, target in zip(no_shape, target_shape)
    ):
        raise ValueError(
            f"Noise variance shape {no_shape} is incompatible with received grid shape {target_shape[:3]}."
        )


def _validate_noise_variance(
    no,
    *,
    allow_inf: bool,
    dtype: torch.dtype | None = None,
    target_shape: tuple[int, ...] | None = None,
) -> None:
    """Validate noise variance eagerly so compiled graph runs reject invalid inputs like eager runs."""
    msg = (
        "Noise variance must be nonnegative and not NaN."
        if allow_inf else "Noise variance must be finite and nonnegative."
    )
    max_finite = float(torch.finfo(dtype).max) if dtype is not None else float("inf")
    if isinstance(no, torch.Tensor):
        if no.dtype == torch.bool or no.is_complex():
            raise ValueError("Noise variance must be real and nonnegative.")
        if no.numel() == 1:
            val = float(no.item())
            if isnan(val) or val < 0.0 or (not allow_inf and (not isfinite(val) or val > max_finite)):
                raise ValueError(msg)
        elif no.numel() > 1:
            lo, hi = no.aminmax()
            lo_val, hi_val = float(lo.item()), float(hi.item())
            if (
                isnan(lo_val)
                or isnan(hi_val)
                or lo_val < 0.0
                or (not allow_inf and (not isfinite(hi_val) or hi_val > max_finite))
            ):
                raise ValueError(msg)
        _check_noise_variance_shape(tuple(int(d) for d in no.shape), target_shape)
        return
    if isinstance(no, (bool, np.bool_)):
        raise ValueError("Noise variance must be real and nonnegative.")
    if isinstance(no, (int, float, np.integer, np.floating)):
        try:
            val = float(no)
        except OverflowError as exc:
            raise ValueError(msg) from exc
        if isnan(val) or val < 0.0 or (not allow_inf and (not isfinite(val) or val > max_finite)):
            raise ValueError(msg)
        return
    arr = np.asarray(no)
    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError("Noise variance must be real and nonnegative.")
    if arr.size > 0:
        arr_f = arr.astype(np.float64, copy=False)
        if (
            bool(np.isnan(arr_f).any())
            or bool((arr_f < 0).any())
            or (not allow_inf and (not bool(np.isfinite(arr_f).all()) or bool((arr_f > max_finite).any())))
        ):
            raise ValueError(msg)
    _check_noise_variance_shape(tuple(int(d) for d in arr.shape), target_shape)


def _build_grant_metadata(
    pc: PUSCHConfig,
    tx_data_power: float | None,
    tx_amplitude_scale: float,
    *,
    precoder_folded: bool = False,
) -> dict:
    metadata = {
        "waveform": "CP-OFDM",
        "tb_size_bits": int(pc.tb_size),
        "coded_bits": int(pc.num_coded_bits),
        "qam_bits_per_symbol": int(pc.tb.num_bits_per_symbol),
        "target_coderate": float(pc.tb.target_coderate),
        "allocated_prbs": int(pc.num_resource_blocks),
        "dmrs_slot_symbols": [int(index) for index in pc.dmrs_symbol_indices],
        "dmrs_ports": [int(port) for port in pc.dmrs.dmrs_port_set],
        "expected_tx_data_re_power": None if precoder_folded else float(tx_data_power),
        "effective_tx_data_re_power": (
            None if precoder_folded else float(tx_data_power) * tx_amplitude_scale**2
        ),
    }
    if precoder_folded:
        metadata["precoder_folded"] = True
    return metadata


class PuschLink:
    """Single-UE transmitter, channel and receiver for a fixed PUSCH grant."""

    def __init__(self, cfg: SimulationConfig, channel_model_factory=None, *,
                 external_channel=False, tb_decoder_cache=None, allow_low_rate=True,
                 phy_graph_cache=None, precoder_folded=False, component_cache=None):
        if precoder_folded and not external_channel:
            raise ValueError("precoder_folded requires external_channel=True")
        self._phy_graph_cache = phy_graph_cache
        pc = _pusch_config(cfg)
        if precoder_folded and (pc.precoding != "non-codebook" or pc.num_antenna_ports != pc.num_layers):
            raise ValueError(
                "precoder_folded requires non-codebook precoding with num_antenna_ports == rank"
            )
        rate_plan = low_rate_plan(pc, allow_low_rate=allow_low_rate)
        device = sionna_config.device
        qam = int(pc.tb.num_bits_per_symbol)

        if rate_plan is not None:
            tb_encoder, tb_decoder = low_rate_tb(pc, rate_plan, cfg.precision, tb_decoder_cache)
        else:
            tb_encoder, tb_decoder = _shared_tb_codec(pc, cfg.precision, tb_decoder_cache)

        grid_key = _grid_cache_key(cfg, pc, device)
        if component_cache is not None and grid_key in component_cache:
            pilot_pattern, resource_grid, resource_grid_mapper = component_cache[grid_key]
        else:
            pilot_pattern = PUSCHPilotPattern([pc], precision=cfg.precision, device=device)
            bandwidth = pc.num_subcarriers * (pc.carrier.subcarrier_spacing * 1e3)
            cp_len = np.ceil(pc.carrier.cyclic_prefix_length * bandwidth)
            resource_grid = ResourceGrid(
                num_ofdm_symbols=pc.symbol_allocation[1],
                fft_size=pc.num_subcarriers,
                subcarrier_spacing=pc.carrier.subcarrier_spacing * 1e3,
                num_tx=1,
                num_streams_per_tx=pc.num_layers,
                cyclic_prefix_length=cp_len,
                pilot_pattern=pilot_pattern,
                precision=cfg.precision,
                device=device,
            )
            resource_grid_mapper = ResourceGridMapper(
                resource_grid, precision=cfg.precision, device=device,
            )
            if component_cache is not None:
                component_cache[grid_key] = (pilot_pattern, resource_grid, resource_grid_mapper)

        mapper_key = ("mapper", qam, cfg.precision, device)
        if component_cache is not None and mapper_key in component_cache:
            mapper = component_cache[mapper_key]
        else:
            mapper = Mapper("qam", qam, precision=cfg.precision, device=device)
            if component_cache is not None:
                component_cache[mapper_key] = mapper

        lm_key = ("layer_mapper", pc.num_layers, cfg.precision, device)
        if component_cache is not None and lm_key in component_cache:
            layer_mapper = component_cache[lm_key]
        else:
            layer_mapper = LayerMapper(num_layers=pc.num_layers, precision=cfg.precision, device=device)
            if component_cache is not None:
                component_cache[lm_key] = layer_mapper

        self._binary_source = BinarySource(precision=cfg.precision)
        self._transmitter = _SharedPuschTransmitter(
            pc,
            tb_encoder=tb_encoder,
            layer_mapper=layer_mapper,
            mapper=mapper,
            pilot_pattern=pilot_pattern,
            resource_grid=resource_grid,
            resource_grid_mapper=resource_grid_mapper,
            precision=cfg.precision,
            device=device,
        )
        self.resource_grid = self._transmitter.resource_grid
        self._perfect_csi = cfg.channel.estimator == "perfect"
        channel_estimator = _build_channel_estimator(
            cfg, pc, self.resource_grid, grid_key=grid_key, component_cache=component_cache,
        )
        detector = None
        if cfg.channel.estimator == "lmmse" or cfg.num_rx_ant >= 8:
            det_kind = "rank1" if pc.num_layers == 1 else "multi_rank"
            det_key = ("detector", det_kind, _mask_cache_key(cfg, pc, device), qam)
            if component_cache is not None and det_key in component_cache:
                detector = component_cache[det_key]
            else:
                detector = (
                    RankOneDetector(self.resource_grid, qam, precision=cfg.precision)
                    if pc.num_layers == 1 else
                    MultiRankLmmseDetector(self.resource_grid, qam, precision=cfg.precision)
                )
                if component_cache is not None:
                    component_cache[det_key] = detector
        self._uses_custom_detector = detector is not None
        self._receiver = PUSCHReceiver(
            self._transmitter,
            channel_estimator=channel_estimator,
            mimo_detector=detector,
            tb_decoder=tb_decoder,
            return_tb_crc_status=True,
            input_domain="freq",
            precision=cfg.precision,
        )
        self._cir = None
        if external_channel:
            self._channel = None
            self._apply_ofdm = ApplyOFDMChannel(precision=cfg.precision)
        else:
            if cfg.channel.kind != "awgn":
                self._cir = PairedCir(
                    build_cir_model(cfg, self.resource_grid, channel_model_factory), cfg.sweep.seed,
                )
            self._channel = _build_channel(cfg, self.resource_grid, self._cir)
        self._real_dtype = torch.float64 if cfg.precision == "double" else torch.float32
        self._precision = cfg.precision
        self._num_rx_ant = int(cfg.num_rx_ant)
        self.tb_size_bits = int(pc.tb_size)
        matrix = pc.precoding_matrix
        tx_data_power = pc.num_layers if matrix is None else (abs(matrix)**2).sum()
        complex_dtype = torch.complex128 if cfg.precision == "double" else torch.complex64
        tx_power_mode = cfg.adaptation.tx_power_mode if cfg.adaptation else "full_power"
        tx_amplitude_scale = (
            1.0 if precoder_folded else
            precoder_amplitude_scale(matrix, pc.num_antenna_ports, tx_power_mode)
            if external_channel else 1.0
        )
        self._tx_amplitude_scale = torch.tensor(tx_amplitude_scale, dtype=complex_dtype, device=self._transmitter.device)
        self.grant_metadata = _build_grant_metadata(
            pc, tx_data_power, tx_amplitude_scale, precoder_folded=precoder_folded,
        )

    def rewind_channel(self) -> None:
        if self._cir is not None:
            self._cir.rewind()

    def noise_variance(self, snr_db: float):
        if isinstance(snr_db, (bool, np.bool_)) or not isinstance(snr_db, (int, float, np.integer, np.floating)):
            raise ValueError("snr_db must be a finite real number")
        variance = checked_noise_variance(float(snr_db), self._precision)
        return torch.tensor(variance, dtype=self._real_dtype, device=self._transmitter.device)

    def _validate_transmit_grid_input(self, payload) -> torch.Tensor:
        if payload is None:
            raise ValueError("Payload must have shape [batch_size, 1, tb_size_bits]")
        bits = torch.as_tensor(payload, dtype=self._real_dtype, device=self._transmitter.device)
        if bits.ndim != 3 or bits.shape[1:] != (1, self.tb_size_bits):
            raise ValueError("Payload must have shape [batch_size, 1, tb_size_bits]")
        return bits

    def _validate_channel_response(self, channel_response, batch_size: int) -> torch.Tensor:
        if channel_response is None:
            raise ValueError("A frequency response is required for the external channel")
        channel_response = torch.as_tensor(
            channel_response, device=self._transmitter.device, dtype=self._tx_amplitude_scale.dtype,
        )
        num_ofdm_symbols = int(self.resource_grid.num_ofdm_symbols)
        fft_size = int(self.resource_grid.fft_size)
        expected_ch_shape = (
            batch_size,
            1,
            self._num_rx_ant,
            1,
            self._transmitter._num_antenna_ports,
            num_ofdm_symbols,
            fft_size,
        )
        if channel_response.ndim != 7 or any(
            dim not in (1, target) for dim, target in zip(channel_response.shape, expected_ch_shape)
        ):
            raise ValueError(
                f"Channel frequency response must have shape broadcast-compatible with {expected_ch_shape}, "
                f"got {tuple(channel_response.shape)}"
            )
        return channel_response

    def _validate_noiseless_signal_inputs(self, payload, channel_response, *, tx_grid=None):
        if self._channel is not None:
            raise ValueError("noiseless_signal requires an external channel")
        device = self._transmitter.device
        complex_dtype = self._tx_amplitude_scale.dtype
        if tx_grid is not None:
            grid = torch.as_tensor(tx_grid, device=device, dtype=complex_dtype)
            expected_tail = (
                1,
                self._transmitter._num_antenna_ports,
                int(self.resource_grid.num_ofdm_symbols),
                int(self.resource_grid.fft_size),
            )
            if grid.ndim != 5 or grid.shape[1:] != expected_tail:
                raise ValueError(
                    f"Pre-encoded transmit grid must have trailing shape {expected_tail}, "
                    f"got {tuple(grid.shape)}"
                )
            batch_size = int(grid.shape[0])
            bits = None
            if payload is not None:
                bits = self._validate_transmit_grid_input(payload)
                if int(bits.shape[0]) != batch_size:
                    raise ValueError("Payload batch size must match pre-encoded transmit grid")
        else:
            bits = self._validate_transmit_grid_input(payload)
            batch_size = int(bits.shape[0])
            grid = None
        channel_response = self._validate_channel_response(channel_response, batch_size)
        return bits, channel_response, grid

    def transmit_grid(self, payload):
        """Encode, map and power-scale the transmit resource grid."""
        bits = self._validate_transmit_grid_input(payload)
        transmit = self._transmit_grid
        if self._phy_graph_cache is not None:
            transmit = self._phy_graph_cache(transmit)
        return transmit(bits)

    def _transmit_grid(self, payload):
        if not torch.compiler.is_compiling():
            bits = self._validate_transmit_grid_input(payload)
        else:
            bits = torch.as_tensor(payload, dtype=self._real_dtype, device=self._transmitter.device)
        return self._transmitter(bits) * self._tx_amplitude_scale

    def _noise_target_shape(self, batch_size: int) -> tuple[int, ...]:
        if not self._uses_custom_detector:
            return (batch_size, 1, self._num_rx_ant)
        if self._perfect_csi:
            return (
                batch_size,
                1,
                self._num_rx_ant,
                int(self.resource_grid.num_ofdm_symbols),
                int(self.resource_grid.fft_size),
            )
        return (batch_size, 1, self._num_rx_ant, 1, 1)

    def _validate_count_block_errors_inputs(
        self,
        batch_size: int,
        no,
        *,
        channel_response=None,
        payload=None,
        standard_noise=None,
        noiseless_signal=None,
        tx_grid=None,
    ):
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) < 0:
            raise ValueError("batch_size must be a nonnegative integer")
        batch_size = int(batch_size)
        allow_inf = not isinstance(self._receiver._channel_estimator, DmrsLmmseEstimator)
        _validate_noise_variance(
            no,
            allow_inf=allow_inf,
            dtype=self._real_dtype,
            target_shape=self._noise_target_shape(batch_size),
        )
        if self._channel is not None and channel_response is not None:
            raise ValueError("An external channel response requires external_channel=True")
        if noiseless_signal is not None and (payload is None or standard_noise is None or self._channel is not None):
            raise ValueError("A shared noiseless signal requires an external channel, payload and noise")
        if tx_grid is not None and (payload is None or self._channel is not None):
            raise ValueError("A pre-encoded transmit grid requires an external channel and payload")
        device = self._transmitter.device
        no_tensor = torch.as_tensor(no, device=device, dtype=self._real_dtype)
        bits = None
        if payload is not None:
            bits = torch.as_tensor(payload, dtype=self._real_dtype, device=device)
            if bits.shape != (batch_size, 1, self.tb_size_bits):
                raise ValueError("Transmitted and decoded payloads must match the configured batch and TB size")
        preencoded_grid = None
        y = None
        if self._channel is None:
            channel_response = self._validate_channel_response(channel_response, batch_size)
            num_ofdm_symbols = int(self.resource_grid.num_ofdm_symbols)
            fft_size = int(self.resource_grid.fft_size)
            if tx_grid is not None:
                preencoded_grid = torch.as_tensor(
                    tx_grid, device=device, dtype=self._tx_amplitude_scale.dtype,
                )
                expected_grid_shape = (
                    batch_size,
                    1,
                    self._transmitter._num_antenna_ports,
                    num_ofdm_symbols,
                    fft_size,
                )
                if preencoded_grid.shape != expected_grid_shape:
                    raise ValueError(
                        f"Pre-encoded transmit grid must have shape {expected_grid_shape}, "
                        f"got {tuple(preencoded_grid.shape)}"
                    )
            if standard_noise is not None:
                if noiseless_signal is not None:
                    y = torch.as_tensor(noiseless_signal, device=device, dtype=channel_response.dtype)
                    if (
                        y.ndim != 5
                        or y.shape[0] != batch_size
                        or y.shape[1] != 1
                        or y.shape[2] not in (channel_response.shape[2], self._num_rx_ant)
                        or y.shape[3:] != (num_ofdm_symbols, fft_size)
                    ):
                        raise ValueError(
                            "Shared noiseless signal must have shape "
                            f"({batch_size}, 1, {channel_response.shape[2]}|{self._num_rx_ant}, "
                            f"{num_ofdm_symbols}, {fft_size}), got {tuple(y.shape)}"
                        )
                    expected_noise_shape = y.shape
                else:
                    expected_noise_shape = (
                        batch_size,
                        1,
                        channel_response.shape[2],
                        num_ofdm_symbols,
                        fft_size,
                    )
                standard_noise = torch.as_tensor(standard_noise, device=device, dtype=channel_response.dtype)
                if standard_noise.shape != expected_noise_shape:
                    raise ValueError("Standard noise must have the same shape as the received grid")
        elif standard_noise is not None:
            raise ValueError("Explicit receiver noise requires an external channel response")
        return batch_size, no_tensor, bits, channel_response, preencoded_grid, y, standard_noise

    def count_block_errors(self, batch_size: int, no, *, channel_response=None,
                           payload=None, standard_noise=None, noiseless_signal=None, tx_grid=None) -> int:
        count_errors = self.count_block_errors_tensor
        if self._phy_graph_cache is not None and payload is not None and standard_noise is not None:
            batch_size, no, payload, channel_response, tx_grid, noiseless_signal, standard_noise = (
                self._validate_count_block_errors_inputs(
                    batch_size,
                    no,
                    channel_response=channel_response,
                    payload=payload,
                    standard_noise=standard_noise,
                    noiseless_signal=noiseless_signal,
                    tx_grid=tx_grid,
                )
            )
            count_errors = self._phy_graph_cache(count_errors)
        failed = count_errors(
            batch_size, no, channel_response=channel_response, payload=payload, standard_noise=standard_noise,
            noiseless_signal=noiseless_signal, tx_grid=tx_grid,
        )
        return failed.item()

    def noiseless_signal(self, payload, channel_response, *, tx_grid=None):
        """Apply the external channel to the power-scaled transmit grid."""
        bits, channel_response, grid = self._validate_noiseless_signal_inputs(
            payload, channel_response, tx_grid=tx_grid,
        )
        transmit = self._noiseless_signal
        if self._phy_graph_cache is not None:
            transmit = self._phy_graph_cache(transmit)
        if grid is None:
            return transmit(bits, channel_response)
        return transmit(None, channel_response=channel_response, tx_grid=grid)

    def _noiseless_signal(self, payload, channel_response, *, tx_grid=None):
        if not torch.compiler.is_compiling():
            bits, channel_response, grid = self._validate_noiseless_signal_inputs(
                payload, channel_response, tx_grid=tx_grid,
            )
        else:
            device = self._transmitter.device
            complex_dtype = self._tx_amplitude_scale.dtype
            channel_response = torch.as_tensor(channel_response, device=device, dtype=complex_dtype)
            if tx_grid is not None:
                grid = torch.as_tensor(tx_grid, device=device, dtype=complex_dtype)
                bits = None
            else:
                bits = torch.as_tensor(payload, dtype=self._real_dtype, device=device)
                grid = None
        if grid is not None:
            return self._apply_ofdm(grid, channel_response)
        return self._apply_ofdm(self._transmitter(bits) * self._tx_amplitude_scale, channel_response)

    def count_block_errors_tensor(self, batch_size: int, no, *, channel_response=None,
                                  payload=None, standard_noise=None, noiseless_signal=None,
                                  tx_grid=None) -> torch.Tensor:
        """Return the TB error count without moving it to the CPU."""
        device = self._transmitter.device
        num_ofdm_symbols = int(self.resource_grid.num_ofdm_symbols)
        fft_size = int(self.resource_grid.fft_size)
        if not torch.compiler.is_compiling():
            batch_size, no, bits, channel_response, preencoded_grid, y, standard_noise = (
                self._validate_count_block_errors_inputs(
                    batch_size,
                    no,
                    channel_response=channel_response,
                    payload=payload,
                    standard_noise=standard_noise,
                    noiseless_signal=noiseless_signal,
                    tx_grid=tx_grid,
                )
            )
        else:
            batch_size = int(batch_size)
            no = torch.as_tensor(no, device=device, dtype=self._real_dtype)
            bits = None if payload is None else torch.as_tensor(payload, dtype=self._real_dtype, device=device)
            if self._channel is None:
                channel_response = torch.as_tensor(
                    channel_response, device=device, dtype=self._tx_amplitude_scale.dtype,
                )
                preencoded_grid = (
                    None if tx_grid is None
                    else torch.as_tensor(tx_grid, device=device, dtype=self._tx_amplitude_scale.dtype)
                )
                y = (
                    None if noiseless_signal is None
                    else torch.as_tensor(noiseless_signal, device=device, dtype=channel_response.dtype)
                )
                standard_noise = (
                    None if standard_noise is None
                    else torch.as_tensor(standard_noise, device=device, dtype=channel_response.dtype)
                )
            else:
                preencoded_grid = y = None

        if batch_size == 0:
            return torch.zeros((), dtype=torch.int64, device=device)
        if bits is None:
            bits = self._binary_source([batch_size, 1, self.tb_size_bits])

        if self._channel is None:
            # Set the transmit power on the data grid and DM-RS before adding noise.
            if standard_noise is None:
                grid = (self._transmitter(bits) * self._tx_amplitude_scale if preencoded_grid is None
                        else preencoded_grid)
                y = self._apply_ofdm(grid, channel_response, no)
            else:
                if y is None:
                    if preencoded_grid is not None:
                        y = self._apply_ofdm(preencoded_grid, channel_response)
                    else:
                        y = self._noiseless_signal(bits, channel_response)
                sigma = expand_to_rank(no, y.ndim, axis=-1).sqrt()
                y = y + sigma * standard_noise
            # The perfect-CSI receiver applies the native precoder to this response.
            if self._perfect_csi:
                h_rx = channel_response.expand(
                    (y.shape[0], 1, y.shape[2], 1, self._transmitter._num_antenna_ports, num_ofdm_symbols, fft_size)
                )
                received = (y, h_rx * self._tx_amplitude_scale)
            else:
                received = y
        else:
            received = self._channel(self._transmitter(bits), no)
        if self._perfect_csi:
            y, h = received
            estimated_bits, crc_ok = self._receiver(y, no, h)
        else:
            estimated_bits, crc_ok = self._receiver(received, no)
        if not torch.compiler.is_compiling():
            if bits.shape != (batch_size, 1, self.tb_size_bits) or estimated_bits.shape != bits.shape:
                raise ValueError("Transmitted and decoded payloads must match the configured batch and TB size")
            if crc_ok.shape != (batch_size, 1):
                raise ValueError("Expected one CRC result per transport block")
        failed = ~crc_ok | (bits != estimated_bits).any(dim=-1)
        return torch.count_nonzero(failed)
