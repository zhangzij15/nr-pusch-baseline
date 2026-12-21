"""NR RV0 coding for grants requiring explicit base-graph or rate matching."""

from dataclasses import dataclass

import torch
from sionna.phy import config as sionna_config
from sionna.phy.fec.crc import CRCDecoder, CRCEncoder
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.fec.scrambling import Descrambler, TB5GScrambler
from sionna.phy.nr.utils import calculate_tb_size

from .fast_ldpc import FastLDPC5GDecoder


@dataclass(frozen=True)
class LowRatePlan:
    tb_size: int
    cb_size: int
    tb_crc_length: int
    cb_crc_length: int
    cw_lengths: tuple[int, ...]
    base_graph: str


MAX_EFFECTIVE_CODERATE = 0.95


def _base_graph_two(payload_size, rate):
    return payload_size <= 292 or (payload_size <= 3824 and rate <= 0.67) or rate <= 0.25


def low_rate_plan(pc, *, allow_low_rate=True):
    tbs, cb_size, _, tb_crc, cb_crc, cw_lengths = calculate_tb_size(
        target_tb_size=pc.tb_size, num_coded_bits=pc.num_coded_bits,
        target_coderate=pc.tb.target_coderate, modulation_order=pc.tb.num_bits_per_symbol,
        num_layers=pc.num_layers,
    )
    k = int(cb_size)
    lengths = tuple(cw_lengths.flatten().tolist())
    max_length = max(lengths) if lengths else 0
    if max_length <= 0:
        raise ValueError("The configured grant has no coded bits.")
    effective_rate = k / max_length
    if effective_rate > MAX_EFFECTIVE_CODERATE:
        raise ValueError(
            f"Unsupported effective LDPC code rate {effective_rate:.3f} "
            f"(exceeds {MAX_EFFECTIVE_CODERATE}; cb_size={k}, max_cw_length={max_length})."
        )
    # Sionna gives its LDPC constructor the code-block size (including
    # CRC) and k/E. TS 38.212 §6.2.2 uses transport payload A and target R.
    native_bg2 = _base_graph_two(k, effective_rate)
    bg2 = _base_graph_two(int(tbs), float(pc.tb.target_coderate))
    below_native_limit = effective_rate < (1 / 5 if bg2 else 1 / 3)
    if not below_native_limit and native_bg2 == bg2:
        return None
    if below_native_limit and not allow_low_rate:
        raise ValueError("This grant requires low-rate RV0 rate matching")
    return LowRatePlan(int(tbs), k, int(tb_crc), int(cb_crc), lengths, "bg2" if bg2 else "bg1")


class _Rv0MotherEncoder(LDPC5GEncoder):
    def __init__(self, plan, precision):
        if not plan.cw_lengths or any(type(length) is not int or length <= 0 for length in plan.cw_lengths):
            raise ValueError("Low-rate plan requires positive integer codeword lengths.")
        if plan.base_graph not in ("bg1", "bg2"):
            raise ValueError(f"Unsupported LDPC base graph {plan.base_graph!r}.")
        max_length = max(plan.cw_lengths)
        if plan.cb_size / max_length > MAX_EFFECTIVE_CODERATE:
            raise ValueError(
                f"Unsupported effective LDPC code rate {plan.cb_size / max_length:.3f} "
                f"(exceeds {MAX_EFFECTIVE_CODERATE})."
            )
        # Initialize the native lifting and parity matrices at a supported
        # length. Its no-interleaver encoder can then return every required
        # distinct bit after the initial 2Z puncture and removal of filler.
        supported_length = plan.cb_size * (5 if plan.base_graph == "bg2" else 3)
        super().__init__(plan.cb_size, min(supported_length, max_length),
                         bg=plan.base_graph, precision=precision)
        mother_length = self.n_ldpc - (self.k_ldpc - self.k) - 2 * self.z
        self._n = min(mother_length, max_length)
        self._coderate = self.k / self._n


class LowRateTb(torch.nn.Module):
    """Use native Sionna CRC, LDPC and scrambling with an uncapped RV0 buffer."""

    def __init__(self, plan, modulation_order, rnti, scrambling_id, precision):
        super().__init__()
        if plan.tb_crc_length not in (16, 24):
            raise ValueError(f"Unsupported TB CRC length {plan.tb_crc_length}.")
        if plan.cb_crc_length not in (0, 24):
            raise ValueError(f"Unsupported CB CRC length {plan.cb_crc_length}.")
        self.tb_size = plan.tb_size
        self._num_blocks = len(plan.cw_lengths)
        self._cb_payload = plan.cb_size - plan.cb_crc_length
        self._tb_with_crc = plan.tb_size + plan.tb_crc_length
        self._cw_lengths = plan.cw_lengths
        self._total_coded_bits = int(sum(self._cw_lengths))
        self._ldpc_encoder = _Rv0MotherEncoder(plan, precision)
        self._ldpc_decoder = FastLDPC5GDecoder(
            self._ldpc_encoder, prune_pcm=False, precision=precision,
        )
        tb_crc_polynomial = "CRC16" if plan.tb_crc_length == 16 else "CRC24A"
        self._tb_crc = CRCEncoder(tb_crc_polynomial, k=plan.tb_size, precision=precision)
        # Sionna 2 verifies the CRC by re-encoding the information bits.
        self._tb_crc_decoder = CRCDecoder(self._tb_crc, precision=precision)
        self._cb_crc = CRCEncoder("CRC24B", k=self._cb_payload, precision=precision) if plan.cb_crc_length else None
        self._cb_crc_decoder = (
            CRCDecoder(self._cb_crc, precision=precision)
            if plan.cb_crc_length else None
        )
        self._scrambler = TB5GScrambler(n_rnti=rnti, n_id=scrambling_id, channel_type="PUSCH",
                                          binary=True, precision=precision)
        from .link import _prime_tb_scrambler

        _prime_tb_scrambler(self._scrambler, int(sum(self._cw_lengths)))
        self._descrambler = Descrambler(self._scrambler, binary=False, precision=precision)
        self._num_selections = len(self._cw_lengths)
        for idx, length in enumerate(self._cw_lengths):
            interleave, _ = self._ldpc_encoder.generate_out_int(length, modulation_order)
            # 38.212 §5.4.2.1 and §5.4.2.2. Once filler is removed the
            # zero-offset circular buffer repeats with this native length.
            self.register_buffer(
                f"_selection_{idx}",
                torch.as_tensor(
                    interleave % self._ldpc_encoder.n, device=self._ldpc_encoder.device, dtype=torch.long,
                ),
            )

    @property
    def _selection(self):
        return tuple(getattr(self, f"_selection_{idx}") for idx in range(self._num_selections))

    def encode(self, bits):
        if bits.ndim < 1 or bits.shape[-1] != self.tb_size:
            raise ValueError(f"Expected payload last dimension {self.tb_size}, got {tuple(bits.shape)}.")
        leading = bits.shape[:-1]
        crc_bits = self._tb_crc(bits)
        # Flatten leading dimensions so Sionna's LDPC5GEncoder never sees an empty middle dimension.
        flat_blocks = crc_bits.reshape(-1, self._num_blocks, self._cb_payload)
        if self._cb_crc is not None:
            flat_blocks = self._cb_crc(flat_blocks)
        encoded = self._ldpc_encoder(flat_blocks).reshape(*leading, self._num_blocks, self._ldpc_encoder.n)
        matched = [encoded[..., row, :].index_select(-1, indices)
                   for row, indices in enumerate(self._selection)]
        return self._scrambler(torch.cat(matched, dim=-1))

    forward = encode

    def decode(self, logits):
        if logits.ndim < 1 or logits.shape[-1] != self._total_coded_bits:
            raise ValueError(
                f"Expected coded-bit last dimension {self._total_coded_bits}, got {tuple(logits.shape)}."
            )
        leading = logits.shape[:-1]
        descrambled = self._descrambler(logits)
        llr_max = self._ldpc_decoder._llr_max
        bound = self._ldpc_decoder._FILLER_LLR if llr_max is None else llr_max
        descrambled = torch.nan_to_num(
            descrambled, nan=0.0, posinf=bound, neginf=-bound,
        ).clamp(-bound, bound)
        blocks = descrambled.split(self._cw_lengths, dim=-1)
        combined = [
            block.new_zeros((*block.shape[:-1], self._ldpc_encoder.n)).index_add_(-1, indices, block)
            for block, indices in zip(blocks, self._selection)
        ]
        decoded = self._ldpc_decoder(torch.stack(combined, dim=-2))
        if self._cb_crc_decoder is not None:
            decoded, _ = self._cb_crc_decoder(decoded)
        bits, crc_ok = self._tb_crc_decoder(decoded.reshape(*leading, self._tb_with_crc))
        return bits, crc_ok.bool().squeeze(-1)


def low_rate_tb(pc, plan, precision, cache):
    qam = int(pc.tb.num_bits_per_symbol)
    rnti = pc.n_rnti
    nid = pc.carrier.n_cell_id if pc.tb.n_id is None else pc.tb.n_id
    key = ("rv0", plan, qam, rnti, nid, precision, sionna_config.device)
    if cache is not None and key in cache:
        return cache[key]
    codec = LowRateTb(plan, qam, rnti, nid, precision)
    decoder = codec.decode
    if cache is not None:
        cache[key] = (codec, decoder)
    return codec, decoder
