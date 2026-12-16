"""Edge-space exact boxplus-phi 5G NR LDPC and transport-block decoders."""

from __future__ import annotations

import math

import numpy as np
import torch
from sionna.phy import Block
from sionna.phy.fec.crc import CRCDecoder
from sionna.phy.fec.ldpc import LDPC5GEncoder
from sionna.phy.fec.scrambling import Descrambler
from sionna.phy.nr.tb_encoder import TBEncoder


def _phi_exact(x: torch.Tensor, phi_min: float, phi_max: float) -> torch.Tensor:
    """Compute phi(x) = -log(tanh(x/2)) using one exp and exact ceiling symmetry."""
    clamped = x.clamp(min=phi_min, max=phi_max)
    exp_x = torch.exp(clamped)
    # Using log(e + 1) - log(e - 1) instead of log((e + 1) / (e - 1)) evaluates to
    # exact 0.0 at float32's phi_max=16.635532, matching Sionna's cn_update_phi.
    out = exp_x + 1.0
    out.log_()
    denom = exp_x - 1.0
    denom.log_()
    out.sub_(denom)
    return out


class FastLDPC5GDecoder(Block):
    """Exact edge-space flooding boxplus-phi BP decoder matching Sionna's LDPC5GDecoder.

    Eliminates dense CN/VN degree padding and redundant gather/scatter permutations
    while keeping identical PCM pruning, rate recovery, LLR clipping, and phi math.
    """

    _FILLER_LLR = 1e4

    def __init__(
        self,
        encoder: LDPC5GEncoder,
        *,
        num_iter: int = 20,
        llr_max: float | None = 20.0,
        hard_out: bool = True,
        return_infobits: bool = True,
        prune_pcm: bool = True,
        precision: str | None = None,
        device: str | None = None,
        **kwargs,
    ):
        if not isinstance(encoder, LDPC5GEncoder):
            raise TypeError("encoder must be of class LDPC5GEncoder.")
        if not isinstance(hard_out, bool):
            raise TypeError("hard_out must be bool.")
        if not isinstance(return_infobits, bool):
            raise TypeError("return_infobits must be bool.")
        if not isinstance(prune_pcm, bool):
            raise TypeError("prune_pcm must be bool.")
        if not isinstance(num_iter, int) or isinstance(num_iter, bool) or num_iter < 0:
            raise ValueError("num_iter must be a non-negative integer.")
        if llr_max is not None:
            if isinstance(llr_max, bool) or not isinstance(llr_max, (int, float)) or not math.isfinite(llr_max) or llr_max < 0:
                raise ValueError("llr_max must be a non-negative finite number or None.")

        super().__init__(precision=precision, device=device, **kwargs)
        self._encoder = encoder
        self._num_iter = num_iter
        self._llr_max = float(llr_max) if llr_max is not None else None
        self._hard_out = hard_out
        self._return_infobits = return_infobits
        self._prune_pcm = prune_pcm

        pcm = encoder.pcm
        if prune_pcm:
            dv = np.sum(pcm, axis=0)
            last_pos = encoder.n_ldpc
            for idx in range(encoder.n_ldpc - 1, 0, -1):
                if dv[0, idx] == 1:
                    last_pos = idx
                else:
                    break
            k_filler = encoder.k_ldpc - encoder.k
            nb_punc_bits = (encoder.n_ldpc - k_filler) - encoder.n - 2 * encoder.z
            self._n_pruned = int(np.maximum(last_pos, encoder._n_ldpc - nb_punc_bits))
            self._nb_pruned_nodes = encoder._n_ldpc - self._n_pruned
            if self._nb_pruned_nodes < 0:
                raise ArithmeticError("Internal error: number of pruned nodes must be positive.")
            if self._nb_pruned_nodes > 0:
                pcm = pcm[: -self._nb_pruned_nodes, : -self._nb_pruned_nodes]
        else:
            self._nb_pruned_nodes = 0
            self._n_pruned = encoder._n_ldpc

        coo = pcm.tocoo()
        # Sort edges in CN-major order so CN reductions access contiguous edge ranges.
        order = np.lexsort((coo.col, coo.row))
        self._num_cns = int(pcm.shape[0])
        self._num_vns = int(pcm.shape[1])
        self._num_edges = int(order.size)
        self.register_buffer("_cn_idx", torch.as_tensor(coo.row[order], dtype=torch.long, device=self.device))
        self.register_buffer("_vn_idx", torch.as_tensor(coo.col[order], dtype=torch.long, device=self.device))

        if encoder.num_bits_per_symbol is not None:
            self.register_buffer(
                "_out_int_inv", torch.as_tensor(encoder.out_int_inv, dtype=torch.long, device=self.device),
            )
            self.register_buffer(
                "_out_int", torch.as_tensor(encoder.out_int, dtype=torch.long, device=self.device),
            )
        else:
            self._out_int_inv = None
            self._out_int = None

        if self.dtype == torch.float32:
            self._phi_min, self._phi_max = 8.5e-8, 16.635532
        elif self.dtype == torch.float64:
            self._phi_min, self._phi_max = 1e-12, 28.324079
        else:
            self._phi_min, self._phi_max = 1e-7, 20.0

    @property
    def encoder(self) -> LDPC5GEncoder:
        return self._encoder

    @property
    def num_iter(self) -> int:
        return self._num_iter

    def build(self, input_shape: tuple, **kwargs) -> None:
        if input_shape[-1] != self._encoder.n:
            raise ValueError("Last dimension must be of length n.")

    def call(
        self,
        llr_ch: torch.Tensor,
        /,
        *,
        num_iter: int | None = None,
    ) -> torch.Tensor:
        iters = self._num_iter if num_iter is None else num_iter
        if not isinstance(iters, int) or isinstance(iters, bool) or iters < 0:
            raise ValueError("num_iter must be a non-negative integer.")
        llr_ch_shape = list(llr_ch.shape)
        input_device = llr_ch.device
        n = self._encoder.n
        if llr_ch.ndim < 1 or llr_ch_shape[-1] != n:
            raise ValueError("Last dimension must be of length n.")
        k = self._encoder.k
        z = self._encoder.z
        k_filler = self._encoder.k_filler
        buf_len = self._encoder.n_cb_comp - self._nb_pruned_nodes

        leading_shape = llr_ch_shape[:-1]
        llr_ch_reshaped = llr_ch.to(dtype=self.dtype).reshape(-1, n)
        batch_size = llr_ch_reshaped.shape[0]

        if self._out_int_inv is not None:
            llr_ch_reshaped = llr_ch_reshaped.index_select(1, self._out_int_inv)
        if buf_len > n:
            llr_buf = torch.nn.functional.pad(llr_ch_reshaped, (0, buf_len - n))
        else:
            llr_buf = llr_ch_reshaped

        n_sys_rm = k - 2 * z
        filler_llr = self._FILLER_LLR if self._llr_max is None else self._llr_max
        llr_5g = torch.cat(
            [
                torch.zeros((batch_size, 2 * z), dtype=self.dtype, device=input_device),
                llr_buf[:, :n_sys_rm],
                torch.full((batch_size, k_filler), -filler_llr, dtype=self.dtype, device=input_device),
                llr_buf[:, n_sys_rm:],
            ],
            dim=1,
        )

        llr_max = self._llr_max
        if llr_max is not None:
            llr_5g = llr_5g.clamp(-llr_max, llr_max)
        # Convert logits log(p(1)/p(0)) into internal LLRs log(p(0)/p(1)),
        # and lay out [num_vns, batch_size] so edge gather/scatter rows are contiguous.
        llr_v = (-llr_5g).transpose(0, 1).contiguous()

        if iters == 0:
            x_hat_t = llr_v
        else:
            cn_idx = self._cn_idx
            vn_idx = self._vn_idx
            phi_min = self._phi_min
            phi_max = self._phi_max
            msg_v2c = llr_v.index_select(0, vn_idx)
            cn_sum = torch.empty((self._num_cns, batch_size), dtype=self.dtype, device=input_device)
            cn_neg = torch.empty((self._num_cns, batch_size), dtype=torch.int32, device=input_device)
            vn_sum = torch.empty((self._num_vns, batch_size), dtype=self.dtype, device=input_device)

            for it in range(iters):
                # Check-node update (exact boxplus-phi).
                neg = (msg_v2c < 0).to(torch.int32)
                cn_neg.zero_()
                cn_neg.index_add_(0, cn_idx, neg)
                out_neg = ((cn_neg.index_select(0, cn_idx) - neg) & 1).bool()

                msg_phi = _phi_exact(msg_v2c.abs(), phi_min, phi_max)
                cn_sum.zero_()
                cn_sum.index_add_(0, cn_idx, msg_phi)
                msg_e = cn_sum.index_select(0, cn_idx)
                msg_e.sub_(msg_phi)
                msg_c2v = _phi_exact(msg_e, phi_min, phi_max)
                msg_c2v = torch.where(out_neg, -msg_c2v, msg_c2v)
                if llr_max is not None:
                    msg_c2v.clamp_(-llr_max, llr_max)

                # Variable-node update (sum).
                vn_sum.copy_(llr_v)
                vn_sum.index_add_(0, vn_idx, msg_c2v)
                if it + 1 < iters:
                    msg_v2c = vn_sum.index_select(0, vn_idx)
                    msg_v2c.sub_(msg_c2v)
                    if llr_max is not None:
                        msg_v2c.clamp_(-llr_max, llr_max)

            x_hat_t = vn_sum.clamp(-llr_max, llr_max) if llr_max is not None else vn_sum

        x_hat = x_hat_t.transpose(0, 1)
        if self._hard_out:
            x_hat = (x_hat <= 0).to(self.dtype)
        else:
            x_hat = x_hat * -1.0

        if self._return_infobits:
            u_hat = x_hat[:, :k]
            output_shape = leading_shape + [k]
            return u_hat.reshape(output_shape)

        x = x_hat.reshape(batch_size, self._n_pruned)
        x_no_filler = torch.cat([x[:, :k], x[:, self._encoder.k_ldpc : self._n_pruned]], dim=1)
        x_short = x_no_filler[:, 2 * z : 2 * z + n]
        if self._out_int is not None:
            x_short = x_short.index_select(1, self._out_int)
        output_shape = leading_shape + [n]
        return x_short.reshape(output_shape)


class FastTBDecoder(Block):
    """Drop-in replacement for Sionna's TBDecoder backed by FastLDPC5GDecoder."""

    def __init__(
        self,
        encoder: TBEncoder,
        *,
        num_bp_iter: int = 20,
        precision: str | None = None,
        device: str | None = None,
        **kwargs,
    ):
        super().__init__(precision=precision, device=device, **kwargs)
        if not isinstance(encoder, TBEncoder):
            raise TypeError("encoder must be TBEncoder.")
        self._tb_encoder = encoder
        self._num_cbs = encoder.num_cbs
        self._decoder = FastLDPC5GDecoder(
            encoder=encoder.ldpc_encoder,
            num_iter=num_bp_iter,
            hard_out=True,
            return_infobits=True,
            precision=precision,
            device=device,
        )
        if encoder.scrambler is not None:
            self._descrambler = Descrambler(
                encoder.scrambler, binary=False, precision=precision, device=device,
            )
        else:
            self._descrambler = None
        self._tb_crc_decoder = CRCDecoder(
            encoder.tb_crc_encoder, precision=precision, device=device,
        )
        if encoder.cb_crc_encoder is not None:
            self._cb_crc_decoder = CRCDecoder(
                encoder.cb_crc_encoder, precision=precision, device=device,
            )
        else:
            self._cb_crc_decoder = None
        self.register_buffer("_output_perm_inv", encoder.output_perm_inv.to(self.device))

    @property
    def tb_size(self) -> int:
        return self._tb_encoder.tb_size

    @property
    def k(self) -> int:
        return self._tb_encoder.tb_size

    @property
    def n(self) -> int:
        return self._tb_encoder.n

    def build(self, input_shape: tuple) -> None:
        if input_shape[-1] != self.n:
            raise ValueError(f"Invalid input shape. Expected input length is {self.n}.")

    def call(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = list(inputs.shape)
        if inputs.ndim < 1 or input_shape[-1] != self.n:
            raise ValueError(f"Invalid input shape. Expected input length is {self.n}.")
        llr_ch = inputs.to(dtype=self.dtype)
        llr_ch = llr_ch.reshape(-1, self._tb_encoder.num_tx, self._tb_encoder.n)

        if self._descrambler is not None:
            llr_scr = self._descrambler(llr_ch)
        else:
            llr_scr = llr_ch

        num_fillers = (
            self._tb_encoder.ldpc_encoder.n * self._tb_encoder.num_cbs
            - self._tb_encoder.cw_lengths_sum
        )
        if num_fillers > 0:
            filler_shape = list(llr_scr.shape)
            filler_shape[-1] = num_fillers
            fillers = torch.zeros(filler_shape, dtype=llr_scr.dtype, device=llr_scr.device)
            llr_int = torch.cat([llr_scr, fillers], dim=-1)
        else:
            llr_int = llr_scr
        llr_int = torch.index_select(llr_int, -1, self._output_perm_inv)

        llr_cb = llr_int.reshape(
            -1, self._tb_encoder.num_tx, self._num_cbs, self._tb_encoder.ldpc_encoder.n,
        )
        u_hat_cb = self._decoder(llr_cb)

        if self._cb_crc_decoder is not None:
            u_hat_cb_crc, _ = self._cb_crc_decoder(u_hat_cb)
        else:
            u_hat_cb_crc = u_hat_cb

        u_hat_tb = u_hat_cb_crc.reshape(
            -1,
            self._tb_encoder.num_tx,
            self.tb_size + self._tb_encoder.tb_crc_encoder.crc_length,
        )
        u_hat, tb_crc_status = self._tb_crc_decoder(u_hat_tb)

        output_shape = input_shape.copy()
        output_shape[-1] = self.tb_size
        u_hat = u_hat.reshape(output_shape)

        crc_shape = input_shape.copy()
        crc_shape[-1] = 1
        tb_crc_status = tb_crc_status.reshape(crc_shape)

        if self._tb_encoder.k_padding > 0:
            u_hat = u_hat[..., : -self._tb_encoder.k_padding]
        elif self._tb_encoder.k_padding < 0:
            padding_shape = list(u_hat.shape)
            padding_shape[-1] = -self._tb_encoder.k_padding
            padding = torch.zeros(padding_shape, dtype=u_hat.dtype, device=u_hat.device)
            u_hat = torch.cat([u_hat, padding], dim=-1)

        u_hat = u_hat.to(self.dtype)
        tb_crc_status = tb_crc_status.squeeze(-1).bool()
        return u_hat, tb_crc_status
