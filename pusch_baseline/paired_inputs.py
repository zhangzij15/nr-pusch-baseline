"""Reproducible PUSCH payloads and unit-variance AWGN indexed by physical TB."""

import numpy as np
import torch


def paired_pusch_inputs(seed, indices, tb_size_bits, noise_tail_shape, real_dtype, device):
    """Return [batch, 1, K] bits and one complex noise realization per index.

    Independent Philox streams for bits and noise make a TB reproducible across
    grant lengths, process scheduling, batch partitions and simulation devices.
    """
    scalar_dtype = np.float64 if real_dtype == torch.float64 else np.float32
    complex_dtype = np.complex128 if real_dtype == torch.float64 else np.complex64
    bits = np.empty((len(indices), 1, tb_size_bits), dtype=np.uint8)
    noise = np.empty((len(indices), *noise_tail_shape), dtype=complex_dtype)
    for row, index in enumerate(indices):
        payload_rng = np.random.Generator(np.random.Philox([seed ^ 0x5041594C, int(index)]))
        noise_rng = np.random.Generator(np.random.Philox([seed ^ 0x4157474E, int(index)]))
        bits[row, 0] = payload_rng.integers(0, 2, size=tb_size_bits, dtype=np.uint8)
        noise_rng.standard_normal(dtype=scalar_dtype, out=noise[row].view(scalar_dtype))
    noise *= scalar_dtype(0.5**0.5)
    return torch.as_tensor(bits, dtype=real_dtype, device=device), torch.as_tensor(noise, device=device)
