"""Reproducible PUSCH payloads and unit-variance AWGN indexed by physical TB."""

from math import prod

import numpy as np
import torch


def _nonnegative_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def paired_pusch_inputs(seed, indices, tb_size_bits, noise_tail_shape, real_dtype, device):
    """Return [batch, 1, K] bits and one complex noise realization per index.

    Independent Philox streams for bits and noise make a TB reproducible across
    grant lengths, process scheduling, batch partitions and simulation devices.
    """
    if real_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"real_dtype must be torch.float32 or torch.float64, got {real_dtype!r}")
    seed_int = _nonnegative_int("seed", seed)
    tb_size = _nonnegative_int("tb_size_bits", tb_size_bits)
    index_list = [_nonnegative_int("indices entry", index) for index in indices]
    tail_shape = tuple(_nonnegative_int("noise_tail_shape entry", dim) for dim in noise_tail_shape)

    scalar_dtype = np.float64 if real_dtype == torch.float64 else np.float32
    complex_dtype = np.complex128 if real_dtype == torch.float64 else np.complex64
    bits = np.empty((len(index_list), 1, tb_size), dtype=np.uint8)
    noise = np.empty((len(index_list), *tail_shape), dtype=complex_dtype)
    noise_rows = noise.reshape(len(index_list), prod(tail_shape))
    for row, index in enumerate(index_list):
        payload_rng = np.random.Generator(np.random.Philox([seed_int ^ 0x5041594C, index]))
        noise_rng = np.random.Generator(np.random.Philox([seed_int ^ 0x4157474E, index]))
        bits[row, 0] = payload_rng.integers(0, 2, size=tb_size, dtype=np.uint8)
        noise_rng.standard_normal(dtype=scalar_dtype, out=noise_rows[row].view(scalar_dtype))
    noise *= scalar_dtype(0.5**0.5)
    return torch.as_tensor(bits, dtype=real_dtype, device=device), torch.as_tensor(noise, device=device)
