"""Reproducible PUSCH payloads and unit-variance AWGN indexed by physical TB."""

from concurrent.futures import ThreadPoolExecutor
from math import prod
import os
from pathlib import Path
from tempfile import mkstemp

import numpy as np
import torch


def _nonnegative_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def paired_payload_bits(seed, indices, tb_size_bits) -> np.ndarray:
    """Return [len(indices), 1, tb_size_bits] uint8 payloads for physical TB indices."""
    seed_int = _nonnegative_int("seed", seed)
    tb_size = _nonnegative_int("tb_size_bits", tb_size_bits)
    index_list = [_nonnegative_int("indices entry", index) for index in indices]
    bits = np.empty((len(index_list), 1, tb_size), dtype=np.uint8)
    for row, index in enumerate(index_list):
        payload_rng = np.random.Generator(np.random.Philox([seed_int ^ 0x5041594C, index]))
        bits[row, 0] = payload_rng.integers(0, 2, size=tb_size, dtype=np.uint8)
    return bits


def write_paired_noise_memmap(seed, indices, noise_tail_shape, complex_dtype, path) -> None:
    """Write unit-variance complex AWGN rows indexed by physical TB to a .npy memmap.

    Matches paired_pusch_inputs bit-for-bit for the same seed, indices, shape, and dtype.
    """
    seed_int = _nonnegative_int("seed", seed)
    index_list = [_nonnegative_int("indices entry", index) for index in indices]
    tail_shape = tuple(_nonnegative_int("noise_tail_shape entry", dim) for dim in noise_tail_shape)
    dtype = np.dtype(complex_dtype)
    if dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise ValueError(f"complex_dtype must be complex64 or complex128, got {complex_dtype!r}")
    scalar_dtype = np.float64 if dtype == np.dtype(np.complex128) else np.float32
    scale = scalar_dtype(0.5**0.5)
    row_elems = prod(tail_shape)

    out_path = Path(path)
    fd, staged = mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    staged_path = Path(staged)
    noise = None
    noise_rows = None
    fill_range = None
    try:
        noise = np.lib.format.open_memmap(staged_path, mode="w+", dtype=dtype, shape=(len(index_list), *tail_shape))
        noise_rows = noise.reshape(len(index_list), row_elems)

        def fill_range(start: int, stop: int) -> None:
            for row in range(start, stop):
                noise_rng = np.random.Generator(np.random.Philox([seed_int ^ 0x4157474E, index_list[row]]))
                row_view = noise_rows[row].view(scalar_dtype)
                noise_rng.standard_normal(dtype=scalar_dtype, out=row_view)
                row_view *= scale

        count = len(index_list)
        max_threads = min(8, os.cpu_count() or 1, count)
        if max_threads > 1 and count >= 16 and row_elems >= 4096:
            chunk = (count + max_threads - 1) // max_threads
            with ThreadPoolExecutor(max_workers=max_threads) as pool:
                futures = [
                    pool.submit(fill_range, start, min(count, start + chunk))
                    for start in range(0, count, chunk)
                ]
                for future in futures:
                    future.result()
        else:
            fill_range(0, count)
        noise.flush()
        mmap = getattr(noise, "_mmap", None)
        del fill_range, noise_rows, noise
        fill_range = noise_rows = noise = None
        if mmap is not None:
            mmap.close()
        os.replace(staged_path, out_path)
    finally:
        mmap = getattr(noise, "_mmap", None) if noise is not None else None
        del fill_range, noise_rows, noise
        if mmap is not None:
            mmap.close()
        staged_path.unlink(missing_ok=True)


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
    noise.reshape(-1).view(scalar_dtype)[:] *= scalar_dtype(0.5**0.5)
    return torch.as_tensor(bits, dtype=real_dtype, device=device), torch.as_tensor(noise, device=device)
