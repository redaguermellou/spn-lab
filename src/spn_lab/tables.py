"""Differential and linear cryptanalysis table builders for 4-bit S-boxes."""

from __future__ import annotations

from collections.abc import Sequence


def _validate_sbox(sbox: Sequence[int]) -> None:
    if len(sbox) != 16:
        raise ValueError("sbox must have length 16")
    for idx, val in enumerate(sbox):
        if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val < 16):
            raise ValueError(f"sbox[{idx}] must be an integer in 0..15")


def build_ddt(sbox: Sequence[int]) -> list[list[int]]:
    """Build the 16x16 Difference Distribution Table (DDT) of a 4-bit S-box."""
    _validate_sbox(sbox)
    ddt = [[0] * 16 for _ in range(16)]
    for dx in range(16):
        for x in range(16):
            dy = sbox[x] ^ sbox[x ^ dx]
            ddt[dx][dy] += 1
    return ddt


def build_lat(sbox: Sequence[int]) -> list[list[int]]:
    """Build the 16x16 Linear Approximation Table (LAT) with bias counts shifted by -8."""
    _validate_sbox(sbox)
    lat = [[0] * 16 for _ in range(16)]
    for in_mask in range(16):
        for out_mask in range(16):
            matches = 0
            for x in range(16):
                in_parity = (in_mask & x).bit_count() & 1
                out_parity = (out_mask & sbox[x]).bit_count() & 1
                if in_parity == out_parity:
                    matches += 1
            lat[in_mask][out_mask] = matches - 8
    return lat
