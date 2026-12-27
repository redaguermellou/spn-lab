"""16-bit Substitution-Permutation Network (SPN) block cipher."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

SBOX: list[int] = [
    0xE, 0x4, 0xD, 0x1,
    0x2, 0xF, 0xB, 0x8,
    0x3, 0xA, 0x6, 0xC,
    0x5, 0x9, 0x0, 0x7,
]

P_PERM: list[int] = [
    0, 4, 8, 12,
    1, 5, 9, 13,
    2, 6, 10, 14,
    3, 7, 11, 15,
]

INV_SBOX: list[int] = [0] * 16
for _idx, _val in enumerate(SBOX):
    INV_SBOX[_val] = _idx

INV_P_PERM: list[int] = [0] * 16
for _src, _dst in enumerate(P_PERM):
    INV_P_PERM[_dst] = _src


def _validate_u16(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    if not (0 <= value <= 0xFFFF):
        raise ValueError(f"{name} must be a 16-bit unsigned integer (0..0xFFFF)")


def _substitute(state: int, sbox: Sequence[int]) -> int:
    out = 0
    for nibble_idx in range(4):
        shift = 4 * nibble_idx
        nibble = (state >> shift) & 0xF
        out |= sbox[nibble] << shift
    return out


def _permute(state: int, perm: Sequence[int]) -> int:
    out = 0
    for src_bit, dst_bit in enumerate(perm):
        if (state >> src_bit) & 1:
            out |= 1 << dst_bit
    return out


def derive_round_keys(master_key: int | bytes | bytearray, rounds: int) -> list[int]:
    """Deterministically derive ``rounds + 1`` 16-bit round keys from ``master_key``."""
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError("rounds must be an integer >= 1")

    if isinstance(master_key, int) and not isinstance(master_key, bool):
        if master_key < 0:
            raise ValueError("master_key integer must be non-negative")
        byte_len = max(4, (master_key.bit_length() + 7) // 8)
        key_bytes = master_key.to_bytes(byte_len, "big")
    elif isinstance(master_key, (bytes, bytearray)):
        key_bytes = bytes(master_key)
    else:
        raise TypeError("master_key must be a non-negative int or bytes")

    round_keys: list[int] = []
    for round_idx in range(rounds + 1):
        digest = hashlib.sha256(key_bytes + round_idx.to_bytes(4, "big")).digest()
        round_keys.append(int.from_bytes(digest[:2], "big"))
    return round_keys


def encrypt_block(plaintext: int, round_keys: Sequence[int]) -> int:
    """Encrypt a 16-bit block with the SPN cipher (omitting ``P_PERM`` on the final round)."""
    _validate_u16(plaintext, "plaintext")
    if len(round_keys) < 2:
        raise ValueError("round_keys must contain at least 2 keys (rounds + 1)")
    for idx, key in enumerate(round_keys):
        _validate_u16(key, f"round_keys[{idx}]")

    state = plaintext
    num_rounds = len(round_keys) - 1
    for r in range(num_rounds):
        state ^= round_keys[r]
        state = _substitute(state, SBOX)
        if r < num_rounds - 1:
            state = _permute(state, P_PERM)
    state ^= round_keys[-1]
    return state


def decrypt_block(ciphertext: int, round_keys: Sequence[int]) -> int:
    """Decrypt a 16-bit block with the SPN cipher (omitting ``P_PERM`` on the final round)."""
    _validate_u16(ciphertext, "ciphertext")
    if len(round_keys) < 2:
        raise ValueError("round_keys must contain at least 2 keys (rounds + 1)")
    for idx, key in enumerate(round_keys):
        _validate_u16(key, f"round_keys[{idx}]")

    state = ciphertext ^ round_keys[-1]
    num_rounds = len(round_keys) - 1
    for r in range(num_rounds - 1, -1, -1):
        if r < num_rounds - 1:
            state = _permute(state, INV_P_PERM)
        state = _substitute(state, INV_SBOX)
        state ^= round_keys[r]
    return state
