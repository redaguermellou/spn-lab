"""Tests for the 16-bit SPN cipher."""

import pytest

from spn_lab.cipher import (
    P_PERM,
    SBOX,
    decrypt_block,
    derive_round_keys,
    encrypt_block,
)


@pytest.mark.parametrize("rounds", [1, 2, 3, 4, 5, 6])
def test_round_trip_encryption_decryption(rounds: int) -> None:
    master_keys = [0, 0x12345678, 0xDEADBEEF, b"spn-lab-test-key"]
    plaintexts = [
        0x0000,
        0x0001,
        0x1234,
        0x5555,
        0xAAAA,
        0xBEEF,
        0xF00D,
        0xFFFF,
    ]
    for master_key in master_keys:
        round_keys = derive_round_keys(master_key, rounds)
        assert len(round_keys) == rounds + 1
        for pt in plaintexts:
            ct = encrypt_block(pt, round_keys)
            assert 0 <= ct <= 0xFFFF
            recovered = decrypt_block(ct, round_keys)
            assert recovered == pt


def test_derive_round_keys_deterministic() -> None:
    k1 = derive_round_keys(0xCAFEBABE, 4)
    k2 = derive_round_keys(0xCAFEBABE, 4)
    assert k1 == k2
    assert len(k1) == 5
    assert all(0 <= k <= 0xFFFF for k in k1)

    k_other = derive_round_keys(0xCAFEBABF, 4)
    assert k_other != k1


def test_final_round_omits_permutation() -> None:
    # For a 1-round SPN, P_PERM is omitted: C = S(P ^ K0) ^ K1.
    pt = 0x1234
    k0, k1 = 0x0F0F, 0xA5A5
    state = pt ^ k0
    expected_sub = (
        SBOX[state & 0xF]
        | (SBOX[(state >> 4) & 0xF] << 4)
        | (SBOX[(state >> 8) & 0xF] << 8)
        | (SBOX[(state >> 12) & 0xF] << 12)
    )
    expected_ct = expected_sub ^ k1
    assert encrypt_block(pt, [k0, k1]) == expected_ct
    assert decrypt_block(expected_ct, [k0, k1]) == pt


def test_permutation_and_sbox_constants() -> None:
    assert SBOX == [
        0xE, 0x4, 0xD, 0x1,
        0x2, 0xF, 0xB, 0x8,
        0x3, 0xA, 0x6, 0xC,
        0x5, 0x9, 0x0, 0x7,
    ]
    assert P_PERM == [
        0, 4, 8, 12,
        1, 5, 9, 13,
        2, 6, 10, 14,
        3, 7, 11, 15,
    ]


def test_invalid_inputs() -> None:
    keys = derive_round_keys(0x1234, 2)
    with pytest.raises(ValueError):
        encrypt_block(-1, keys)
    with pytest.raises(ValueError):
        encrypt_block(0x10000, keys)
    with pytest.raises(ValueError):
        decrypt_block(0x10000, keys)
    with pytest.raises(ValueError):
        encrypt_block(0x0000, [0x1234])
    with pytest.raises(ValueError):
        derive_round_keys(0x1234, 0)
    with pytest.raises(ValueError):
        derive_round_keys(-5, 4)
