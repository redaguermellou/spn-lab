"""Tests for DDT and LAT table builders."""

import pytest

from spn_lab.cipher import SBOX
from spn_lab.tables import build_ddt, build_lat


def test_ddt_shape_and_row_sums() -> None:
    ddt = build_ddt(SBOX)
    assert len(ddt) == 16
    assert all(len(row) == 16 for row in ddt)

    for row in ddt:
        assert sum(row) == 16
        assert all(0 <= count <= 16 for count in row)

    assert ddt[0][0] == 16
    assert all(ddt[0][dy] == 0 for dy in range(1, 16))
    # For a bijective S-box, non-zero input differences never map to zero output difference.
    assert all(ddt[dx][0] == 0 for dx in range(1, 16))


def test_lat_shape_origin_and_range() -> None:
    lat = build_lat(SBOX)
    assert len(lat) == 16
    assert all(len(row) == 16 for row in lat)

    assert lat[0][0] == 8
    for row in lat:
        for bias in row:
            assert -8 <= bias <= 8

    # For a bijective S-box, zero mask paired with any non-zero mask has zero bias.
    assert all(lat[0][out_mask] == 0 for out_mask in range(1, 16))
    assert all(lat[in_mask][0] == 0 for in_mask in range(1, 16))

    # Parseval's identity for 4-bit S-box LAT shifted by -8: sum_b lat[a][b]^2 == 64.
    for row in lat:
        assert sum(bias * bias for bias in row) == 64


def test_invalid_sbox_rejected() -> None:
    with pytest.raises(ValueError):
        build_ddt([0, 1, 2])
    with pytest.raises(ValueError):
        build_lat([0, 1, 2])
    with pytest.raises(ValueError):
        build_ddt([0] * 15 + [16])
    with pytest.raises(ValueError):
        build_lat([0] * 15 + [-1])
