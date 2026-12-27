"""Tests for DDT/LAT trail discovery, scoring, and hypothesis evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from spn_lab.cipher import P_PERM, SBOX, _permute
from spn_lab.hypothesis_eval import run_hypothesis_evaluation
from spn_lab.tables import build_ddt, build_lat
from spn_lab.trails import (
    find_differential_trails,
    find_linear_trails,
    find_top_ddt_entries,
    find_top_lat_entries,
    score_differential_trail,
    score_linear_trail,
)


def test_top_ddt_entries_match_build_ddt() -> None:
    ddt = build_ddt(SBOX)
    entries = find_top_ddt_entries(SBOX, top_k=None)

    expected_nonzero = sum(
        1 for dx in range(1, 16) for dy in range(1, 16) if ddt[dx][dy] > 0
    )
    assert len(entries) == expected_nonzero

    # Verify ordering and exact match with build_ddt.
    for idx, entry in enumerate(entries):
        dx = entry["dx"]
        dy = entry["dy"]
        assert 1 <= dx <= 15 and 1 <= dy <= 15
        assert entry["count"] == ddt[dx][dy]
        assert math.isclose(entry["probability"], ddt[dx][dy] / 16.0)
        if idx > 0:
            assert entries[idx - 1]["count"] >= entry["count"]

    # Top entry for Heys' SBOX has count 8 (probability 0.5).
    assert entries[0]["count"] == 8
    assert math.isclose(entries[0]["probability"], 0.5)


def test_top_lat_entries_match_build_lat() -> None:
    lat = build_lat(SBOX)
    entries = find_top_lat_entries(SBOX, top_k=None)

    expected_nonzero = sum(
        1 for alpha in range(1, 16) for beta in range(1, 16) if lat[alpha][beta] != 0
    )
    assert len(entries) == expected_nonzero

    for idx, entry in enumerate(entries):
        alpha = entry["alpha"]
        beta = entry["beta"]
        assert 1 <= alpha <= 15 and 1 <= beta <= 15
        assert entry["bias_count"] == lat[alpha][beta]
        assert entry["abs_bias_count"] == abs(lat[alpha][beta])
        assert math.isclose(entry["bias"], lat[alpha][beta] / 16.0)
        assert math.isclose(entry["abs_bias"], abs(lat[alpha][beta]) / 16.0)
        assert math.isclose(entry["match_probability"], 0.5 + lat[alpha][beta] / 16.0)
        if idx > 0:
            assert entries[idx - 1]["abs_bias_count"] >= entry["abs_bias_count"]

    # Top entry for Heys' SBOX has |bias_count| == 6 (|bias| == 0.375).
    assert entries[0]["abs_bias_count"] == 6
    assert math.isclose(entries[0]["abs_bias"], 0.375)


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_multi_round_differential_trail_scores_match_ddt(rounds: int) -> None:
    ddt = build_ddt(SBOX)
    trails = find_differential_trails(rounds=rounds, top_k=3)
    assert len(trails) >= 1

    for trail in trails:
        transitions = trail["round_transitions"]
        assert len(transitions) == rounds
        assert trail["delta_in"] == transitions[0][0]
        assert trail["delta_out"] == transitions[-1][1]

        manual_prob = 1.0
        for r_idx, (d_in, d_out) in enumerate(transitions):
            if r_idx > 0:
                assert d_in == _permute(transitions[r_idx - 1][1], P_PERM)
            for nib in range(4):
                dx = (d_in >> (4 * nib)) & 0xF
                dy = (d_out >> (4 * nib)) & 0xF
                manual_prob *= ddt[dx][dy] / 16.0

        assert math.isclose(trail["probability"], manual_prob)
        assert math.isclose(score_differential_trail(transitions), manual_prob)
        assert 0.0 < trail["probability"] <= 0.5


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_multi_round_linear_trail_scores_match_lat(rounds: int) -> None:
    lat = build_lat(SBOX)
    trails = find_linear_trails(rounds=rounds, top_k=3)
    assert len(trails) >= 1

    for trail in trails:
        transitions = trail["round_transitions"]
        assert len(transitions) == rounds
        assert trail["alpha_in"] == transitions[0][0]
        assert trail["beta_out"] == transitions[-1][1]

        product = 1.0
        active = 0
        for r_idx, (a_in, b_out) in enumerate(transitions):
            if r_idx > 0:
                assert a_in == _permute(transitions[r_idx - 1][1], P_PERM)
            for nib in range(4):
                a = (a_in >> (4 * nib)) & 0xF
                b = (b_out >> (4 * nib)) & 0xF
                if a == 0 and b == 0:
                    continue
                product *= lat[a][b] / 16.0
                active += 1

        manual_bias = (2 ** (active - 1)) * product
        assert trail["active_sboxes"] == active
        assert math.isclose(trail["bias"], manual_bias)
        assert math.isclose(trail["abs_bias"], abs(manual_bias))
        assert math.isclose(score_linear_trail(transitions), manual_bias)
        assert 0.0 < trail["abs_bias"] <= 0.375


def test_hypothesis_evaluation_writes_summary(tmp_path: Path) -> None:
    out_file = tmp_path / "eval_summary.json"
    summary = run_hypothesis_evaluation(
        output_path=out_file,
        sample_sizes=(250, 1000),
        rounds_list=(1, 2),
        seed=99,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == summary

    assert loaded["config"]["sample_sizes"] == [250, 1000]
    assert len(loaded["differential_evaluations"]) == 2
    assert len(loaded["linear_evaluations"]) == 2

    # For 1-round trails with 1000 pairs, empirical frequency should be close to theoretical.
    diff_1r_1000 = loaded["differential_evaluations"][0]["samples"][1]
    assert diff_1r_1000["num_pairs"] == 1000
    assert diff_1r_1000["abs_error"] < 0.08

    lin_1r_1000 = loaded["linear_evaluations"][0]["samples"][1]
    assert lin_1r_1000["num_pairs"] == 1000
    assert lin_1r_1000["abs_frequency_error"] < 0.08
