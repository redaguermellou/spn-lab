"""Tests for SPN avalanche, diffusion, bounds metrics, reporting, and plotting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from spn_lab.metrics import (
    DEFAULT_ROUNDS,
    compute_all_metrics,
    compute_round_diffusion,
    compute_sac,
    compute_sbox_bounds,
)
from spn_lab.plot import generate_plots
from spn_lab.report import generate_report


def _assert_all_numbers_finite(obj: Any) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value encountered: {obj}"
    elif isinstance(obj, dict):
        for key, value in obj.items():
            assert isinstance(key, str)
            _assert_all_numbers_finite(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_all_numbers_finite(item)


def test_metrics_schema_and_finite_values() -> None:
    metrics = compute_all_metrics(rounds_list=DEFAULT_ROUNDS, samples=64, seed=7)
    _assert_all_numbers_finite(metrics)

    assert set(metrics.keys()) == {"config", "sbox", "rounds", "summary", "timing"}
    assert metrics["config"]["rounds"] == [2, 3, 4, 5]
    assert metrics["config"]["block_bits"] == 16
    assert metrics["config"]["samples"] == 64

    sbox_info = metrics["sbox"]
    assert sbox_info["max_ddt_count"] == 8
    assert sbox_info["max_ddt_probability"] == 0.5
    assert sbox_info["max_lat_bias_count"] == 6
    assert sbox_info["max_lat_bias"] == 0.375
    assert sbox_info["max_lat_correlation"] == 0.75

    for r in DEFAULT_ROUNDS:
        entry = metrics["rounds"][str(r)]
        assert entry["rounds"] == r

        sac = entry["sac"]
        assert len(sac["matrix"]) == 16
        assert all(len(row) == 16 for row in sac["matrix"])
        assert len(sac["per_input_bit_ratio"]) == 16
        assert 0.0 <= sac["min_flip_ratio"] <= sac["mean_flip_ratio"] <= sac["max_flip_ratio"] <= 1.0
        assert 0.0 <= sac["mean_abs_deviation"] <= sac["max_abs_deviation"] <= 0.5

        diffusion = entry["diffusion"]
        assert len(diffusion["by_round"]) == r
        for step_idx, step in enumerate(diffusion["by_round"], start=1):
            assert step["round"] == step_idx
            assert 0.0 <= step["mean_hamming_weight"] <= 16.0
            assert 0.0 <= step["mean_hamming_ratio"] <= 1.0
            assert step["std_hamming_weight"] >= 0.0
            assert 0 <= step["min_hamming_weight"] <= step["max_hamming_weight"] <= 16

        bounds = entry["bounds"]
        assert bounds["min_active_sboxes"] == r
        assert math.isclose(bounds["max_ddt_prob_bound"], 0.5**r)
        assert math.isclose(bounds["max_lat_bias_bound"], (2 ** (r - 1)) * (0.375**r))
        assert math.isclose(bounds["max_lat_correlation_bound"], 0.75**r)

    timing = metrics["timing"]
    assert timing["total_seconds"] >= 0.0
    assert timing["sbox_bounds_seconds"] >= 0.0
    assert set(timing["per_round_seconds"].keys()) == {"2", "3", "4", "5"}
    assert all(val >= 0.0 for val in timing["per_round_seconds"].values())

    assert metrics["summary"]["rounds_evaluated"] == [2, 3, 4, 5]
    assert len(metrics["summary"]["by_round"]) == 4


def test_individual_metric_functions() -> None:
    sac = compute_sac(rounds=4, samples=32, seed=1)
    assert len(sac["matrix"]) == 16
    _assert_all_numbers_finite(sac)

    diff = compute_round_diffusion(rounds=4, samples=32, seed=1)
    assert len(diff["by_round"]) == 4
    _assert_all_numbers_finite(diff)

    bounds = compute_sbox_bounds(rounds_list=(2, 3, 4, 5))
    assert bounds["per_round"]["2"]["max_ddt_prob_bound"] > bounds["per_round"]["5"]["max_ddt_prob_bound"]
    assert bounds["per_round"]["2"]["max_lat_bias_bound"] > bounds["per_round"]["5"]["max_lat_bias_bound"]
    _assert_all_numbers_finite(bounds)


def test_report_and_plot_generation(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.json"
    written = generate_report(output_path=metrics_file, samples=32, seed=11)
    assert metrics_file.exists()

    loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded == written
    _assert_all_numbers_finite(loaded)

    avalanche_png, sbox_png = generate_plots(output_dir=tmp_path, metrics_path=metrics_file)
    assert avalanche_png.exists() and avalanche_png.stat().st_size > 0
    assert sbox_png.exists() and sbox_png.stat().st_size > 0
