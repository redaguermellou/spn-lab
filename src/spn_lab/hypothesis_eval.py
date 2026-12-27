"""Empirical vs. theoretical pair-match hypothesis evaluation for spn-lab."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .cipher import SBOX, derive_round_keys, encrypt_block
from .trails import (
    find_differential_trails,
    find_linear_trails,
    find_top_ddt_entries,
    find_top_lat_entries,
)

DEFAULT_SAMPLE_SIZES: tuple[int, ...] = (250, 1000, 4000)
DEFAULT_EVAL_ROUNDS: tuple[int, ...] = (1, 2, 3)
DEFAULT_MASTER_KEY: int = 0x12345678
DEFAULT_SEED: int = 42
DEFAULT_OUTPUT_PATH = Path("artifacts/eval_summary.json")


def _parity(value: int) -> int:
    return value.bit_count() & 1


def _linear_trail_key_parity(
    round_transitions: Sequence[tuple[int, int]],
    round_keys: Sequence[int],
) -> int:
    """Compute the fixed round-key parity along a linear approximation trail."""
    parity = 0
    for idx, (alpha_in, _) in enumerate(round_transitions):
        parity ^= _parity(alpha_in & round_keys[idx])
    beta_out = round_transitions[-1][1]
    parity ^= _parity(beta_out & round_keys[-1])
    return parity


def evaluate_differential_trail(
    trail: dict[str, Any],
    sample_sizes: Sequence[int] = DEFAULT_SAMPLE_SIZES,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate empirical vs. theoretical chosen-plaintext differential pair matches."""
    rounds = int(trail["rounds"])
    delta_in = int(trail["delta_in"])
    delta_out = int(trail["delta_out"])
    theo_prob = float(trail["probability"])
    round_keys = derive_round_keys(master_key, rounds)

    results_by_size: list[dict[str, Any]] = []
    for n_pairs in sample_sizes:
        rng = random.Random(seed + rounds * 100000 + n_pairs)
        matches = 0
        for _ in range(n_pairs):
            pt = rng.randrange(0, 0x10000)
            ct1 = encrypt_block(pt, round_keys)
            ct2 = encrypt_block(pt ^ delta_in, round_keys)
            if (ct1 ^ ct2) == delta_out:
                matches += 1

        emp_freq = matches / n_pairs
        std_err = math.sqrt(theo_prob * (1.0 - theo_prob) / n_pairs)
        results_by_size.append(
            {
                "num_pairs": n_pairs,
                "matches": matches,
                "expected_matches": n_pairs * theo_prob,
                "empirical_frequency": emp_freq,
                "theoretical_probability": theo_prob,
                "abs_error": abs(emp_freq - theo_prob),
                "std_error": std_err,
            }
        )

    return {
        "rounds": rounds,
        "delta_in": hex(delta_in),
        "delta_out": hex(delta_out),
        "active_sboxes": int(trail["active_sboxes"]),
        "theoretical_probability": theo_prob,
        "samples": results_by_size,
    }


def evaluate_linear_trail(
    trail: dict[str, Any],
    sample_sizes: Sequence[int] = DEFAULT_SAMPLE_SIZES,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate empirical vs. theoretical known-plaintext linear approximation matches."""
    rounds = int(trail["rounds"])
    alpha_in = int(trail["alpha_in"])
    beta_out = int(trail["beta_out"])
    theo_bias = float(trail["bias"])
    theo_abs_bias = abs(theo_bias)
    round_keys = derive_round_keys(master_key, rounds)

    key_parity = _linear_trail_key_parity(trail["round_transitions"], round_keys)
    key_adjusted_bias = -theo_bias if key_parity else theo_bias
    expected_match_freq = 0.5 + key_adjusted_bias

    results_by_size: list[dict[str, Any]] = []
    for n_pairs in sample_sizes:
        rng = random.Random(seed + rounds * 200000 + n_pairs)
        matches = 0
        for _ in range(n_pairs):
            pt = rng.randrange(0, 0x10000)
            ct = encrypt_block(pt, round_keys)
            if _parity(alpha_in & pt) == _parity(beta_out & ct):
                matches += 1

        emp_freq = matches / n_pairs
        emp_signed_bias = emp_freq - 0.5
        emp_abs_bias = abs(emp_signed_bias)
        std_err = math.sqrt(expected_match_freq * (1.0 - expected_match_freq) / n_pairs)
        results_by_size.append(
            {
                "num_pairs": n_pairs,
                "matches": matches,
                "expected_matches": n_pairs * expected_match_freq,
                "empirical_match_frequency": emp_freq,
                "theoretical_match_frequency": expected_match_freq,
                "empirical_signed_bias": emp_signed_bias,
                "theoretical_signed_bias": key_adjusted_bias,
                "empirical_abs_bias": emp_abs_bias,
                "theoretical_abs_bias": theo_abs_bias,
                "abs_frequency_error": abs(emp_freq - expected_match_freq),
                "abs_bias_error": abs(emp_abs_bias - theo_abs_bias),
                "std_error": std_err,
            }
        )

    return {
        "rounds": rounds,
        "alpha_in": hex(alpha_in),
        "beta_out": hex(beta_out),
        "active_sboxes": int(trail["active_sboxes"]),
        "key_parity": key_parity,
        "theoretical_abs_bias": theo_abs_bias,
        "theoretical_signed_bias": key_adjusted_bias,
        "theoretical_match_frequency": expected_match_freq,
        "samples": results_by_size,
    }


def run_hypothesis_evaluation(
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    sample_sizes: Sequence[int] = DEFAULT_SAMPLE_SIZES,
    rounds_list: Sequence[int] = DEFAULT_EVAL_ROUNDS,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run empirical vs. theoretical differential & linear evaluations and save JSON."""
    start = time.perf_counter()

    top_ddt = find_top_ddt_entries(SBOX, top_k=5)
    top_lat = find_top_lat_entries(SBOX, top_k=5)

    differential_evals: list[dict[str, Any]] = []
    linear_evals: list[dict[str, Any]] = []

    for r in rounds_list:
        best_diff = find_differential_trails(rounds=r, top_k=1)[0]
        differential_evals.append(
            evaluate_differential_trail(
                best_diff,
                sample_sizes=sample_sizes,
                master_key=master_key,
                seed=seed,
            )
        )

        best_lin = find_linear_trails(rounds=r, top_k=1)[0]
        linear_evals.append(
            evaluate_linear_trail(
                best_lin,
                sample_sizes=sample_sizes,
                master_key=master_key,
                seed=seed,
            )
        )

    elapsed = time.perf_counter() - start
    master_key_repr = hex(master_key) if isinstance(master_key, int) else bytes(master_key).hex()

    summary: dict[str, Any] = {
        "config": {
            "sample_sizes": list(sample_sizes),
            "rounds": list(rounds_list),
            "master_key": master_key_repr,
            "seed": seed,
        },
        "top_sbox_entries": {
            "ddt": top_ddt,
            "lat": top_lat,
        },
        "differential_evaluations": differential_evals,
        "linear_evaluations": linear_evals,
        "timing": {
            "total_seconds": elapsed,
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_hypothesis_evaluation()
    elapsed = summary["timing"]["total_seconds"]
    print(f"Wrote {DEFAULT_OUTPUT_PATH} ({elapsed:.4f}s)")


if __name__ == "__main__":
    main()
