"""Avalanche, diffusion, and differential/linear bound metrics for spn-lab."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from typing import Any

from .cipher import (
    P_PERM,
    SBOX,
    _permute,
    _substitute,
    derive_round_keys,
    encrypt_block,
)
from .tables import build_ddt, build_lat

DEFAULT_ROUNDS: tuple[int, ...] = (2, 3, 4, 5)
DEFAULT_MASTER_KEY: int = 0x12345678
DEFAULT_SAMPLES: int = 256
DEFAULT_SEED: int = 42


def _sample_plaintexts(samples: int, seed: int) -> list[int]:
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("samples must be an integer >= 1")
    rng = random.Random(seed)
    return [rng.randrange(0, 0x10000) for _ in range(samples)]


def compute_sac(
    rounds: int,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute the 16x16 Strict Avalanche Criterion (SAC) bit-flip ratio matrix."""
    round_keys = derive_round_keys(master_key, rounds)
    plaintexts = _sample_plaintexts(samples, seed)

    flip_counts = [[0] * 16 for _ in range(16)]
    for pt in plaintexts:
        base_ct = encrypt_block(pt, round_keys)
        for in_bit in range(16):
            diff = base_ct ^ encrypt_block(pt ^ (1 << in_bit), round_keys)
            row = flip_counts[in_bit]
            for out_bit in range(16):
                if (diff >> out_bit) & 1:
                    row[out_bit] += 1

    matrix = [[count / samples for count in row] for row in flip_counts]
    flat = [ratio for row in matrix for ratio in row]
    deviations = [abs(ratio - 0.5) for ratio in flat]
    per_input_bit_ratio = [sum(row) / 16.0 for row in matrix]

    return {
        "rounds": rounds,
        "samples": samples,
        "mean_flip_ratio": sum(flat) / len(flat),
        "min_flip_ratio": min(flat),
        "max_flip_ratio": max(flat),
        "mean_abs_deviation": sum(deviations) / len(deviations),
        "max_abs_deviation": max(deviations),
        "per_input_bit_ratio": per_input_bit_ratio,
        "matrix": matrix,
    }


def _encrypt_round_states(plaintext: int, round_keys: Sequence[int]) -> list[int]:
    """Return intermediate cipher states after each round 1..num_rounds."""
    state = plaintext
    num_rounds = len(round_keys) - 1
    states: list[int] = []
    for r in range(num_rounds):
        state ^= round_keys[r]
        state = _substitute(state, SBOX)
        if r < num_rounds - 1:
            state = _permute(state, P_PERM)
        else:
            state ^= round_keys[-1]
        states.append(state)
    return states


def compute_round_diffusion(
    rounds: int,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute round-by-round Hamming weight diffusion for single-bit plaintext flips."""
    round_keys = derive_round_keys(master_key, rounds)
    plaintexts = _sample_plaintexts(samples, seed)

    total_trials = samples * 16
    sum_hw = [0] * rounds
    sum_sq_hw = [0] * rounds
    min_hw = [16] * rounds
    max_hw = [0] * rounds

    for pt in plaintexts:
        base_states = _encrypt_round_states(pt, round_keys)
        for in_bit in range(16):
            flipped_states = _encrypt_round_states(pt ^ (1 << in_bit), round_keys)
            for idx in range(rounds):
                hw = (base_states[idx] ^ flipped_states[idx]).bit_count()
                sum_hw[idx] += hw
                sum_sq_hw[idx] += hw * hw
                if hw < min_hw[idx]:
                    min_hw[idx] = hw
                if hw > max_hw[idx]:
                    max_hw[idx] = hw

    by_round: list[dict[str, Any]] = []
    for idx in range(rounds):
        mean = sum_hw[idx] / total_trials
        variance = max(0.0, (sum_sq_hw[idx] / total_trials) - (mean * mean))
        by_round.append(
            {
                "round": idx + 1,
                "mean_hamming_weight": mean,
                "mean_hamming_ratio": mean / 16.0,
                "std_hamming_weight": math.sqrt(variance),
                "min_hamming_weight": min_hw[idx],
                "max_hamming_weight": max_hw[idx],
            }
        )

    final_step = by_round[-1]
    return {
        "rounds": rounds,
        "samples": samples,
        "final_mean_hamming_weight": final_step["mean_hamming_weight"],
        "final_mean_hamming_ratio": final_step["mean_hamming_ratio"],
        "final_std_hamming_weight": final_step["std_hamming_weight"],
        "final_min_hamming_weight": final_step["min_hamming_weight"],
        "final_max_hamming_weight": final_step["max_hamming_weight"],
        "by_round": by_round,
    }


def compute_sbox_bounds(
    sbox: Sequence[int] = SBOX,
    rounds_list: Sequence[int] = DEFAULT_ROUNDS,
) -> dict[str, Any]:
    """Compute single-S-box maxima and multi-round DDT/LAT upper bounds."""
    if not rounds_list:
        raise ValueError("rounds_list must be non-empty")
    for r in rounds_list:
        if not isinstance(r, int) or isinstance(r, bool) or r < 1:
            raise ValueError("Each round count must be an integer >= 1")

    ddt = build_ddt(sbox)
    lat = build_lat(sbox)

    max_ddt_count = max(ddt[dx][dy] for dx in range(1, 16) for dy in range(16))
    max_ddt_prob = max_ddt_count / 16.0

    max_lat_bias_count = max(abs(lat[a][b]) for a in range(1, 16) for b in range(16))
    max_lat_bias = max_lat_bias_count / 16.0
    max_lat_corr = 2.0 * max_lat_bias

    per_round: dict[str, dict[str, Any]] = {}
    for r in rounds_list:
        per_round[str(r)] = {
            "rounds": r,
            "min_active_sboxes": r,
            "max_ddt_prob_bound": max_ddt_prob**r,
            "max_lat_bias_bound": (2 ** (r - 1)) * (max_lat_bias**r),
            "max_lat_correlation_bound": max_lat_corr**r,
        }

    return {
        "max_ddt_count": max_ddt_count,
        "max_ddt_probability": max_ddt_prob,
        "max_lat_bias_count": max_lat_bias_count,
        "max_lat_bias": max_lat_bias,
        "max_lat_correlation": max_lat_corr,
        "per_round": per_round,
    }


def compute_all_metrics(
    rounds_list: Sequence[int] = DEFAULT_ROUNDS,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute SAC, round-by-round diffusion, and DDT/LAT bounds across ``rounds_list``."""
    rounds_tuple = tuple(rounds_list)
    if not rounds_tuple:
        raise ValueError("rounds_list must be non-empty")

    total_start = time.perf_counter()

    sbox_start = time.perf_counter()
    sbox_bounds = compute_sbox_bounds(SBOX, rounds_tuple)
    sbox_elapsed = time.perf_counter() - sbox_start

    rounds_data: dict[str, dict[str, Any]] = {}
    per_round_seconds: dict[str, float] = {}
    summary_by_round: list[dict[str, Any]] = []

    for r in rounds_tuple:
        r_start = time.perf_counter()
        sac = compute_sac(r, master_key=master_key, samples=samples, seed=seed)
        diffusion = compute_round_diffusion(
            r, master_key=master_key, samples=samples, seed=seed
        )
        bounds = sbox_bounds["per_round"][str(r)]
        r_elapsed = time.perf_counter() - r_start

        per_round_seconds[str(r)] = r_elapsed
        rounds_data[str(r)] = {
            "rounds": r,
            "sac": sac,
            "diffusion": diffusion,
            "bounds": bounds,
        }
        summary_by_round.append(
            {
                "rounds": r,
                "sac_mean_flip_ratio": sac["mean_flip_ratio"],
                "sac_max_abs_deviation": sac["max_abs_deviation"],
                "final_mean_hamming_weight": diffusion["final_mean_hamming_weight"],
                "final_mean_hamming_ratio": diffusion["final_mean_hamming_ratio"],
                "max_ddt_prob_bound": bounds["max_ddt_prob_bound"],
                "max_lat_bias_bound": bounds["max_lat_bias_bound"],
            }
        )

    total_elapsed = time.perf_counter() - total_start

    if isinstance(master_key, int):
        master_key_repr = hex(master_key)
    else:
        master_key_repr = bytes(master_key).hex()

    return {
        "config": {
            "rounds": list(rounds_tuple),
            "master_key": master_key_repr,
            "samples": samples,
            "seed": seed,
            "block_bits": 16,
        },
        "sbox": {
            "max_ddt_count": sbox_bounds["max_ddt_count"],
            "max_ddt_probability": sbox_bounds["max_ddt_probability"],
            "max_lat_bias_count": sbox_bounds["max_lat_bias_count"],
            "max_lat_bias": sbox_bounds["max_lat_bias"],
            "max_lat_correlation": sbox_bounds["max_lat_correlation"],
        },
        "rounds": rounds_data,
        "summary": {
            "rounds_evaluated": list(rounds_tuple),
            "by_round": summary_by_round,
        },
        "timing": {
            "total_seconds": total_elapsed,
            "sbox_bounds_seconds": sbox_elapsed,
            "per_round_seconds": per_round_seconds,
        },
    }
