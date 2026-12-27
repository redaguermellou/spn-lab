"""Differential and linear trail discovery and scoring for spn-lab."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from .cipher import P_PERM, SBOX, _permute
from .tables import build_ddt, build_lat


def find_top_ddt_entries(
    sbox: Sequence[int] = SBOX,
    top_k: int | None = 10,
) -> list[dict[str, Any]]:
    """Return top non-zero DDT entries ``(dx, dy)`` sorted by count descending."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1 or None")

    ddt = build_ddt(sbox)
    entries: list[dict[str, Any]] = []
    for dx in range(1, 16):
        for dy in range(1, 16):
            count = ddt[dx][dy]
            if count > 0:
                entries.append(
                    {
                        "dx": dx,
                        "dy": dy,
                        "count": count,
                        "probability": count / 16.0,
                    }
                )
    entries.sort(key=lambda item: (-item["count"], item["dx"], item["dy"]))
    return entries if top_k is None else entries[:top_k]


def find_top_lat_entries(
    sbox: Sequence[int] = SBOX,
    top_k: int | None = 10,
) -> list[dict[str, Any]]:
    """Return top non-zero LAT biases ``(alpha, beta)`` sorted by ``|bias|`` descending."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1 or None")

    lat = build_lat(sbox)
    entries: list[dict[str, Any]] = []
    for alpha in range(1, 16):
        for beta in range(1, 16):
            bias_count = lat[alpha][beta]
            if bias_count != 0:
                bias = bias_count / 16.0
                entries.append(
                    {
                        "alpha": alpha,
                        "beta": beta,
                        "bias_count": bias_count,
                        "abs_bias_count": abs(bias_count),
                        "bias": bias,
                        "abs_bias": abs(bias),
                        "match_probability": 0.5 + bias,
                    }
                )
    entries.sort(key=lambda item: (-item["abs_bias_count"], item["alpha"], item["beta"]))
    return entries if top_k is None else entries[:top_k]


def score_differential_trail(
    round_transitions: Sequence[tuple[int, int]],
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
) -> float:
    """Compute exact theoretical differential probability of a multi-round SPN trail."""
    if not round_transitions:
        raise ValueError("round_transitions must be non-empty")

    ddt = build_ddt(sbox)
    probability = 1.0

    for idx, (delta_in, delta_out) in enumerate(round_transitions):
        if not (0 <= delta_in <= 0xFFFF and 0 <= delta_out <= 0xFFFF):
            raise ValueError("Round states must be 16-bit unsigned integers")
        if idx > 0:
            prev_out = round_transitions[idx - 1][1]
            expected_in = _permute(prev_out, perm)
            if delta_in != expected_in:
                raise ValueError(
                    f"Round {idx + 1} delta_in ({delta_in:#06x}) does not match "
                    f"P_PERM(prev delta_out) ({expected_in:#06x})"
                )

        for nibble_idx in range(4):
            shift = 4 * nibble_idx
            dx = (delta_in >> shift) & 0xF
            dy = (delta_out >> shift) & 0xF
            probability *= ddt[dx][dy] / 16.0
            if probability == 0.0:
                return 0.0

    return probability


def score_linear_trail(
    round_transitions: Sequence[tuple[int, int]],
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
) -> float:
    """Compute theoretical signed linear bias of a multi-round SPN trail via Piling-Up Lemma."""
    if not round_transitions:
        raise ValueError("round_transitions must be non-empty")

    lat = build_lat(sbox)
    product = 1.0
    active_sboxes = 0

    for idx, (alpha_in, beta_out) in enumerate(round_transitions):
        if not (0 <= alpha_in <= 0xFFFF and 0 <= beta_out <= 0xFFFF):
            raise ValueError("Round masks must be 16-bit unsigned integers")
        if idx > 0:
            prev_out = round_transitions[idx - 1][1]
            expected_in = _permute(prev_out, perm)
            if alpha_in != expected_in:
                raise ValueError(
                    f"Round {idx + 1} alpha_in ({alpha_in:#06x}) does not match "
                    f"P_PERM(prev beta_out) ({expected_in:#06x})"
                )

        for nibble_idx in range(4):
            shift = 4 * nibble_idx
            a = (alpha_in >> shift) & 0xF
            b = (beta_out >> shift) & 0xF
            if a == 0 and b == 0:
                continue
            bias = lat[a][b] / 16.0
            if bias == 0.0:
                return 0.0
            product *= bias
            active_sboxes += 1

    if active_sboxes == 0:
        return 0.5
    return (2 ** (active_sboxes - 1)) * product


def _expand_nibble_layer(
    state_in: int,
    options_per_dx: list[list[tuple[int, float]]],
    max_branch: int,
) -> list[tuple[int, float, int]]:
    """Expand all active nibbles of ``state_in`` into ``(state_out, factor, active_count)``."""
    active_nibbles: list[tuple[int, list[tuple[int, float]]]] = []
    for nibble_idx in range(4):
        shift = 4 * nibble_idx
        nib = (state_in >> shift) & 0xF
        if nib != 0:
            opts = options_per_dx[nib][:max_branch]
            if not opts:
                return []
            active_nibbles.append((shift, opts))

    results: list[tuple[int, float, int]] = []
    active_count = len(active_nibbles)
    option_lists = [opts for _, opts in active_nibbles]
    shifts = [shift for shift, _ in active_nibbles]

    for combo in itertools.product(*option_lists):
        state_out = 0
        factor = 1.0
        for shift, (out_nib, score) in zip(shifts, combo):
            state_out |= out_nib << shift
            factor *= score
        results.append((state_out, factor, active_count))
    return results


def find_differential_trails(
    rounds: int,
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
    top_k: int = 5,
    beam_width: int = 48,
    max_branch: int = 4,
) -> list[dict[str, Any]]:
    """Find top multi-round 16-bit SPN differential trails using ``build_ddt``."""
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError("rounds must be an integer >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    ddt = build_ddt(sbox)
    options_per_dx: list[list[tuple[int, float]]] = [[] for _ in range(16)]
    for dx in range(1, 16):
        opts = [
            (dy, ddt[dx][dy] / 16.0)
            for dy in range(1, 16)
            if ddt[dx][dy] > 0
        ]
        opts.sort(key=lambda t: (-t[1], t[0]))
        options_per_dx[dx] = opts

    # Seed beam with all single-nibble non-zero input differences.
    beam: list[tuple[float, int, list[tuple[int, int]]]] = []
    for nibble_idx in range(4):
        shift = 4 * nibble_idx
        for dx in range(1, 16):
            delta_in = dx << shift
            for dy, prob in options_per_dx[dx][:max_branch]:
                delta_out = dy << shift
                beam.append((prob, 1, [(delta_in, delta_out)]))

    beam.sort(key=lambda item: (-item[0], item[2][0][0], item[2][-1][1]))
    beam = beam[:beam_width]

    for _ in range(1, rounds):
        next_beam: list[tuple[float, int, list[tuple[int, int]]]] = []
        for prob, active_count, path in beam:
            next_in = _permute(path[-1][1], perm)
            for next_out, layer_prob, layer_active in _expand_nibble_layer(
                next_in, options_per_dx, max_branch=max_branch
            ):
                next_beam.append(
                    (
                        prob * layer_prob,
                        active_count + layer_active,
                        path + [(next_in, next_out)],
                    )
                )
        next_beam.sort(key=lambda item: (-item[0], item[2][0][0], item[2][-1][1]))
        beam = next_beam[:beam_width]

    trails: list[dict[str, Any]] = []
    for _, active_count, path in beam[:top_k]:
        exact_prob = score_differential_trail(path, sbox=sbox, perm=perm)
        trails.append(
            {
                "rounds": rounds,
                "delta_in": path[0][0],
                "delta_out": path[-1][1],
                "round_transitions": path,
                "active_sboxes": active_count,
                "probability": exact_prob,
            }
        )
    return trails


def find_linear_trails(
    rounds: int,
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
    top_k: int = 5,
    beam_width: int = 48,
    max_branch: int = 4,
) -> list[dict[str, Any]]:
    """Find top multi-round 16-bit SPN linear trails using ``build_lat``."""
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError("rounds must be an integer >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    lat = build_lat(sbox)
    # Track signed correlation c = 2 * bias so correlations multiply directly across S-boxes.
    options_per_alpha: list[list[tuple[int, float]]] = [[] for _ in range(16)]
    for alpha in range(1, 16):
        opts = [
            (beta, 2.0 * (lat[alpha][beta] / 16.0))
            for beta in range(1, 16)
            if lat[alpha][beta] != 0
        ]
        opts.sort(key=lambda t: (-abs(t[1]), t[0]))
        options_per_alpha[alpha] = opts

    beam: list[tuple[float, int, list[tuple[int, int]]]] = []
    for nibble_idx in range(4):
        shift = 4 * nibble_idx
        for alpha in range(1, 16):
            alpha_in = alpha << shift
            for beta, corr in options_per_alpha[alpha][:max_branch]:
                beta_out = beta << shift
                beam.append((corr, 1, [(alpha_in, beta_out)]))

    beam.sort(key=lambda item: (-abs(item[0]), item[2][0][0], item[2][-1][1]))
    beam = beam[:beam_width]

    for _ in range(1, rounds):
        next_beam: list[tuple[float, int, list[tuple[int, int]]]] = []
        for corr, active_count, path in beam:
            next_in = _permute(path[-1][1], perm)
            for next_out, layer_corr, layer_active in _expand_nibble_layer(
                next_in, options_per_alpha, max_branch=max_branch
            ):
                next_beam.append(
                    (
                        corr * layer_corr,
                        active_count + layer_active,
                        path + [(next_in, next_out)],
                    )
                )
        next_beam.sort(key=lambda item: (-abs(item[0]), item[2][0][0], item[2][-1][1]))
        beam = next_beam[:beam_width]

    trails: list[dict[str, Any]] = []
    for _, active_count, path in beam[:top_k]:
        exact_bias = score_linear_trail(path, sbox=sbox, perm=perm)
        trails.append(
            {
                "rounds": rounds,
                "alpha_in": path[0][0],
                "beta_out": path[-1][1],
                "round_transitions": path,
                "active_sboxes": active_count,
                "bias": exact_bias,
                "abs_bias": abs(exact_bias),
                "match_probability": 0.5 + exact_bias,
            }
        )
    return trails
