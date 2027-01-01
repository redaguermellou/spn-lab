"""Cryptographic vulnerability auditor and auto-hardener for 16-bit SPN ciphers."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .cipher import P_PERM, SBOX, _permute, _substitute, derive_round_keys
from .tables import build_ddt, build_lat

DEFAULT_MASTER_KEY: int = 0x12345678
DEFAULT_SEED: int = 42
DEFAULT_AUDIT_PATH = Path("artifacts/audit_report.json")


def _invert_table(table: Sequence[int]) -> list[int]:
    inv = [0] * len(table)
    for idx, val in enumerate(table):
        inv[val] = idx
    return inv


def _encrypt_custom(
    plaintext: int,
    round_keys: Sequence[int],
    sbox: Sequence[int],
    perm: Sequence[int],
) -> int:
    state = plaintext
    num_rounds = len(round_keys) - 1
    for r in range(num_rounds):
        state ^= round_keys[r]
        state = _substitute(state, sbox)
        if r < num_rounds - 1:
            state = _permute(state, perm)
    return state ^ round_keys[-1]


def _decrypt_custom(
    ciphertext: int,
    round_keys: Sequence[int],
    sbox: Sequence[int],
    perm: Sequence[int],
) -> int:
    inv_sbox = _invert_table(sbox)
    inv_perm = _invert_table(perm)
    state = ciphertext ^ round_keys[-1]
    num_rounds = len(round_keys) - 1
    for r in range(num_rounds - 1, -1, -1):
        if r < num_rounds - 1:
            state = _permute(state, inv_perm)
        state = _substitute(state, inv_sbox)
        state ^= round_keys[r]
    return state


def _sbox_profile(sbox: Sequence[int]) -> dict[str, Any]:
    is_bijective = len(sbox) == 16 and sorted(sbox) == list(range(16))
    ddt = build_ddt(sbox)
    lat = build_lat(sbox)
    max_ddt = max(ddt[dx][dy] for dx in range(1, 16) for dy in range(16))
    max_lat = max(abs(lat[a][b]) for a in range(1, 16) for b in range(16))
    fixed_points = [x for x in range(16) if sbox[x] == x]
    opposite_fixed_points = [x for x in range(16) if sbox[x] == (x ^ 0xF)]
    max_ddt_entries = sum(
        1 for dx in range(1, 16) for dy in range(16) if ddt[dx][dy] == max_ddt
    )
    return {
        "is_bijective": is_bijective,
        "max_ddt_count": max_ddt,
        "max_ddt_probability": max_ddt / 16.0,
        "max_lat_bias_count": max_lat,
        "max_lat_bias": max_lat / 16.0,
        "fixed_points": fixed_points,
        "opposite_fixed_points": opposite_fixed_points,
        "max_ddt_entry_count": max_ddt_entries,
    }


def _perm_nibble_fanout(perm: Sequence[int]) -> tuple[bool, int]:
    is_bijective = len(perm) == 16 and sorted(perm) == list(range(16))
    if not is_bijective:
        return False, 0
    min_fanout = 4
    for nibble in range(4):
        dst_nibbles = {perm[4 * nibble + bit] // 4 for bit in range(4)}
        min_fanout = min(min_fanout, len(dst_nibbles))
    return True, min_fanout


def _compute_custom_sac(
    sbox: Sequence[int],
    perm: Sequence[int],
    rounds: int,
    master_key: int | bytes | bytearray,
    samples: int,
    seed: int,
) -> dict[str, float]:
    round_keys = derive_round_keys(master_key, rounds)
    rng = random.Random(seed)
    plaintexts = [rng.randrange(0, 0x10000) for _ in range(samples)]

    flip_counts = [[0] * 16 for _ in range(16)]
    for pt in plaintexts:
        base_ct = _encrypt_custom(pt, round_keys, sbox, perm)
        for in_bit in range(16):
            diff = base_ct ^ _encrypt_custom(pt ^ (1 << in_bit), round_keys, sbox, perm)
            row = flip_counts[in_bit]
            for out_bit in range(16):
                if (diff >> out_bit) & 1:
                    row[out_bit] += 1

    flat = [count / samples for row in flip_counts for count in row]
    deviations = [abs(p - 0.5) for p in flat]
    return {
        "mean_flip_ratio": sum(flat) / len(flat),
        "max_abs_deviation": max(deviations),
        "mean_abs_deviation": sum(deviations) / len(deviations),
    }


def audit_spn(
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
    rounds: int = 4,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    sac_samples: int = 128,
    seed: int = DEFAULT_SEED,
    max_ddt_threshold: int = 4,
    max_lat_threshold: int = 4,
    max_sac_deviation_threshold: float = 0.16,
    max_diff_bound_threshold: float = 0.01,
    min_rounds: int = 4,
) -> dict[str, Any]:
    """Audit an SPN configuration for differential, linear, structural, and SAC weaknesses."""
    profile = _sbox_profile(sbox)
    perm_bijective, perm_fanout = _perm_nibble_fanout(perm)
    sac = _compute_custom_sac(
        sbox=sbox,
        perm=perm,
        rounds=max(1, rounds),
        master_key=master_key,
        samples=sac_samples,
        seed=seed,
    )

    diff_bound = (profile["max_ddt_probability"]) ** max(1, rounds)
    lat_bound = (2 ** (max(1, rounds) - 1)) * (profile["max_lat_bias"] ** max(1, rounds))

    vulnerabilities: list[dict[str, Any]] = []

    if not profile["is_bijective"]:
        vulnerabilities.append(
            {
                "id": "NON_BIJECTIVE_SBOX",
                "severity": "CRITICAL",
                "metric": "sbox_bijective",
                "observed": False,
                "threshold": True,
                "description": "S-box is not a bijection on 0..15, making decryption impossible.",
                "recommendation": "Replace with an invertible 4-bit permutation S-box.",
            }
        )

    if profile["max_ddt_count"] > max_ddt_threshold:
        vulnerabilities.append(
            {
                "id": "HIGH_DIFFERENTIAL_UNIFORMITY",
                "severity": "HIGH",
                "metric": "max_ddt_count",
                "observed": profile["max_ddt_count"],
                "threshold": max_ddt_threshold,
                "description": (
                    f"Max non-trivial DDT count is {profile['max_ddt_count']}/16 "
                    f"(p={profile['max_ddt_probability']:.3f}), exceeding optimal 4-bit bound {max_ddt_threshold}/16."
                ),
                "recommendation": "Synthesize an optimal 4-bit S-box with differential uniformity 4.",
            }
        )

    if profile["max_lat_bias_count"] > max_lat_threshold:
        vulnerabilities.append(
            {
                "id": "HIGH_LINEAR_BIAS",
                "severity": "HIGH",
                "metric": "max_lat_bias_count",
                "observed": profile["max_lat_bias_count"],
                "threshold": max_lat_threshold,
                "description": (
                    f"Max non-trivial |LAT| bias is {profile['max_lat_bias_count']}/16 "
                    f"(|eps|={profile['max_lat_bias']:.3f}), exceeding optimal 4-bit bound {max_lat_threshold}/16."
                ),
                "recommendation": "Synthesize an optimal 4-bit S-box with max |LAT| bias 4.",
            }
        )

    total_fixed = len(profile["fixed_points"]) + len(profile["opposite_fixed_points"])
    if total_fixed > 0:
        vulnerabilities.append(
            {
                "id": "SBOX_FIXED_OR_OPPOSITE_POINTS",
                "severity": "MEDIUM",
                "metric": "fixed_and_opposite_points",
                "observed": total_fixed,
                "threshold": 0,
                "description": (
                    f"S-box has {len(profile['fixed_points'])} fixed point(s) and "
                    f"{len(profile['opposite_fixed_points'])} opposite-fixed point(s)."
                ),
                "recommendation": "Eliminate all x where S(x) == x or S(x) == ~x.",
            }
        )

    if not perm_bijective or perm_fanout < 4:
        vulnerabilities.append(
            {
                "id": "WEAK_PERMUTATION_LAYER",
                "severity": "HIGH",
                "metric": "perm_min_nibble_fanout",
                "observed": perm_fanout,
                "threshold": 4,
                "description": "Bit permutation is non-bijective or does not fan each nibble across all 4 output nibbles.",
                "recommendation": "Use a full 4x4 bit-transpose permutation (P_PERM).",
            }
        )

    if rounds < min_rounds or diff_bound > max_diff_bound_threshold:
        vulnerabilities.append(
            {
                "id": "INSUFFICIENT_ROUND_SECURITY",
                "severity": "HIGH",
                "metric": "max_ddt_prob_bound",
                "observed": diff_bound,
                "threshold": max_diff_bound_threshold,
                "description": (
                    f"At {rounds} round(s), upper differential bound is {diff_bound:.4f} "
                    f"(target <= {max_diff_bound_threshold} with at least {min_rounds} rounds)."
                ),
                "recommendation": "Harden S-box and increase round count until differential bound <= 0.01.",
            }
        )

    if sac["max_abs_deviation"] > max_sac_deviation_threshold or abs(sac["mean_flip_ratio"] - 0.5) > 0.05:
        vulnerabilities.append(
            {
                "id": "WEAK_AVALANCHE_SAC",
                "severity": "MEDIUM",
                "metric": "sac_max_abs_deviation",
                "observed": sac["max_abs_deviation"],
                "threshold": max_sac_deviation_threshold,
                "description": (
                    f"SAC deviation ({sac['max_abs_deviation']:.4f}) or mean flip ratio "
                    f"({sac['mean_flip_ratio']:.4f}) fails avalanche threshold."
                ),
                "recommendation": "Increase round count and strengthen S-box diffusion.",
            }
        )

    return {
        "passed": len(vulnerabilities) == 0,
        "vulnerability_count": len(vulnerabilities),
        "config": {
            "rounds": rounds,
            "sbox": list(sbox),
            "perm": list(perm),
        },
        "metrics": {
            **profile,
            "perm_bijective": perm_bijective,
            "perm_min_nibble_fanout": perm_fanout,
            "multi_round_ddt_bound": diff_bound,
            "multi_round_lat_bound": lat_bound,
            "sac": sac,
        },
        "vulnerabilities": vulnerabilities,
    }


def _sbox_cost(sbox: Sequence[int]) -> tuple[int, int, int, int]:
    ddt = build_ddt(sbox)
    lat = build_lat(sbox)
    max_ddt = max(ddt[dx][dy] for dx in range(1, 16) for dy in range(16))
    max_lat = max(abs(lat[a][b]) for a in range(1, 16) for b in range(16))
    fixed = sum(1 for x in range(16) if sbox[x] == x or sbox[x] == (x ^ 0xF))
    max_ddt_cnt = sum(1 for dx in range(1, 16) for dy in range(16) if ddt[dx][dy] == max_ddt)
    return (max_ddt, max_lat, fixed, max_ddt_cnt)


def synthesize_optimal_sbox(
    seed: int = DEFAULT_SEED,
    max_restarts: int = 200,
    max_steps: int = 300,
) -> list[int]:
    """Synthesize a provably optimal 4-bit S-box (max DDT=4, max |LAT|=4, 0 fixed/opposite points).

    Uses stochastic hill-climbing with random restarts over 4-bit bijections.
    """
    rng = random.Random(seed)
    best_sbox = list(range(16))
    best_cost = _sbox_cost(best_sbox)

    for _ in range(max_restarts):
        candidate = list(range(16))
        rng.shuffle(candidate)
        cand_cost = _sbox_cost(candidate)

        for _ in range(max_steps):
            if cand_cost[0] <= 4 and cand_cost[1] <= 4 and cand_cost[2] == 0:
                return candidate

            i, j = rng.sample(range(16), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
            new_cost = _sbox_cost(candidate)

            if new_cost <= cand_cost:
                cand_cost = new_cost
                if cand_cost < best_cost:
                    best_cost = cand_cost
                    best_sbox = list(candidate)
            else:
                candidate[i], candidate[j] = candidate[j], candidate[i]

        if cand_cost[0] <= 4 and cand_cost[1] <= 4 and cand_cost[2] == 0:
            return candidate

    return best_sbox


def harden_spn(
    sbox: Sequence[int] = SBOX,
    perm: Sequence[int] = P_PERM,
    rounds: int = 4,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    sac_samples: int = 128,
    seed: int = DEFAULT_SEED,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Detect SPN vulnerabilities, automatically apply fixes, and verify the hardened cipher."""
    start = time.perf_counter()

    before = audit_spn(
        sbox=sbox,
        perm=perm,
        rounds=rounds,
        master_key=master_key,
        sac_samples=sac_samples,
        seed=seed,
    )

    fixed_sbox = list(sbox)
    fixed_perm = list(perm)
    fixed_rounds = max(1, rounds)
    applied_fixes: list[str] = []

    vuln_ids = {v["id"] for v in before["vulnerabilities"]}

    if vuln_ids & {
        "NON_BIJECTIVE_SBOX",
        "HIGH_DIFFERENTIAL_UNIFORMITY",
        "HIGH_LINEAR_BIAS",
        "SBOX_FIXED_OR_OPPOSITE_POINTS",
    }:
        fixed_sbox = synthesize_optimal_sbox(seed=seed)
        applied_fixes.append(
            "Replaced weak S-box with synthesized optimal 4-bit S-box "
            "(max DDT=4, max |LAT|=4, 0 fixed/opposite-fixed points)."
        )

    if "WEAK_PERMUTATION_LAYER" in vuln_ids:
        fixed_perm = list(P_PERM)
        applied_fixes.append("Replaced weak bit permutation with full 4x4 bit-transpose P_PERM.")

    # Ensure sufficient rounds for both differential bound and SAC avalanche.
    if fixed_rounds < 4:
        fixed_rounds = 4
        applied_fixes.append("Increased round count to minimum 4 rounds.")

    after = audit_spn(
        sbox=fixed_sbox,
        perm=fixed_perm,
        rounds=fixed_rounds,
        master_key=master_key,
        sac_samples=sac_samples,
        seed=seed,
    )

    while not after["passed"] and fixed_rounds < 8:
        remaining_ids = {v["id"] for v in after["vulnerabilities"]}
        if remaining_ids <= {"INSUFFICIENT_ROUND_SECURITY", "WEAK_AVALANCHE_SAC"}:
            fixed_rounds += 1
            applied_fixes.append(f"Increased round count to {fixed_rounds} to satisfy avalanche/bound thresholds.")
            after = audit_spn(
                sbox=fixed_sbox,
                perm=fixed_perm,
                rounds=fixed_rounds,
                master_key=master_key,
                sac_samples=sac_samples,
                seed=seed,
            )
        else:
            break

    # Verify lossless encryption/decryption round-trip on the hardened cipher.
    round_keys = derive_round_keys(master_key, fixed_rounds)
    rng = random.Random(seed)
    round_trip_ok = all(
        _decrypt_custom(
            _encrypt_custom(pt, round_keys, fixed_sbox, fixed_perm),
            round_keys,
            fixed_sbox,
            fixed_perm,
        )
        == pt
        for pt in [0x0000, 0xFFFF, 0xBEEF, 0x1234] + [rng.randrange(0x10000) for _ in range(64)]
    )

    elapsed = time.perf_counter() - start
    report: dict[str, Any] = {
        "before": before,
        "after": after,
        "applied_fixes": applied_fixes,
        "round_trip_verified": round_trip_ok,
        "all_vulnerabilities_resolved": after["passed"] and round_trip_ok,
        "timing": {
            "total_seconds": elapsed,
        },
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    report = harden_spn(output_path=DEFAULT_AUDIT_PATH)
    b = report["before"]
    a = report["after"]
    print(f"Before: {b['vulnerability_count']} vulnerability(ies) found")
    for v in b["vulnerabilities"]:
        print(f"  - [{v['severity']}] {v['id']}: {v['description']}")
    print("Applied fixes:")
    for fix in report["applied_fixes"]:
        print(f"  * {fix}")
    print(
        f"After:  {a['vulnerability_count']} vulnerability(ies) | "
        f"max_ddt={a['metrics']['max_ddt_count']}/16 | "
        f"max_|lat|={a['metrics']['max_lat_bias_count']}/16 | "
        f"rounds={a['config']['rounds']} | "
        f"round_trip={report['round_trip_verified']}"
    )
    print(f"Wrote {DEFAULT_AUDIT_PATH} ({report['timing']['total_seconds']:.4f}s)")


if __name__ == "__main__":
    main()
