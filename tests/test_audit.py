"""Tests for SPN cryptographic vulnerability detection and auto-hardening."""

from __future__ import annotations

import json
from pathlib import Path

from spn_lab.audit import audit_spn, harden_spn, synthesize_optimal_sbox
from spn_lab.cipher import P_PERM, SBOX
from spn_lab.tables import build_ddt, build_lat


def test_audit_detects_default_heys_sbox_vulnerabilities() -> None:
    result = audit_spn(sbox=SBOX, perm=P_PERM, rounds=4, sac_samples=64, seed=42)
    assert result["passed"] is False
    vuln_ids = {v["id"] for v in result["vulnerabilities"]}
    assert "HIGH_DIFFERENTIAL_UNIFORMITY" in vuln_ids
    assert "HIGH_LINEAR_BIAS" in vuln_ids
    assert "SBOX_FIXED_OR_OPPOSITE_POINTS" in vuln_ids
    assert "INSUFFICIENT_ROUND_SECURITY" in vuln_ids


def test_synthesize_optimal_sbox_meets_theoretical_bounds() -> None:
    opt = synthesize_optimal_sbox(seed=42)
    assert len(opt) == 16
    assert sorted(opt) == list(range(16))

    ddt = build_ddt(opt)
    lat = build_lat(opt)
    max_ddt = max(ddt[dx][dy] for dx in range(1, 16) for dy in range(16))
    max_lat = max(abs(lat[a][b]) for a in range(1, 16) for b in range(16))
    assert max_ddt == 4
    assert max_lat == 4
    assert all(opt[x] != x and opt[x] != (x ^ 0xF) for x in range(16))


def test_harden_spn_fixes_all_vulnerabilities_and_verifies_round_trip(tmp_path: Path) -> None:
    out_file = tmp_path / "audit_report.json"
    report = harden_spn(
        sbox=SBOX,
        perm=P_PERM,
        rounds=2,
        sac_samples=64,
        seed=42,
        output_path=out_file,
    )

    assert report["before"]["passed"] is False
    assert report["before"]["vulnerability_count"] >= 4
    assert report["after"]["passed"] is True
    assert report["after"]["vulnerability_count"] == 0
    assert report["round_trip_verified"] is True
    assert report["all_vulnerabilities_resolved"] is True
    assert report["after"]["metrics"]["max_ddt_count"] == 4
    assert report["after"]["metrics"]["max_lat_bias_count"] == 4
    assert report["after"]["config"]["rounds"] >= 4

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["all_vulnerabilities_resolved"] is True


def test_harden_spn_fixes_broken_permutation_and_non_bijective_sbox() -> None:
    broken_sbox = [0] * 16
    identity_perm = list(range(16))
    report = harden_spn(
        sbox=broken_sbox,
        perm=identity_perm,
        rounds=2,
        sac_samples=64,
        seed=7,
    )
    before_ids = {v["id"] for v in report["before"]["vulnerabilities"]}
    assert "NON_BIJECTIVE_SBOX" in before_ids
    assert "WEAK_PERMUTATION_LAYER" in before_ids
    assert report["all_vulnerabilities_resolved"] is True
