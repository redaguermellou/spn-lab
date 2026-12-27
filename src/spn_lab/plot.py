"""Generate SPN avalanche and S-box profile plots using matplotlib."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .cipher import SBOX
from .metrics import compute_all_metrics
from .tables import build_ddt, build_lat

DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_METRICS_PATH = DEFAULT_ARTIFACTS_DIR / "metrics.json"


def _load_or_compute_metrics(metrics_path: Path | str = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    path = Path(metrics_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return compute_all_metrics()


def plot_avalanche_rounds(
    metrics: dict[str, Any],
    output_path: Path | str = DEFAULT_ARTIFACTS_DIR / "avalanche_rounds.png",
) -> Path:
    """Plot SAC bit-flip ratios, round-by-round diffusion, and DDT/LAT bounds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rounds_list: list[int] = [int(r) for r in metrics["config"]["rounds"]]
    rounds_map = metrics["rounds"]

    sac_means = [rounds_map[str(r)]["sac"]["mean_flip_ratio"] for r in rounds_list]
    sac_mins = [rounds_map[str(r)]["sac"]["min_flip_ratio"] for r in rounds_list]
    sac_maxs = [rounds_map[str(r)]["sac"]["max_flip_ratio"] for r in rounds_list]

    max_round = max(rounds_list)
    trace = rounds_map[str(max_round)]["diffusion"]["by_round"]
    trace_rounds = [step["round"] for step in trace]
    trace_means = [step["mean_hamming_weight"] for step in trace]
    trace_stds = [step["std_hamming_weight"] for step in trace]

    ddt_bounds = [rounds_map[str(r)]["bounds"]["max_ddt_prob_bound"] for r in rounds_list]
    lat_bounds = [rounds_map[str(r)]["bounds"]["max_lat_bias_bound"] for r in rounds_list]
    sac_matrix = rounds_map[str(max_round)]["sac"]["matrix"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. SAC bit-flip ratios across rounds
    ax = axes[0, 0]
    ax.plot(rounds_list, sac_means, marker="o", color="#1f77b4", linewidth=2, label="Mean flip ratio")
    ax.fill_between(rounds_list, sac_mins, sac_maxs, color="#1f77b4", alpha=0.2, label="Min–Max across bit pairs")
    ax.axhline(0.5, color="#d62728", linestyle="--", linewidth=1.2, label="Ideal SAC (0.5)")
    ax.set_title("Strict Avalanche Criterion (SAC) vs. Rounds")
    ax.set_xlabel("Rounds")
    ax.set_ylabel("Bit-Flip Ratio")
    ax.set_xticks(rounds_list)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # 2. Round-by-round Hamming weight diffusion
    ax = axes[0, 1]
    lower = [m - s for m, s in zip(trace_means, trace_stds)]
    upper = [m + s for m, s in zip(trace_means, trace_stds)]
    ax.plot(trace_rounds, trace_means, marker="s", color="#2ca02c", linewidth=2, label="Mean Hamming weight")
    ax.fill_between(trace_rounds, lower, upper, color="#2ca02c", alpha=0.2, label="Mean ± 1 SD")
    ax.axhline(8.0, color="#d62728", linestyle="--", linewidth=1.2, label="Ideal 16-bit diffusion (8.0)")
    ax.set_title(f"Round-by-Round Hamming Weight Diffusion (1..{max_round})")
    ax.set_xlabel("Round")
    ax.set_ylabel("Hamming Weight (bits)")
    ax.set_xticks(trace_rounds)
    ax.set_ylim(0, 16)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # 3. Max DDT/LAT upper bounds across rounds
    ax = axes[1, 0]
    ax.semilogy(rounds_list, ddt_bounds, marker="o", color="#ff7f0e", linewidth=2, label="Max DDT prob bound")
    ax.semilogy(rounds_list, lat_bounds, marker="^", color="#9467bd", linewidth=2, label="Max LAT bias bound")
    ax.set_title("Upper Bounds on Differential & Linear Trails")
    ax.set_xlabel("Rounds")
    ax.set_ylabel("Bound (log scale)")
    ax.set_xticks(rounds_list)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # 4. SAC bit-pair heatmap for highest round
    ax = axes[1, 1]
    im = ax.imshow(sac_matrix, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_title(f"SAC Bit-Flip Matrix (Round {max_round})")
    ax.set_xlabel("Output Bit")
    ax.set_ylabel("Input Bit Flipped")
    ax.set_xticks(range(0, 16, 2))
    ax.set_yticks(range(0, 16, 2))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Flip Ratio")

    fig.suptitle("16-bit SPN Avalanche, Diffusion, and Cryptanalytic Bounds", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sbox_profiles(
    output_path: Path | str = DEFAULT_ARTIFACTS_DIR / "sbox_profiles.png",
) -> Path:
    """Plot the 16x16 DDT and LAT profiles of the 4-bit SPN S-box."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ddt = build_ddt(SBOX)
    lat = build_lat(SBOX)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    # DDT heatmap
    ax = axes[0]
    im_ddt = ax.imshow(ddt, cmap="viridis", vmin=0, vmax=16, aspect="equal")
    ax.set_title("S-Box Difference Distribution Table (DDT)")
    ax.set_xlabel("Output Difference (Δy)")
    ax.set_ylabel("Input Difference (Δx)")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels([f"{i:X}" for i in range(16)], fontsize=8)
    ax.set_yticklabels([f"{i:X}" for i in range(16)], fontsize=8)
    fig.colorbar(im_ddt, ax=ax, fraction=0.046, pad=0.04, label="Count (0..16)")

    # LAT heatmap
    ax = axes[1]
    im_lat = ax.imshow(lat, cmap="RdBu_r", vmin=-8, vmax=8, aspect="equal")
    ax.set_title("S-Box Linear Approximation Table (LAT, shifted −8)")
    ax.set_xlabel("Output Mask (β)")
    ax.set_ylabel("Input Mask (α)")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels([f"{i:X}" for i in range(16)], fontsize=8)
    ax.set_yticklabels([f"{i:X}" for i in range(16)], fontsize=8)
    fig.colorbar(im_lat, ax=ax, fraction=0.046, pad=0.04, label="Bias (−8..+8)")

    fig.suptitle("4-bit SPN S-Box Differential and Linear Profiles", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_plots(
    output_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> tuple[Path, Path]:
    """Generate both ``avalanche_rounds.png`` and ``sbox_profiles.png``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = _load_or_compute_metrics(metrics_path)
    avalanche_path = plot_avalanche_rounds(metrics, out_dir / "avalanche_rounds.png")
    sbox_path = plot_sbox_profiles(out_dir / "sbox_profiles.png")
    return avalanche_path, sbox_path


def main() -> None:
    avalanche_path, sbox_path = generate_plots()
    print(f"Wrote {avalanche_path} and {sbox_path}")


if __name__ == "__main__":
    main()
