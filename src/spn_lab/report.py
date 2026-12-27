"""Generate the JSON metrics report at ``artifacts/metrics.json``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .metrics import (
    DEFAULT_MASTER_KEY,
    DEFAULT_ROUNDS,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    compute_all_metrics,
)

DEFAULT_OUTPUT_PATH = Path("artifacts/metrics.json")


def generate_report(
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    rounds_list: Sequence[int] = DEFAULT_ROUNDS,
    master_key: int | bytes | bytearray = DEFAULT_MASTER_KEY,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute SPN metrics with timing and write them to ``output_path``."""
    metrics = compute_all_metrics(
        rounds_list=rounds_list,
        master_key=master_key,
        samples=samples,
        seed=seed,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    metrics = generate_report()
    total_s = metrics["timing"]["total_seconds"]
    print(f"Wrote {DEFAULT_OUTPUT_PATH} ({total_s:.4f}s)")


if __name__ == "__main__":
    main()
