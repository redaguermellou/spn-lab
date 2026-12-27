# spn-lab

Educational 16-bit Substitution-Permutation Network (SPN) cipher, cryptanalysis table builders, avalanche/diffusion metrics, trail search, hypothesis evaluation, reporting, and visualization.

## Features

- **16-bit SPN Cipher (`spn_lab.cipher`)**:
  - 4-bit S-box (`SBOX`) applied across four nibbles.
  - 16-bit bit-permutation (`P_PERM`), omitted on the final round.
  - Deterministic round-key derivation via `derive_round_keys(master_key, rounds)`.
  - `encrypt_block(plaintext, round_keys)` and `decrypt_block(ciphertext, round_keys)`.
- **Cryptanalysis Tables (`spn_lab.tables`)**:
  - `build_ddt(sbox)`: 16×16 Difference Distribution Table (difference counts).
  - `build_lat(sbox)`: 16×16 Linear Approximation Table (bias counts shifted by −8).
- **Metrics, Report & Plots (`spn_lab.metrics`, `spn_lab.report`, `spn_lab.plot`)**:
  - Strict Avalanche Criterion (SAC) bit-flip ratios, round-by-round Hamming weight diffusion, and maximum DDT/LAT bounds across rounds 2..5.
  - JSON summary + timing report (`artifacts/metrics.json`).
  - Matplotlib visualizations (`artifacts/avalanche_rounds.png`, `artifacts/sbox_profiles.png`).
- **Trails & Hypothesis Evaluation (`spn_lab.trails`, `spn_lab.hypothesis_eval`)**:
  - Top non-zero DDT `(dx, dy)` and LAT `(alpha, beta)` entries with theoretical probabilities/biases, plus multi-round differential and linear trail search/scoring.
  - Empirical vs. theoretical pair-match evaluation over 250, 1000, and 4000 chosen/known plaintext pairs (`artifacts/eval_summary.json`).

## Usage

```bash
pip install -e .
pytest -v
python -m spn_lab.report
python -m spn_lab.plot
python -m spn_lab.hypothesis_eval
```
