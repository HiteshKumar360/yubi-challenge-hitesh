# Yubi Challenge – Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices illiquid bonds from features and returns a point estimate with a
conformally calibrated 90% interval, plus a drift monitor that detects and
recovers from market-regime shifts.

## Run (end-to-end on sample data)

    docker build -t yubi-p2 . && docker run --rm yubi-p2

Equivalent: `make run` (Linux/macOS) or `.\run.ps1` (Windows).
The pipeline itself runs in seconds; build time depends on network speed
(dependencies are pinned in `requirements.lock`, base image `python:3.12.10-slim`).

## Tests

    make test        # or: pytest -q

Covers unit, edge-case and invariant conditions (conformal rank, nested
intervals, coverage, determinism, drift detection).

## Benchmarks (10 seeds, ~3 minutes, not part of `make run`)

    python -m src.eval.benchmark

Saved output: `benchmark_results.txt`.

## Architecture

    src/data/         seeded synthetic generator, bond pricing, split
    src/models/       rating-mean baseline, LightGBM quantile model
    src/calibration/  CQR, Mondrian (per-rating) CQR, drift monitor
    src/eval/         benchmark and per-rating evaluation
    src/pipeline.py   end-to-end flow; src/run.py prints the metrics table

Flow: generate bonds -> train/calibration/test split -> LightGBM quantile
models on spread -> Mondrian conformal calibration -> spread-to-price
conversion -> drift monitor with recalibration.

See SUBMISSION.md for the technical write-up.