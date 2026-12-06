#!/usr/bin/env python3
"""Latency of an agreement read for the Agience whitepaper, section 10.

The read is `resolvable` from prism's `read` contract (`prism.instrument`), as Ember fills it
(`import ember` installs `ember.optics` as the default instrument): the count of modes above the
noise floor of an ordered (T, F) frame. It is timed against the number of observations T, in
`OBSERVATIONS`, at F features.

The frame is seeded: one shared mode carried by every feature, plus independent noise. Its content
sets what the read returns, not what the read costs; the count each frame returned is reported
beside its timings so the run states what it read.

Each measurement is the wall time of one call over `REPS` calls, after one untimed call per frame;
reported as median and 95th percentile (nearest rank) in milliseconds, with the commit measured.

    python scripts/bench_whitepaper.py --out bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

OBSERVATIONS = (10, 100, 1000)
FEATURES = 16
REPS = 200
SEED = 0


def _stats(samples_ns: list) -> dict:
    ms = sorted(s / 1e6 for s in samples_ns)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3),
            "p95_ms": round(ms[math.ceil(0.95 * len(ms)) - 1], 3)}


def _commit() -> str:
    root = Path(__file__).resolve().parents[1]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def _frame(t: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    mode = rng.standard_normal((t, 1))
    return mode @ rng.standard_normal((1, FEATURES)) + rng.standard_normal((t, FEATURES))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, help="write the result JSON here as well as to stdout")
    args = ap.parse_args()

    import ember  # noqa: F401  (installs ember.optics as prism's default instrument)
    from prism.instrument import get_default, require

    resolvable = require(get_default(), "resolvable", contract="read", at="bench_whitepaper")
    result = {"repo": "agience-ember", "commit": _commit(), "script": "scripts/bench_whitepaper.py",
              "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "read": "prism.instrument read.resolvable (ember.optics.resolvable)",
              "features": FEATURES, "agreement_read": {}}
    for t in OBSERVATIONS:
        frame = _frame(t)
        k = resolvable(frame)
        out = []
        for _ in range(REPS):
            start = time.perf_counter_ns()
            got = resolvable(frame)
            out.append(time.perf_counter_ns() - start)
            if got != k:
                raise SystemExit(f"the read moved on a fixed frame: {got} after {k} (T={t})")
        result["agreement_read"][str(t)] = {**_stats(out), "resolvable": k}

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
