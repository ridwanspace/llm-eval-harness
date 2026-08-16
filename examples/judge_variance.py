#!/usr/bin/env python3
"""Report judge score spread across repeated judge samples.

Usage:
    python examples/judge_variance.py examples/suites/support_qa_v1.yaml 1 3 5

For each requested ``--judge-repeat`` value this runs the suite and prints the mean score
plus the largest spread (max sample - min sample) seen on any judged scorer. Against the
deterministic mock provider the spread is always 0.0; against a real judge it tells you
where to set your diff tolerance.
"""

from __future__ import annotations

import sys
from pathlib import Path

from llm_eval.runner import run_suite_file


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    suite = Path(argv[1])
    repeats = [int(a) for a in argv[2:]] or [1, 3, 5]

    for k in repeats:
        result = run_suite_file(suite, judge_repeat=k)
        spreads = [
            max(s.samples) - min(s.samples)
            for c in result.cases
            for s in c.scores
            if len(s.samples) > 1
        ]
        print(
            f"  --judge-repeat {k}: mean={result.mean_score:.4f}  "
            f"max_spread={max(spreads) if spreads else 0.0:.4f}  "
            f"scorers_sampled={len(spreads)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
