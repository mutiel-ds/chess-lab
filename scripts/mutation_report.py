"""Summarize a finished ``mutmut run`` as Markdown.

Usage (after ``uv run mutmut run``):

    uv run python scripts/mutation_report.py [--min-score 0.9]

Prints the score and the surviving mutants. With ``--min-score`` it exits with
status 1 when the score is below the threshold. Works on any OS.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

STATS_FILE = Path("mutants") / "mutmut-cicd-stats.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()

    subprocess.run(
        [sys.executable, "-m", "mutmut", "export-cicd-stats"], check=True, capture_output=True
    )
    stats = json.loads(STATS_FILE.read_text(encoding="utf-8"))
    results = subprocess.run(
        [sys.executable, "-m", "mutmut", "results"], check=True, capture_output=True, text=True
    ).stdout
    survivors = [line.split(":")[0].strip() for line in results.splitlines() if "survived" in line]

    tested = stats["killed"] + stats["survived"] + stats["timeout"]
    score = stats["killed"] / tested if tested else 1.0

    print("## Mutation testing (mutmut)\n")
    print(f"- Score: **{score:.1%}** ({stats['killed']} killed / {tested} tested)")
    print(
        f"- Survived: {stats['survived']}, no tests: {stats['no_tests']}, "
        f"timeout: {stats['timeout']}, suspicious: {stats['suspicious']}"
    )
    if survivors:
        print("\n### Surviving mutants\n")
        print("Inspect one with `uv run mutmut show <name>`.\n")
        for name in survivors:
            print(f"- `{name}`")

    if args.min_score is not None and score < args.min_score:
        print(f"\nScore below the minimum of {args.min_score:.1%}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
