"""Run ``mutmut`` on the modules that changed, or on the whole package.

Usage:

    uv run python scripts/mutation_run.py --base origin/main    # what this branch changes
    uv run python scripts/mutation_run.py                       # everything
    uv run python scripts/mutation_report.py                    # afterwards, the summary

With ``--base`` only the modules of ``src/`` that differ between HEAD and its common ancestor
with that ref are mutated (committed changes only). The whole test suite still judges them. A
weakened test of a module that did not change goes unnoticed, so CI mutates everything on
``main``. On Windows, add ``--max-children 2`` (see ``mutation_report.py``).

Exits with the status of ``mutmut``, or 0 when there is nothing to mutate.
"""

import argparse
import ast
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath


def changed_sources(base: str) -> list[str]:
    """Python files under ``src/`` added, modified or renamed since the common ancestor."""
    command = ["git", "diff", "--name-only", "--diff-filter=d", "-z", f"{base}...HEAD"]
    result = subprocess.run(
        [*command, "--", "src/"], capture_output=True, encoding="utf-8", check=False
    )
    if result.returncode != 0:
        raise SystemExit(f"cannot compare HEAD with {base}: {result.stderr.strip()}")
    return sorted(path for path in result.stdout.split("\0") if path.endswith(".py"))


def has_functions(path: Path) -> bool:
    """Whether ``mutmut`` can mutate the file: it only mutates the body of functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) for node in ast.walk(tree))


def pattern(path: str) -> str:
    """Pattern that matches the mutants of a module: ``src/pkg/a.py`` -> ``pkg.a.x*``.

    ``mutmut`` calls them ``pkg.a.x_function__mutmut_1`` (or ``xǁClassǁmethod``), and drops
    ``__init__`` from the name of a package.
    """
    parts = PurePosixPath(path).with_suffix("").parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join((*parts, "x*"))


def run_mutmut(patterns: Sequence[str], max_children: int | None) -> int:
    # The installed command and not ``python -m mutmut``: a spawned process (Windows, macOS)
    # does not import a package's ``__main__`` again, so the workers of mutmut cannot start.
    program = shutil.which("mutmut", path=str(Path(sys.executable).parent))
    if program is None:
        raise SystemExit("mutmut is not installed in this environment (run uv sync)")
    limit = [] if max_children is None else ["--max-children", str(max_children)]
    return subprocess.run([program, "run", *limit, *patterns], check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--base", help="mutate only the modules changed since this git ref")
    parser.add_argument("--max-children", type=int, help="parallel processes of mutmut")
    args = parser.parse_args(argv)

    patterns: list[str] = []
    if args.base is not None:
        sources = [path for path in changed_sources(args.base) if has_functions(Path(path))]
        if not sources:
            print(f"No function of src/ changed since {args.base}: nothing to mutate")
            return 0
        patterns = [pattern(path) for path in sources]
        print("Mutating:", *sources, sep="\n  ", flush=True)
    return run_mutmut(patterns, args.max_children)


if __name__ == "__main__":
    sys.exit(main())
