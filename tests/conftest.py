"""Skip ``external`` tests when the binaries they need are not configured.

Usage: ``@pytest.mark.external("fastchess")`` or ``("fastchess", "stockfish")``. They run
only where the tools are configured (env vars or ``configs/local.yaml``), so CI and mutmut
skip them. A tool that is configured but wrong is not skipped: the test fails with the
error that says what to fix.
"""

import pytest

from chess_engine.tools import ToolError, find_tool


def _is_missing(name):
    try:
        return find_tool(name) is None
    except ToolError:
        return False  # configured but wrong: let the test fail with the real message


def pytest_collection_modifyitems(config, items):
    for item in items:
        marker = item.get_closest_marker("external")
        if marker is None:
            continue
        missing = [name for name in marker.args if _is_missing(name)]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"not configured: {', '.join(missing)}"))
