"""Locate the shipped input artifacts.

The analysis was first run with every artifact under ``results_estimability/``.
In this repository the small inputs live in ``data/derived/`` and run outputs in
``outputs/``. Two scripts are kept byte-identical to the versions whose SHA-256
was recorded before the saturation runs, so they still name the old directory;
:func:`resolve_input` maps such a path to its new location when the old one is
absent. Paths that exist are returned unchanged.
"""

from __future__ import annotations

from pathlib import Path

LEGACY_ROOT = "results_estimability"
INPUT_ROOT = Path("data/derived")
OUTPUT_ROOT = Path("outputs")


def resolve_input(path: str | Path) -> Path:
    """Return ``path``, or its ``data/derived`` / ``outputs`` equivalent if it is a legacy path."""
    path = Path(path)
    if path.exists() or not path.parts or path.parts[0] != LEGACY_ROOT:
        return path
    rest = Path(*path.parts[1:])
    for root in (INPUT_ROOT, OUTPUT_ROOT):
        if (root / rest).exists():
            return root / rest
    return path
