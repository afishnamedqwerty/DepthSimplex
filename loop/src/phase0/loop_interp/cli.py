"""Backward-compatible CLI shim; prefer `loop_interp.cli` directly."""

from loop_interp.cli import build_parser, main

__all__ = ["build_parser", "main"]
