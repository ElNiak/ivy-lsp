"""Semantic model edge types.

The semantic model's only edges are calls.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["SemanticEdgeType"]


class SemanticEdgeType(Enum):
    """Edge types for the unified semantic model."""

    CALLS = "calls"  # action A invokes action B
