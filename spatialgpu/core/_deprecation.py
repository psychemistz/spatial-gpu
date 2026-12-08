"""Warnings for parameters that are accepted but have no effect."""

from __future__ import annotations

import warnings
from typing import Any


def warn_ignored(func: str, param: str, value: Any, default: Any) -> None:
    """DeprecationWarning (at the caller) if ``value`` is not the default."""
    try:
        same = value is default or bool(value == default)
    except Exception:  # e.g. an AnnData or array compared with None
        same = False
    if not same:
        warnings.warn(
            f"{func}(): '{param}' is ignored and will be removed in a future "
            "release.",
            DeprecationWarning,
            stacklevel=3,
        )
