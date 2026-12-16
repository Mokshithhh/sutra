"""YAML configuration loading and environment handling."""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import yaml

from sutra.paths import CONFIG_DIR, ROOT

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


@cache
def load_config(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` as a dict (cached)."""
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def active_profile() -> str:
    """Data profile selected via SUTRA_PROFILE (``full`` or ``sample``)."""
    return os.environ.get("SUTRA_PROFILE", "full")
