"""Shared fixtures: a small, seeded sample dataset generated once per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from sutra.data_gen.generate import generate


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate the 'sample' profile into a temp directory and return it."""
    out = tmp_path_factory.mktemp("sample_data")
    generate("sample", out)
    return out
