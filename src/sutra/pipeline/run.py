"""Run the dbt medallion pipeline programmatically.

Usage::

    python -m sutra.pipeline.run            # dbt build (models + tests) and docs generate
    python -m sutra.pipeline.run --no-docs
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from sutra import paths


def dbt_env() -> dict[str, str]:
    """Environment variables dbt needs (absolute paths, so dbt can run from any cwd)."""
    env = {
        "SUTRA_RAW_DIR": paths.raw_dir().resolve().as_posix(),
        "SUTRA_DUCKDB_PATH": paths.warehouse_path().resolve().as_posix(),
        "DBT_PROFILES_DIR": paths.DBT_DIR.as_posix(),
    }
    os.environ.update(env)
    return env


def run_dbt(args: Sequence[str]) -> bool:
    """Invoke dbt with the project/profile dirs set. Returns True on success."""
    from dbt.cli.main import dbtRunner

    dbt_env()
    cli = [
        *args,
        "--project-dir",
        paths.DBT_DIR.as_posix(),
        "--profiles-dir",
        paths.DBT_DIR.as_posix(),
    ]
    res = dbtRunner().invoke(cli)
    return bool(res.success)


def run_pipeline(docs: bool = True, select: str | None = None) -> bool:
    """dbt build (all layers + tests), then optionally dbt docs generate."""
    if not paths.raw_dir().exists():
        raise FileNotFoundError(f"No raw data at {paths.raw_dir()} - run `make data` first.")
    paths.warehouse_path().parent.mkdir(parents=True, exist_ok=True)
    build_args = ["build"] + (["--select", select] if select else [])
    ok = run_dbt(build_args)
    if ok and docs:
        ok = run_dbt(["docs", "generate"])
    return ok


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run the Sutra dbt pipeline")
    parser.add_argument("--no-docs", action="store_true")
    parser.add_argument("--select", default=None)
    a = parser.parse_args()
    sys.exit(0 if run_pipeline(docs=not a.no_docs, select=a.select) else 1)


if __name__ == "__main__":
    main()
