"""Shared helpers for the three MCP servers."""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

logging.disable(logging.INFO)      # keep stderr quiet: the MCP SDK logs every rejected call at INFO level


def db_path() -> str:
    return os.environ.get("DATA_DB", "data/vridhi.db")


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR", "data/docs"))


def connect() -> sqlite3.Connection:
    path = db_path()
    if not Path(path).exists():
        raise FileNotFoundError(f"DATA_DB not found: {path}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def rows(sql: str, params: tuple = ()) -> list[dict]:
    con = connect()
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


def clean_id(value) -> str:
    return str(value or "").strip()
