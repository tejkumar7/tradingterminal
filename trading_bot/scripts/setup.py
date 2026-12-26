"""First-run database & environment initialization script."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import load_settings
from storage.database import DatabaseManager
from storage.migrations import run_migrations


def main() -> None:
    settings = load_settings()
    settings.jsonl_log_dir.mkdir(parents=True, exist_ok=True)
    db = DatabaseManager(settings.database_url)
    run_migrations(db)
    print(f"Initialized database at {db.db_path} and logs at {settings.jsonl_log_dir}")


if __name__ == "__main__":
    main()
