"""Live/Approval runner entrypoint with explicit SAFE_MODE and compliance gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import TradingMode, load_settings


def main() -> None:
    settings = load_settings()
    if settings.safe_mode:
        print("BLOCKED: SAFE_MODE=true. Live order placement is disabled.")
        sys.exit(1)
    if settings.trading_mode == TradingMode.PAPER:
        print("BLOCKED: TRADING_MODE=PAPER. Set TRADING_MODE=APPROVAL or LIVE in .env after completing the Go-Live Checklist.")
        sys.exit(1)
    if not settings.kite_api_key or not settings.kite_access_token:
        print("BLOCKED: Missing KITE_API_KEY or KITE_ACCESS_TOKEN.")
        sys.exit(1)
    print("Pre-flight checks passed. Launch FastAPI via: uvicorn app.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
