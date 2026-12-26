"""Read-only probe of Kite Connect endpoints without a static IP."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import load_settings
from market_data.kite_auth import check_static_ip_status, get_token_status
from market_data.kite_client import LiveKiteService


def main() -> None:
    s = load_settings()
    ip_status = check_static_ip_status(s.whitelisted_static_ip)
    tok_status = get_token_status(s.kite_access_token)
    print(f"Public IP: {ip_status.detected_ip} | Static IP Match: {ip_status.is_matched} | {ip_status.reason}")
    print(f"Token Present: {tok_status.has_token} | Expires IST: {tok_status.expires_at_ist}")

    kite = LiveKiteService(s.kite_api_key, s.kite_api_secret, s.kite_access_token, max_retries=1)
    checks = [
        ("profile", lambda: kite.get_profile()),
        ("margins", lambda: kite.get_margins()),
        ("holdings", lambda: kite.get_holdings()),
        ("positions", lambda: kite.get_positions()),
        ("orders", lambda: kite.get_orders()),
        ("trades", lambda: kite.get_trades()),
        ("quote (NSE:RELIANCE)", lambda: kite.get_quote(["NSE:RELIANCE"])),
        ("historical (RELIANCE 5d)", lambda: kite.get_historical_data(738561, "2026-11-18 09:15:00", "2026-11-25 13:00:00", "day")),
    ]
    for name, fn in checks:
        try:
            res = fn()
            size = len(res) if isinstance(res, (list, dict)) else 1
            print(f"[PASS] {name} -> items={size}")
        except Exception as exc:
            print(f"[FAIL] {name} -> {exc}")


if __name__ == "__main__":
    main()
