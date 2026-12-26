"""Kite morning 2FA login flow, token expiry tracking, Keychain storage, and static-IP check."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional

import httpx

from core.utils import IST, now_ist


@dataclass(frozen=True)
class KiteTokenStatus:
    has_token: bool
    user_id: Optional[str]
    expires_at_ist: str
    is_expired: bool
    seconds_remaining: int


@dataclass(frozen=True)
class StaticIpStatus:
    detected_ip: Optional[str]
    whitelisted_ip: str
    is_matched: bool
    full_auto_allowed: bool
    reason: str


def compute_next_kite_expiry(reference: Optional[datetime] = None) -> datetime:
    """Kite Connect access tokens expire daily around 06:00 IST."""
    now = reference.astimezone(IST) if reference else now_ist()
    today_6am = datetime.combine(now.date(), time(6, 0), tzinfo=IST)
    if now < today_6am:
        return today_6am
    return today_6am + timedelta(days=1)


def get_token_status(
    access_token: str,
    user_id: Optional[str] = None,
    expires_at: Optional[datetime] = None,
    reference: Optional[datetime] = None,
) -> KiteTokenStatus:
    now = reference.astimezone(IST) if reference else now_ist()
    exp = expires_at or compute_next_kite_expiry(now)
    remaining = max(0, int((exp - now).total_seconds()))
    has_tok = bool(access_token and access_token.strip())
    return KiteTokenStatus(
        has_token=has_tok,
        user_id=user_id,
        expires_at_ist=exp.isoformat(),
        is_expired=(not has_tok) or (now >= exp),
        seconds_remaining=remaining if has_tok else 0,
    )


def save_keychain_secret(service: str, account: str, secret: str) -> bool:
    """Store or update a secret in macOS Keychain using `security` CLI."""
    try:
        res = subprocess.run(
            ["security", "add-generic-password", "-U", "-s", service, "-a", account, "-w", secret],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def detect_public_ip(timeout_seconds: float = 4.0) -> Optional[str]:
    """Detect machine's public IPv4 address using ipify."""
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get("https://api.ipify.org")
            if resp.status_code == 200:
                return resp.text.strip()
    except Exception:
        return None
    return None


def check_static_ip_status(
    whitelisted_ip: str,
    detected_ip: Optional[str] = None,
) -> StaticIpStatus:
    """Compare public IP against WHITELISTED_STATIC_IP; block FULL-AUTO on mismatch."""
    wl = whitelisted_ip.strip()
    pub = detected_ip if detected_ip is not None else detect_public_ip()
    if not wl:
        return StaticIpStatus(
            detected_ip=pub,
            whitelisted_ip="",
            is_matched=False,
            full_auto_allowed=False,
            reason="No WHITELISTED_STATIC_IP configured. SEMI-AUTO works; FULL-AUTO is locked.",
        )
    if not pub:
        return StaticIpStatus(
            detected_ip=None,
            whitelisted_ip=wl,
            is_matched=False,
            full_auto_allowed=False,
            reason="Unable to detect public IP. FULL-AUTO is locked (fail-closed).",
        )
    if pub != wl:
        return StaticIpStatus(
            detected_ip=pub,
            whitelisted_ip=wl,
            is_matched=False,
            full_auto_allowed=False,
            reason=f"Public IP {pub} does not match WHITELISTED_STATIC_IP {wl}. FULL-AUTO is locked.",
        )
    return StaticIpStatus(
        detected_ip=pub,
        whitelisted_ip=wl,
        is_matched=True,
        full_auto_allowed=True,
        reason="Static IP verified.",
    )
