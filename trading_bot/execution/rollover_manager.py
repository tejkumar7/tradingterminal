"""Rollover, expiry, F&O ban/MWPL, and freeze-quantity slicing manager."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple


DEFAULT_FREEZE_QUANTITIES: Dict[str, int] = {
    "NIFTY": 1800,
    "BANKNIFTY": 900,
    "FINNIFTY": 1800,
    "MIDCPNIFTY": 4200,
    "SENSEX": 1000,
}


class RolloverAndExpiryManager:
    """Handles F&O ban lists, MWPL thresholds, freeze-quantity slicing, and forced expiry exits."""

    def __init__(self, mwpl_block_pct: float = 80.0) -> None:
        self.mwpl_block_pct = mwpl_block_pct
        self._ban_list: Set[str] = set()
        self._mwpl: Dict[str, float] = {}

    def update_ban_list(self, banned_symbols: List[str], mwpl_map: Dict[str, float] | None = None) -> None:
        self._ban_list = {s.upper().strip() for s in banned_symbols}
        if mwpl_map:
            self._mwpl = {k.upper().strip(): float(v) for k, v in mwpl_map.items()}

    def check_entry_allowed(self, symbol: str) -> Tuple[bool, str]:
        sym = symbol.upper().strip()
        if sym in self._ban_list:
            return False, f"{sym} is in NSE F&O ban period"
        mwpl = self._mwpl.get(sym, 0.0)
        if mwpl >= self.mwpl_block_pct:
            return False, f"{sym} MWPL {mwpl:.1f}% >= {self.mwpl_block_pct:.1f}% threshold"
        return True, "OK"

    def slice_by_freeze_qty(self, underlying: str, total_qty: int) -> List[int]:
        """Slice large derivative orders into chunks <= exchange freeze quantity."""
        if total_qty <= 0:
            return []
        freeze = DEFAULT_FREEZE_QUANTITIES.get(underlying.upper().strip(), 1800)
        slices: List[int] = []
        rem = total_qty
        while rem > 0:
            chunk = min(rem, freeze)
            slices.append(chunk)
            rem -= chunk
        return slices

    def should_force_exit_expiry(self, days_to_expiry: int, is_physical_delivery: bool = False) -> Tuple[bool, str]:
        cutoff = 2 if is_physical_delivery else 1
        if days_to_expiry <= cutoff:
            return True, f"Forced exit/rollover: {days_to_expiry}d to expiry (cutoff <= {cutoff}d)"
        return False, "OK"
