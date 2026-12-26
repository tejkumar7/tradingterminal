"""Editable company-to-NSE-symbol mapper."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Pattern


@dataclass(frozen=True)
class SymbolMappingEntry:
    nse_symbol: str
    company_name: str
    aliases: List[str] = field(default_factory=list)
    bse_code: str = ""
    isin: str = ""
    sector: str = "UNKNOWN"
    liquidity_tier: str = "LARGE_CAP"


DEFAULT_MAPPINGS: List[SymbolMappingEntry] = [
    SymbolMappingEntry("RELIANCE", "Reliance Industries", ["reliance", "ril", "jio"], "500325", "INE002A01018", "ENERGY"),
    SymbolMappingEntry("TCS", "Tata Consultancy Services", ["tcs", "tata consultancy"], "532540", "INE467B01029", "IT"),
    SymbolMappingEntry("HDFCBANK", "HDFC Bank", ["hdfc bank", "hdfcbank"], "500180", "INE040A01034", "BANKING"),
    SymbolMappingEntry("ICICIBANK", "ICICI Bank", ["icici bank", "icicibank", "icici"], "532174", "INE090A01021", "BANKING"),
    SymbolMappingEntry("INFY", "Infosys", ["infosys", "infy"], "500209", "INE009A01021", "IT"),
    SymbolMappingEntry("SBIN", "State Bank of India", ["sbi", "state bank"], "500112", "INE062A01020", "BANKING"),
    SymbolMappingEntry("BHARTIARTL", "Bharti Airtel", ["airtel", "bharti airtel"], "532454", "INE397D01024", "TELECOM"),
    SymbolMappingEntry("ITC", "ITC Limited", ["itc", "itc hotels"], "500875", "INE154A01025", "FMCG"),
    SymbolMappingEntry("LT", "Larsen & Toubro", ["larsen", "l&t", "larsen & toubro"], "500510", "INE018A01030", "INFRA"),
    SymbolMappingEntry("AXISBANK", "Axis Bank", ["axis bank", "axisbank"], "532215", "INE238A01034", "BANKING"),
    SymbolMappingEntry("KOTAKBANK", "Kotak Mahindra Bank", ["kotak", "kotak bank", "kotak mahindra"], sector="BANKING"),
    SymbolMappingEntry("INDUSINDBK", "IndusInd Bank", ["indusind", "indusind bank"], sector="BANKING"),
    SymbolMappingEntry("BANKBARODA", "Bank of Baroda", ["bank of baroda", "bob"], sector="BANKING"),
    SymbolMappingEntry("PNB", "Punjab National Bank", ["punjab national bank", "pnb"], sector="BANKING"),
    SymbolMappingEntry("CANBK", "Canara Bank", ["canara bank"], sector="BANKING"),
    SymbolMappingEntry("BAJFINANCE", "Bajaj Finance", ["bajaj finance"], sector="FINANCE"),
    SymbolMappingEntry("BAJAJFINSV", "Bajaj Finserv", ["bajaj finserv"], sector="FINANCE"),
    SymbolMappingEntry("JIOFIN", "Jio Financial Services", ["jio financial", "jiofin"], sector="FINANCE"),
    SymbolMappingEntry("WIPRO", "Wipro", ["wipro"], sector="IT"),
    SymbolMappingEntry("HCLTECH", "HCL Technologies", ["hcl tech", "hcltech", "hcl technologies"], sector="IT"),
    SymbolMappingEntry("TECHM", "Tech Mahindra", ["tech mahindra", "techm"], sector="IT"),
    SymbolMappingEntry("PERSISTENT", "Persistent Systems", ["persistent systems"], sector="IT"),
    SymbolMappingEntry("COFORGE", "Coforge", ["coforge"], sector="IT"),
    SymbolMappingEntry("TATAMOTORS", "Tata Motors", ["tata motors"], sector="AUTO"),
    SymbolMappingEntry("MARUTI", "Maruti Suzuki", ["maruti", "maruti suzuki"], sector="AUTO"),
    SymbolMappingEntry("M&M", "Mahindra & Mahindra", ["mahindra & mahindra", "mahindra"], sector="AUTO"),
    SymbolMappingEntry("BAJAJ-AUTO", "Bajaj Auto", ["bajaj auto"], sector="AUTO"),
    SymbolMappingEntry("HEROMOTOCO", "Hero MotoCorp", ["hero motocorp"], sector="AUTO"),
    SymbolMappingEntry("EICHERMOT", "Eicher Motors", ["eicher motors", "royal enfield"], sector="AUTO"),
    SymbolMappingEntry("HYUNDAI", "Hyundai Motor India", ["hyundai india", "hyundai motor"], sector="AUTO"),
    SymbolMappingEntry("TATASTEEL", "Tata Steel", ["tata steel"], sector="METALS"),
    SymbolMappingEntry("JSWSTEEL", "JSW Steel", ["jsw steel"], sector="METALS"),
    SymbolMappingEntry("HINDALCO", "Hindalco Industries", ["hindalco"], sector="METALS"),
    SymbolMappingEntry("VEDL", "Vedanta", ["vedanta"], sector="METALS"),
    SymbolMappingEntry("TATAPOWER", "Tata Power", ["tata power"], sector="POWER"),
    SymbolMappingEntry("NTPC", "NTPC", ["ntpc"], sector="POWER"),
    SymbolMappingEntry("POWERGRID", "Power Grid Corp", ["power grid", "powergrid"], sector="POWER"),
    SymbolMappingEntry("ADANIENT", "Adani Enterprises", ["adani enterprises"], sector="CONGLOMERATE"),
    SymbolMappingEntry("ADANIPORTS", "Adani Ports", ["adani ports"], sector="INFRA"),
    SymbolMappingEntry("ADANIPOWER", "Adani Power", ["adani power"], sector="POWER"),
    SymbolMappingEntry("ONGC", "Oil and Natural Gas Corp", ["ongc"], sector="ENERGY"),
    SymbolMappingEntry("BPCL", "Bharat Petroleum", ["bpcl", "bharat petroleum"], sector="ENERGY"),
    SymbolMappingEntry("IOC", "Indian Oil Corp", ["indian oil", "iocl"], sector="ENERGY"),
    SymbolMappingEntry("GAIL", "GAIL India", ["gail"], sector="ENERGY"),
    SymbolMappingEntry("COALINDIA", "Coal India", ["coal india"], sector="ENERGY"),
    SymbolMappingEntry("SUNPHARMA", "Sun Pharmaceutical", ["sun pharma", "sun pharmaceutical"], sector="PHARMA"),
    SymbolMappingEntry("DRREDDY", "Dr. Reddy's Laboratories", ["dr reddy", "dr. reddy"], sector="PHARMA"),
    SymbolMappingEntry("CIPLA", "Cipla", ["cipla"], sector="PHARMA"),
    SymbolMappingEntry("HINDUNILVR", "Hindustan Unilever", ["hindustan unilever", "hul"], sector="FMCG"),
    SymbolMappingEntry("NESTLEIND", "Nestle India", ["nestle india"], sector="FMCG"),
    SymbolMappingEntry("BRITANNIA", "Britannia Industries", ["britannia"], sector="FMCG"),
    SymbolMappingEntry("TITAN", "Titan Company", ["titan"], sector="CONSUMER"),
    SymbolMappingEntry("TRENT", "Trent", ["trent", "zudio"], sector="CONSUMER"),
    SymbolMappingEntry("DMART", "Avenue Supermarts", ["dmart", "avenue supermarts"], sector="CONSUMER"),
    SymbolMappingEntry("ASIANPAINT", "Asian Paints", ["asian paints"], sector="CONSUMER"),
    SymbolMappingEntry("ULTRACEMCO", "UltraTech Cement", ["ultratech", "ultratech cement"], sector="INFRA"),
    SymbolMappingEntry("GRASIM", "Grasim Industries", ["grasim"], sector="INFRA"),
    SymbolMappingEntry("DLF", "DLF", ["dlf"], sector="REALTY"),
    SymbolMappingEntry("HAL", "Hindustan Aeronautics", ["hindustan aeronautics", "hal"], sector="DEFENCE"),
    SymbolMappingEntry("BEL", "Bharat Electronics", ["bharat electronics"], sector="DEFENCE"),
    SymbolMappingEntry("INDIGO", "InterGlobe Aviation", ["indigo", "interglobe aviation"], sector="AVIATION"),
    SymbolMappingEntry("IRCTC", "IRCTC", ["irctc"], sector="TRAVEL"),
    SymbolMappingEntry("RVNL", "Rail Vikas Nigam", ["rvnl", "rail vikas"], sector="INFRA"),
    SymbolMappingEntry("SUZLON", "Suzlon Energy", ["suzlon"], sector="POWER"),
    SymbolMappingEntry("DIXON", "Dixon Technologies", ["dixon", "dixon technologies"], sector="TECH"),
    SymbolMappingEntry("POLYCAB", "Polycab India", ["polycab"], sector="INFRA"),
    SymbolMappingEntry("ETERNAL", "Eternal (Zomato)", ["zomato", "eternal", "blinkit"], sector="TECH"),
    SymbolMappingEntry("SWIGGY", "Swiggy", ["swiggy"], sector="TECH"),
    SymbolMappingEntry("PAYTM", "One 97 Communications", ["paytm", "one 97"], sector="TECH"),
    SymbolMappingEntry("NYKAA", "FSN E-Commerce", ["nykaa"], sector="CONSUMER"),
    SymbolMappingEntry("POLICYBZR", "PB Fintech", ["policybazaar", "pb fintech"], sector="FINANCE"),
    SymbolMappingEntry("OYO", "Oravel Stays (OYO Hotels)", ["oyo", "oyo hotels", "oyo rooms", "oravel", "oravel stays"], sector="HOSPITALITY"),
]


class SymbolMapper:
    """Maps news text to tracked NSE symbols using word-boundary matching."""

    def __init__(self, entries: List[SymbolMappingEntry] | None = None) -> None:
        self._entries = list(entries) if entries is not None else list(DEFAULT_MAPPINGS)
        self._by_symbol: Dict[str, SymbolMappingEntry] = {}
        self._patterns: Dict[str, List[Pattern[str]]] = {}
        for entry in self._entries:
            self._register_entry(entry)

    def _register_entry(self, entry: SymbolMappingEntry) -> None:
        sym = entry.nse_symbol.upper()
        self._by_symbol[sym] = entry
        terms = [entry.nse_symbol, entry.company_name, *entry.aliases]
        compiled: List[Pattern[str]] = []
        for term in terms:
            cleaned = term.strip()
            if len(cleaned) < 2:
                continue
            compiled.append(re.compile(r"(?<!\w)" + re.escape(cleaned) + r"(?!\w)", re.IGNORECASE))
        self._patterns[sym] = compiled

    def extend_from_instruments(self, rows: Iterable[dict]) -> int:
        """Register additional NSE equity symbols/names from Kite instrument master."""
        added = 0
        for row in rows:
            seg = str(row.get("segment", "")).upper()
            exch = str(row.get("exchange", "")).upper()
            if exch != "NSE" and seg != "NSE":
                continue
            sym = str(row.get("tradingsymbol", "")).strip().upper()
            name = str(row.get("name", "")).strip()
            if not sym or len(sym) < 3 or "-" in sym or sym in self._by_symbol:
                continue
            aliases = [name] if name and len(name) >= 4 else []
            entry = SymbolMappingEntry(
                nse_symbol=sym,
                company_name=name or sym,
                aliases=aliases,
                sector="EQUITY",
            )
            self._entries.append(entry)
            self._register_entry(entry)
            added += 1
        return added

    def map_text(self, text: str) -> List[str]:
        matched: List[str] = []
        for entry in self._entries:
            sym = entry.nse_symbol.upper()
            if any(pat.search(text) for pat in self._patterns.get(sym, ())):
                if sym not in matched:
                    matched.append(sym)
        return matched

    def get_sector(self, symbol: str) -> str:
        entry = self._by_symbol.get(symbol.upper())
        return entry.sector if entry else "UNKNOWN"
