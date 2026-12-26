"""NSE/BSE instrument master lookup with Kite instrument sync."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.models import Instrument


DEFAULT_NSE_UNIVERSE: List[Instrument] = [
    Instrument(instrument_token=3693569, tradingsymbol="GOLDBEES", name="Nippon India ETF Gold BeES", sector="COMMODITY_ETF", isin="INF204KB17I5"),
    Instrument(instrument_token=2068481, tradingsymbol="SILVERBEES", name="Nippon India Silver ETF", sector="COMMODITY_ETF", isin="INF204KC1402"),
    Instrument(instrument_token=895745, tradingsymbol="TATASTEEL", name="Tata Steel", sector="METALS", isin="INE081A01020"),
    Instrument(instrument_token=415745, tradingsymbol="IOC", name="Indian Oil Corp", sector="ENERGY", isin="INE242A01010"),
    Instrument(instrument_token=2730497, tradingsymbol="PNB", name="Punjab National Bank", sector="BANKING", isin="INE160A01022"),
    Instrument(instrument_token=1195009, tradingsymbol="BANKBARODA", name="Bank of Baroda", sector="BANKING", isin="INE028A01039"),
    Instrument(instrument_token=2763265, tradingsymbol="CANBK", name="Canara Bank", sector="BANKING", isin="INE476A01022"),
    Instrument(instrument_token=1207553, tradingsymbol="GAIL", name="GAIL (India)", sector="ENERGY", isin="INE129A01019"),
    Instrument(instrument_token=758529, tradingsymbol="SAIL", name="Steel Authority of India", sector="METALS", isin="INE114A01011"),
    Instrument(instrument_token=98049, tradingsymbol="BEL", name="Bharat Electronics", sector="DEFENCE", isin="INE263A01024"),
    Instrument(instrument_token=112129, tradingsymbol="BHEL", name="Bharat Heavy Electricals", sector="CAPITAL_GOODS", isin="INE257A01026"),
    Instrument(instrument_token=519425, tradingsymbol="IRFC", name="Indian Railway Finance Corp", sector="FINANCIALS", isin="INE053F01010"),
    Instrument(instrument_token=4454401, tradingsymbol="NHPC", name="NHPC Limited", sector="POWER", isin="INE848E01016"),
    Instrument(instrument_token=4834049, tradingsymbol="SJVN", name="SJVN Limited", sector="POWER", isin="INE002L01015"),
    Instrument(instrument_token=3834113, tradingsymbol="POWERGRID", name="Power Grid Corp", sector="POWER", isin="INE752E01010"),
    Instrument(instrument_token=2977281, tradingsymbol="NTPC", name="NTPC Limited", sector="POWER", isin="INE733E01010"),
    Instrument(instrument_token=5215745, tradingsymbol="COALINDIA", name="Coal India", sector="METALS", isin="INE522F01014"),
    Instrument(instrument_token=633601, tradingsymbol="ONGC", name="Oil & Natural Gas Corp", sector="ENERGY", isin="INE213A01029"),
    Instrument(instrument_token=424961, tradingsymbol="ITC", name="ITC Limited", sector="FMCG", isin="INE154A01025"),
    Instrument(instrument_token=969473, tradingsymbol="WIPRO", name="Wipro Limited", sector="IT", isin="INE075A01022"),
    Instrument(instrument_token=779521, tradingsymbol="SBIN", name="State Bank of India", sector="BANKING", isin="INE062A01020"),
    Instrument(instrument_token=738561, tradingsymbol="RELIANCE", name="Reliance Industries", sector="ENERGY", isin="INE002A01018"),
    Instrument(instrument_token=408065, tradingsymbol="INFY", name="Infosys", sector="IT", isin="INE009A01021"),
    Instrument(instrument_token=2953217, tradingsymbol="TCS", name="Tata Consultancy Services", sector="IT", isin="INE467B01029"),
    Instrument(instrument_token=341249, tradingsymbol="HDFCBANK", name="HDFC Bank", sector="BANKING", isin="INE040A01034"),
    Instrument(instrument_token=1270529, tradingsymbol="ICICIBANK", name="ICICI Bank", sector="BANKING", isin="INE090A01021"),
    Instrument(instrument_token=1510401, tradingsymbol="AXISBANK", name="Axis Bank", sector="BANKING", isin="INE238A01034"),
    Instrument(instrument_token=2752769, tradingsymbol="UNIONBANK", name="Union Bank of India", sector="BANKING"),
    Instrument(instrument_token=2863105, tradingsymbol="IDFCFIRSTB", name="IDFC First Bank", sector="BANKING"),
    Instrument(instrument_token=261889, tradingsymbol="FEDERALBNK", name="Federal Bank", sector="BANKING"),
    Instrument(instrument_token=54273, tradingsymbol="ASHOKLEY", name="Ashok Leyland", sector="AUTO"),
    Instrument(instrument_token=1076225, tradingsymbol="MOTHERSON", name="Samvardhana Motherson", sector="AUTO"),
    Instrument(instrument_token=877057, tradingsymbol="TATAPOWER", name="Tata Power", sector="POWER"),
    Instrument(instrument_token=160769, tradingsymbol="CESC", name="CESC Limited", sector="POWER"),
    Instrument(instrument_token=3924993, tradingsymbol="NMDC", name="NMDC Limited", sector="METALS"),
    Instrument(instrument_token=784129, tradingsymbol="VEDL", name="Vedanta Limited", sector="METALS"),
    Instrument(instrument_token=364545, tradingsymbol="HINDZINC", name="Hindustan Zinc", sector="METALS"),
    Instrument(instrument_token=1629185, tradingsymbol="NATIONALUM", name="NALCO", sector="METALS"),
    Instrument(instrument_token=1304833, tradingsymbol="ETERNAL", name="Eternal (Zomato)", sector="CONSUMER_TECH"),
    Instrument(instrument_token=3076609, tradingsymbol="SUZLON", name="Suzlon Energy", sector="POWER"),
    Instrument(instrument_token=3050241, tradingsymbol="YESBANK", name="Yes Bank", sector="BANKING"),
    Instrument(instrument_token=3677697, tradingsymbol="IDEA", name="Vodafone Idea", sector="TELECOM"),
    Instrument(instrument_token=4644609, tradingsymbol="JIOFIN", name="Jio Financial Services", sector="FINANCIALS"),
    Instrument(instrument_token=3484417, tradingsymbol="IRCTC", name="IRCTC", sector="RAILWAYS"),
    Instrument(instrument_token=2445313, tradingsymbol="RVNL", name="Rail Vikas Nigam", sector="RAILWAYS"),
    Instrument(instrument_token=130305, tradingsymbol="MAZDOCK", name="Mazagon Dock Shipbuilders", sector="DEFENCE"),
    Instrument(instrument_token=5506049, tradingsymbol="COCHINSHIP", name="Cochin Shipyard", sector="DEFENCE"),
    Instrument(instrument_token=5331201, tradingsymbol="HUDCO", name="HUDCO", sector="FINANCIALS"),
    Instrument(instrument_token=8042241, tradingsymbol="NBCC", name="NBCC (India)", sector="INFRA"),
    Instrument(instrument_token=5186817, tradingsymbol="IREDA", name="IREDA", sector="FINANCIALS"),
    Instrument(instrument_token=3660545, tradingsymbol="PFC", name="Power Finance Corp", sector="FINANCIALS"),
    Instrument(instrument_token=3930881, tradingsymbol="RECLTD", name="REC Limited", sector="FINANCIALS"),
    Instrument(instrument_token=589569, tradingsymbol="HAL", name="Hindustan Aeronautics", sector="DEFENCE"),
    Instrument(instrument_token=4451329, tradingsymbol="ADANIPOWER", name="Adani Power", sector="POWER"),
    Instrument(instrument_token=6401, tradingsymbol="ADANIENT", name="Adani Enterprises", sector="CONGLOMERATE"),
    Instrument(instrument_token=884737, tradingsymbol="TMPV", name="Tata Motors PV", sector="AUTO"),
    Instrument(instrument_token=3001089, tradingsymbol="JSWSTEEL", name="JSW Steel", sector="METALS"),
    Instrument(instrument_token=348929, tradingsymbol="HINDALCO", name="Hindalco Industries", sector="METALS"),
    Instrument(instrument_token=134657, tradingsymbol="BPCL", name="Bharat Petroleum", sector="ENERGY"),
    Instrument(instrument_token=975873, tradingsymbol="ZEEL", name="Zee Entertainment", sector="MEDIA"),
    Instrument(instrument_token=579329, tradingsymbol="BANDHANBNK", name="Bandhan Bank", sector="BANKING"),
    Instrument(instrument_token=4708097, tradingsymbol="RBLBANK", name="RBL Bank", sector="BANKING"),
    Instrument(instrument_token=3898369, tradingsymbol="UJJIVANSFB", name="Ujjivan Small Finance Bank", sector="BANKING"),
    Instrument(instrument_token=233729, tradingsymbol="EQUITASBNK", name="Equitas Small Finance Bank", sector="BANKING"),
    Instrument(instrument_token=173057, tradingsymbol="EXIDEIND", name="Exide Industries", sector="AUTO"),
    Instrument(instrument_token=108033, tradingsymbol="BHARATFORG", name="Bharat Forge", sector="AUTO"),
    Instrument(instrument_token=584449, tradingsymbol="MRPL", name="MRPL", sector="ENERGY"),
    Instrument(instrument_token=524545, tradingsymbol="CHENNPETRO", name="Chennai Petroleum", sector="ENERGY"),
    Instrument(instrument_token=1256193, tradingsymbol="ENGINERSIN", name="Engineers India", sector="CAPITAL_GOODS"),
    Instrument(instrument_token=2479361, tradingsymbol="TRIDENT", name="Trident Limited", sector="TEXTILES"),
    Instrument(instrument_token=2880769, tradingsymbol="WELSPUNLIV", name="Welspun Living", sector="TEXTILES"),
    Instrument(instrument_token=3078657, tradingsymbol="RENUKA", name="Shree Renuka Sugars", sector="SUGAR"),
    Instrument(instrument_token=2493697, tradingsymbol="PARADEEP", name="Paradeep Phosphates", sector="CHEMICALS"),
    Instrument(instrument_token=258049, tradingsymbol="FACT", name="FACT", sector="CHEMICALS"),
    Instrument(instrument_token=733697, tradingsymbol="RCF", name="Rashtriya Chemicals", sector="CHEMICALS"),
    Instrument(instrument_token=319233, tradingsymbol="GSFC", name="Gujarat State Fertilizers", sector="CHEMICALS"),
    Instrument(instrument_token=428801, tradingsymbol="ITI", name="ITI Limited", sector="TELECOM"),
    Instrument(instrument_token=587265, tradingsymbol="MTNL", name="MTNL", sector="TELECOM"),
    Instrument(instrument_token=2707457, tradingsymbol="NIFTYBEES", name="Nippon Nifty 50 BeES", sector="ETF"),
    Instrument(instrument_token=2928385, tradingsymbol="BANKBEES", name="Nippon Bank BeES", sector="ETF"),
    Instrument(instrument_token=2800385, tradingsymbol="JUNIORBEES", name="Nippon Junior BeES", sector="ETF"),
    Instrument(instrument_token=4885505, tradingsymbol="ITBEES", name="Nippon Nifty IT ETF", sector="ETF"),
    Instrument(instrument_token=3848193, tradingsymbol="PSUBNKBEES", name="Nippon PSU Bank BeES", sector="ETF"),
    Instrument(instrument_token=595969, tradingsymbol="CPSEETF", name="CPSE ETF", sector="ETF"),
    Instrument(instrument_token=256265, tradingsymbol="NIFTY 50", segment="INDICES", name="NIFTY 50 Index", sector="INDEX", instrument_type="INDEX"),
    Instrument(instrument_token=260105, tradingsymbol="NIFTY BANK", segment="INDICES", name="NIFTY BANK Index", sector="INDEX", instrument_type="INDEX"),
]


def _hydrate_500_universe() -> None:
    data_path = Path(__file__).with_name("nse_500_data.json")
    if not data_path.exists():
        return
    existing_syms = {i.tradingsymbol.upper() for i in DEFAULT_NSE_UNIVERSE}
    try:
        rows = json.loads(data_path.read_text(encoding="utf-8"))
        for r in rows:
            sym = str(r.get("tradingsymbol", "")).upper()
            if sym and sym not in existing_syms:
                DEFAULT_NSE_UNIVERSE.append(
                    Instrument(
                        instrument_token=int(r["instrument_token"]),
                        tradingsymbol=sym,
                        name=str(r.get("name", sym)),
                        sector=str(r.get("sector", "NSE_EQ")),
                    )
                )
                existing_syms.add(sym)
    except Exception:
        pass


_hydrate_500_universe()


class InstrumentMaster:
    """In-memory index of tradable NSE/BSE instruments."""

    def __init__(self, instruments: Optional[List[Instrument]] = None) -> None:
        items = instruments if instruments is not None else DEFAULT_NSE_UNIVERSE
        self._by_symbol: Dict[str, Instrument] = {i.tradingsymbol.upper(): i for i in items}
        self._by_token: Dict[int, Instrument] = {i.instrument_token: i for i in items}

    def sync_from_kite_rows(
        self,
        rows: List[Dict[str, Any]],
        exchange_filter: tuple[str, ...] = ("NSE", "BSE", "MCX"),
    ) -> int:
        """Ingest raw rows from KiteConnect.instruments() for NSE/BSE equities and MCX commodities."""
        count = 0
        for r in rows:
            exch = str(r.get("exchange", "")).upper()
            if exch not in exchange_filter:
                continue
            itype = str(r.get("instrument_type", "EQ")).upper()
            allowed_types = ("EQ", "INDEX") if exch in ("NSE", "BSE") else ("FUT",)
            if itype not in allowed_types:
                continue
            inst = Instrument(
                instrument_token=int(r["instrument_token"]),
                tradingsymbol=str(r["tradingsymbol"]).upper(),
                exchange=exch,
                segment=str(r.get("segment", exch)),
                name=str(r.get("name", "")),
                lot_size=int(r.get("lot_size", 1) or 1),
                tick_size=float(r.get("tick_size", 0.05) or 0.05),
                instrument_type=itype,
            )
            self.add_instrument(inst)
            count += 1
        return count

    def list_by_exchange(self, exchange: str) -> List[Instrument]:
        ex = exchange.upper()
        return [i for i in self._by_symbol.values() if i.exchange.upper() == ex]

    def get_by_symbol(self, symbol: str) -> Optional[Instrument]:
        return self._by_symbol.get(symbol.upper())

    def get_by_token(self, token: int) -> Optional[Instrument]:
        return self._by_token.get(token)

    def list_all(self) -> List[Instrument]:
        return list(self._by_symbol.values())

    def add_instrument(self, instrument: Instrument) -> None:
        self._by_symbol[instrument.tradingsymbol.upper()] = instrument
        self._by_token[instrument.instrument_token] = instrument
