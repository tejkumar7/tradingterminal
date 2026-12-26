# Indian Market Trading Research & Execution Workstation

A modular, risk-first Python trading research and execution workstation for the Indian stock market (NSE / NFO) running locally on macOS. Built with **Zerodha Kite Connect**, **Google Gemini**, **FastAPI**, **SQLite**, and **Streamlit**.

> [!IMPORTANT]
> **Reality & Compliance Notice**: No trading bot can guarantee profits. Gemini is restricted to structured news/event analysis and **never** places, modifies, or cancels orders. All orders must pass the deterministic Python `RiskEngine`. Before enabling live automation, verify SEBI's retail algorithmic trading registration/tagging requirements directly with Zerodha.

---

## Architecture Overview

- `app/` — Typed `Settings` (`pydantic-settings` + optional macOS Keychain lookup), structured JSON + append-only JSONL audit logging, and FastAPI backend (`app/main.py`).
- `core/` — Pydantic v2 domain models (`TradeSignal`, `RiskApprovalRecord`, `OrderRequest`, `OrderRecord`, `Position`, `PortfolioSnapshot`), IST market-hours/holiday utilities, and SHA-256 idempotency keys.
- `market_data/` — `KiteService` abstraction (`LiveKiteService` with rate-limiters & safe read retries + `MockKiteService`), `TickerStreamService`, `InstrumentMaster`, and `HistoricalDataService`.
- `news/` & `ai/` — RSS/filing ingestors, URL + semantic deduplicator, NSE symbol mapper, event scorer, and `GeminiService` (`google-genai` JSON-schema-constrained output + SQLite cache).
- `strategies/` — Pluggable strategies (`MomentumBreakoutStrategy`, `NewsCatalystStrategy`, `MeanReversionStrategy`, `EarningsPlayStrategy`, `IndexTrendStrategy`, `OptionsStrategy`) + `UniverseScreener`.
- `risk/` — Deterministic `RiskEngine`, `calculate_position_size`, `check_exposure_limits`, and `KillSwitchManager`.
- `execution/` — `OrderManager` supporting `PAPER`, `APPROVAL`, and `LIVE` modes with `SAFE_MODE` guard and `OrderReconciler`.
- `backtesting/` — Point-in-time `BacktestEngine`, Indian transaction cost model (brokerage, STT, exchange, SEBI, stamp duty, GST, slippage), and `run_walk_forward`.
- `dashboard/` — Local Streamlit workstation UI.

---

## macOS Setup Instructions

```bash
cd trading_bot
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python scripts/setup.py
```

### Launch Trading Terminal (`TRADING ENGINE`)
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser. Use `1`–`8` to switch workspaces, `T` for the theme picker, `b`/`s` for order tickets, `F` for funds, and `?` for all keyboard shortcuts.

### Run Unit Tests
```bash
pytest -v
```

---

## Risk Controls Implemented

1. **LLM Isolation**: `GeminiAnalysis` uses `ConfigDict(extra="forbid")` and contains zero executable order fields.
2. **Mandatory `RiskApprovalRecord`**: `OrderManager.submit_signal()` raises `RiskVetoError` unless a valid `approved=True` record is present.
3. **Global Kill Switch**: `KillSwitchManager.engage()` halts all new entries, cancels pending orders, and optionally closes open positions.
4. **`SAFE_MODE` Default**: `SAFE_MODE=true` blocks all `LIVE` order placement at both `OrderManager` and `scripts/run_live.py`.
5. **Deterministic Sizing**: `floor((equity * risk_pct) / abs(entry - stop))`, rounded to F&O `lot_size`, and capped by available margin and `max_single_stock_exposure_pct` (15% default).
6. **Concentration & Loss Caps**: Enforces `daily_max_loss_pct` (1.0%), `max_open_positions` (5), `max_sector_exposure_pct` (30%), and `max_strategy_exposure_pct` (40%).
7. **No Default Market Orders**: `OrderType.MARKET` is vetoed unless explicitly enabled.
8. **Idempotency Keys**: SHA-256 key on `strategy|symbol|side|timestamp|quantity` prevents duplicate submissions.
9. **Audit Trail**: Every decision, risk veto, order request, and fill is written to SQLite and append-only `logs/audit_events.jsonl`.

---

## First-Run Checklist

- [ ] Copy `.env.example` to `.env` and verify `TRADING_MODE=SEMI_AUTO` and `SAFE_MODE=false` (Auto Trading switch starts `OFF` until explicitly turned `ON`).
- [ ] Run `python scripts/setup.py` to initialize SQLite tables.
- [ ] Run `pytest -v` and confirm all unit tests pass with mocked Kite and Gemini services.
- [ ] Launch `uvicorn app.main:app --host 127.0.0.1 --port 8000` and verify watchlist, charts, pipeline, compliance checklist, and kill switch.

## Go-Live Checklist

- [ ] **Broker & SEBI Compliance**: Confirm Kite Connect app permissions, static IP / algo tagging, and SEBI retail algo compliance directly with Zerodha.
- [ ] **Validation & Live Ramp**: Run Strategy Lab walk-forward backtests, start with `AUTO TRADING: OFF` (`Open in Kite`), and ramp from minimum position size inside the backtested band.
- [ ] **Capital & Risk Caps**: Verify `TOTAL_CAPITAL`, `RISK_PER_TRADE_PCT` (0.25%–0.5%), `DAILY_MAX_LOSS_PCT` (1%), and `MAX_OPEN_POSITIONS` (3–5).
- [ ] **Secrets**: Store `KITE_API_KEY`, `KITE_API_SECRET`, `KITE_ACCESS_TOKEN`, and `GEMINI_API_KEY` in `.env` or macOS Keychain (`USE_MACOS_KEYCHAIN=true`).
- [ ] **Explicit Enablement**: Set `TRADING_MODE=APPROVAL` (recommended before `LIVE`) and `SAFE_MODE=false` only when ready.

## Regulatory notes

### Enforced by the Trading Engine
- **Own-account only:** Single-user local workstation; no credential sharing, multi-user mode, or third-party algo vendor connectors.
- **Static IP verification:** Checks live public IPv4 against `WHITELISTED_STATIC_IP` before enabling `AUTO TRADING`.
- **Daily manual login / 2FA:** Never automates Zerodha login or 2FA; tracks daily 6:00 AM IST token expiry.
- **Order rate cap:** Central `OrderRateQueue` enforces a hard cap (default `3` orders/sec, well under the `10` OPS retail threshold), queuing rather than bursting.
- **One-click kill switch:** Halts automated execution and logs an immutable audit event; includes a mock self-test action.
- **Broker-side stops & order identification:** Stores broker `order_id`, `tag`, `exchange_order_id`, and nullable `algo_id` (never faked).
- **Immutable audit trail:** Append-only JSONL logs with correlation IDs and IST timestamps, exportable to CSV/JSON.
- **Cash-market & F&O safety:** Delivery shorting (`CNC SELL` without holding) and naked option selling are blocked by `RiskEngine`; F&O strategies (`F1–F3`) are locked by default.

### Verify Directly with Zerodha / NSE / SEBI
- Confirm your static IPv4 is whitelisted in the Zerodha Kite Developer Console.
- Confirm your Kite Connect API subscription, algo registration/exchange approval requirements, and NSE/SEBI retail algorithmic trading circulars.
- Verify broker-side SL/SL-M orders in Kite orderbook and daily 15:10 IST MIS square-off behavior.
