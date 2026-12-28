# Project Context — `algo-quant-hub`

## 1. Mission
`algo-quant-hub` is a quantitative research, backtesting, and strategy-auditing workspace focused on Indian markets (NSE: NIFTY, BANKNIFTY, liquid equities/F&O). Every strategy must survive realistic Indian transaction costs, slippage, and strict anti-lookahead checks before moving toward ML/meta-labeling.

## 2. Hardware & Compute Environment
- **Local Machine:** ASUS VivoBook, Intel Core i7 (8th Gen), 16 GB DDR4 RAM, Windows.
- **Local Data Engine:** DuckDB + Apache Parquet (`SET memory_limit='4GB';` enforced on queries so RAM stays well within 16 GB alongside OS/IDE).
- **Phase 4 Heavy Compute:** Google Colab Free T4 GPU (used exclusively for ML/DL model training, hyperparameter sweeps, and heavy feature experiments exported from DuckDB/Parquet).

## 3. Operational Constraints
- **Language:** Hinglish (practical Hindi + standard English quant/engineering terms) for mentorship, explanations, and inline docs where helpful.
- **No Paid API Keys:** Zero dependency on paid market-data feeds or broker APIs. Use local Parquet stores and free public data sources (e.g., `yfinance`, public NSE archives).
- **No Full File Rewrites on Debug:** During debugging or bug fixes, apply surgical, minimal diffs only—preserve working logic and existing comments.
- **Path Discipline:** Scripts inside `backtests/` should resolve data files relative to the repo root (`Path(__file__).resolve().parent.parent`) so they run reliably from any working directory.

## 4. Current Repository Structure & Baseline
- `test_algo.py` — Downloads 1Y NIFTY 1H OHLCV (`^NSEI`) via `yfinance`, flattens columns, saves `nifty_test.parquet`, and runs a DuckDB 4 GB memory-limited verification scan.
- `nifty_test.parquet` — 1,708 hourly NIFTY candles (`2025-12-26` to `2026-12-24`, `Asia/Kolkata`).
- `test_strategy.py` — Baseline NIFTY 1H EMA (9/21) long-only crossover (`shift(1)` anti-lookahead, ₹1,00,000 capital):
  - **Trades:** 37
  - **Gross Return:** +0.46% (₹1,00,456.45)
  - **Buy & Hold Return:** -3.17%
  - **Gross Max Drawdown:** -8.88%
- `backtests/` — Production-grade backtest audits and strategy validation scripts (starting with `backtests/ema_cost_audit.py`).
