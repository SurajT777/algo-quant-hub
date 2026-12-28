# Project Tasks — `algo-quant-hub`

## Phase 1: Local Foundation & Cost Reality Check
- [x] Setup DuckDB + Parquet ingestion pipeline with 4 GB memory cap (`test_algo.py`, `nifty_test.parquet`)
- [x] Build baseline NIFTY 1H EMA (9/21) crossover with `shift(1)` anti-lookahead (`test_strategy.py` — 37 trades, +0.46% gross, -8.88% max DD)
- [x] Document environment, roadmap, and mentor guardrails (`CONTEXT.md`, `TASKS.md`, `docs/MENTOR_RULES.md`)
- [x] Audit baseline EMA strategy against realistic Indian F&O / Equity statutory costs & slippage (`backtests/ema_cost_audit.py`)
- [x] Goldfish-reviewed EMA(9/21)+ADX>25 gate (-2.09% net, 17 trades) and flagged gross-edge collapse before Phase 2 pivot.

## Phase 2: Strategy Robustness & Risk Engineering
- [x] Add trade-level diagnostics (`trade_count`, `win_rate`, `avg_win_bps`, `avg_loss_bps`, `expectancy_net_bps` in `backtests/ema_cost_audit.py`)
- [x] Audit 5m ORB Stats v4 + Apex V70 components on NIFTY (`backtests/orb_v4_nifty_audit.py`), Nifty500 50:25:25 Top-6 (`backtests/multicap_top6_audit.py`), and unbiased 12-stock NIFTY 50 basket (`backtests/nifty50_basket_audit.py` — proved raw 5m ORB is -136.99R / -12.67R net across 323-436 trades)
- [x] Audit Option A (5m Failed-ORB Fade & ORB Pullback-Retest) on NIFTY + 12 NIFTY 50 stocks (`backtests/orb_retest_fade_audit.py` — -99.25R to -258.12R net; tight 5m SL + 0.10% cost kills expectancy)
- [x] Pivot to Option B: 5-year Daily Swing & Momentum across 12 NIFTY 50 leaders (`backtests/swing_momentum_5y_audit.py` — Monthly Top-4 Mom+EMA200 achieved +62.24% / +12.23% CAGR, -12.12% Max DD, +270.6 bps/trade net of 28.2 bps CNC cost)
- [x] Scale Monthly Momentum Rotation across NIFTY 100 Parquet store (`backtests/nifty100_momentum_5y.py` — Top-8 + 6.5% LiqETF: +163.49% / +25.98% CAGR, -14.85% Max DD, Sharpe 1.35, +367.3 bps/trade net of 28.2 bps CNC cost)
- [x] Eliminate survivorship bias & add Phase 3 realism (`backtests/phase3_stcg_live_signals.py` — Post-20% STCG +148.22% / +24.20% CAGR; Drop-Top-10 Stress +91.74% / +16.79% CAGR vs NIFTY +9.64%; generated `backtests/live_signal_sheet.csv`)
- [x] Initialize Top-8 paper-trade tracker (`backtests/paper_tracker.py`, `backtests/paper_ledger.csv`) & fix Sector Rotation Wyckoff Pine v6 script (`pinescript/india_sector_rotation_wyckoff_v6.pine`)
- [x] Audit NSE Calendar Month-End + Two-Stage Leading Sector Rotation (`backtests/sector_calendar_rotation_audit.py` — Post-20% STCG +162.31% / +25.85% CAGR, Sharpe 1.37, OOS +14.95%)
- [x] Run brutal stress audit (`backtests/brutal_stress_audit.py` — survives 50-80 bps slippage & t+2 delay on NIFTY 100, fails OOS on NIFTY 50-only at -2.30%)
- [x] Run 8-index brutal audit (`backtests/multi_index_brutal_audit.py` — NIFTY INDIA FPI 150 leads on Calmar 2.37 / Sharpe 1.70 / -14.70% MaxDD / +34.88% CAGR; NIFTY500 50:25:25 +31.91% / -22.84% DD; NIFTY TOTAL MARKET +39.27% / -23.15% DD)
- [x] Upgrade `backtests/live_signal_sheet.csv` & `backtests/paper_ledger.csv` to Leading Sector + Max 2/Sector Top-8
- [x] Phase 4 (Google Colab Free T4): Export DuckDB feature dataset (`colab/export_features_n100.py` -> `colab/n100_features_v1.parquet`: 2,856 rows, 49 months, 98 symbols) & build Purged Walk-Forward T4 notebook (`colab/phase4_meta_label_t4.ipynb`)
- [x] Run `colab/phase4_meta_label_t4.ipynb` on Google Colab Free T4 GPU (31 OOS months: ML-Gated +32.14% CAGR / 1.43 Sharpe / -14.89% DD vs Rule-Only +19.80% / 1.29 / -9.98% DD; ML-Ranked WORSE at +18.77% / 0.94)
- [x] Verify ML-Gated under fixed 12.5% max slot cap + threshold sensitivity (`0.46-0.52`) + extend Phase 4 to `NIFTY INDIA FPI 150` (`colab/export_features_n100.py --universe fpi150` -> `colab/fpi150_features_v1.parquet`: 4,300 rows, 49 months, 148 symbols; updated `colab/phase4_meta_label_t4.ipynb`)
- [x] Run `colab/phase4_meta_label_t4.ipynb` on Colab T4 with `fpi150_features_v1.parquet` (Brutal Verdict: FPI 150 OOS ROC-AUC = 0.5067 coin-flip; ML-Gated drops to 18.77% / 1.07 Sharpe / -14.57% DD; `Rule-Only Leading Sector Top-8` wins stability at 21.68% OOS CAGR, -9.07% MaxDD, 1.45 Sharpe)
- [x] Productionize `NIFTY INDIA FPI 150` Rule-Only (Calendar Month-End + Leading Sector + Max 2/Sector, ₹2,00,000 paper capital, real whole-share qty, >= 252d age filter) in `backtests/paper_tracker.py`, `backtests/paper_ledger.csv` & `backtests/live_signal_sheet.csv`
- [x] Add live `--rebalance` engine (`trade_history.csv`) & local Web UI dashboard (`dashboard/app.py`, `dashboard/index.html` at `http://127.0.0.1:8501/`)
- [x] Implement risk-based position sizing & circuit breaker audit (`backtests/fpi150_risk_montecarlo_audit.py` — Equal-Weight 2.37 Calmar vs Inverse-Vol 2.27 Calmar vs -10% DD Breaker 1.78 Sharpe)
- [x] Perform walk-forward / out-of-sample split validation across 12 NIFTY 50, NIFTY 100, and 8 NSE Indices (`nifty50_basket_audit.py`, `sector_calendar_rotation_audit.py`, `multi_index_brutal_audit.py`)

## Phase 3: Multi-Instrument Parquet Store & Execution Modeling
- [x] Expand local DuckDB/Parquet store across 720 NIFTY Total Market stocks + NIFTY 50/100/FPI 150 (`nifty_total_market_5y.parquet`)
- [x] Model whole-share NSE CNC execution, 50-80 bps slippage stress, t+2 delay, and 20% STCG tax (`brutal_stress_audit.py`, `paper_tracker.py`)
- [x] Run 2,000-path 3-month block-bootstrap Monte Carlo intervals (`backtests/fpi150_risk_montecarlo_audit.py` — Equal-Weight 98.4% beat-NIFTY prob, 95% tail MaxDD -21.4%; Inverse-Vol 99.0%, 95% tail MaxDD -18.9%)

## Phase 4: ML / Alpha Filtering (Google Colab Free T4) & Live Paper Tracking
- [x] Export DuckDB-computed feature tables (`colab/n100_features_v1.parquet`, `colab/fpi150_features_v1.parquet`) for Colab Free T4 upload
- [x] Train & evaluate meta-labeling / regime classifier with strict Purged Walk-Forward CV on Colab T4 (`colab/phase4_meta_label_t4.ipynb` — rejected ML on FPI 150 at 0.5067 AUC; retained Rule-Only Leading Sector Top-8)
- [ ] Track live 31 Dec 2026 + Jan–Feb 2027 Month-End paper rebalances via UI (`http://127.0.0.1:8501/`) before committing real capital
