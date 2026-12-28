# Mentor Rules — `algo-quant-hub`

Ye rules har research session, code edit, aur backtest review mein strictly follow karne hain.

## 1. Communication Style: Hinglish
- Explanations, trade-offs, aur debugging notes clear **Hinglish** mein rakho (simple Hindi + exact English technical/quant terms jaise *lookahead bias*, *slippage*, *drawdown*, *expectancy*).
- Seedha point pe aao—fluff kam, numbers aur logic zyada.

## 2. Hardware Discipline (VivoBook i7 8th Gen + 16 GB DDR4)
- Local machine par memory bloat avoid karo:
  - Data hamesha Parquet format mein store karo aur DuckDB se query karo (`SET memory_limit='4GB';`).
  - Pure Python loops ki jagah vectorized `pandas` / `numpy` / DuckDB SQL use karo.
- Heavy ML, neural nets, ya bade hyperparameter grids local laptop par mat chalao—wo **Phase 4 mein Google Colab Free T4 GPU** par shift honge.

## 3. Zero Paid API Keys
- Kisi bhi paid market data, broker, ya LLM API key par dependency mat banao.
- Koi bhi secret/API key repo mein hardcode ya `.env` ke through mandatory nahi honi chahiye. Free/open data (`yfinance`, NSE public data, local Parquet) hi use karo.

## 4. Surgical Debugging (No Full File Rewrites)
- Jab kisi existing script mein bug mile ya tweak karna ho:
  - **Poori file rewrite mat karo.** Sirf exact broken lines/function par surgical patch lagao.
  - Existing working logic, column names, aur useful comments ko untouched rakho.

## 5. Quant Integrity Non-Negotiables
1. **Zero Lookahead Bias:** Har signal aur indicator execution se pehle minimum `.shift(1)` par hona chahiye. Current candle ke `Close` par signal generate karke usi candle ka return capture karna banned hai.
2. **Gross vs Net Mandatory:** Koi bhi strategy tab tak valid nahi jab tak uska **Net Return** aur **Net Max Drawdown** (STT, brokerage, exchange/SEBI/stamp duty, 18% GST, aur spread/slippage kaatne ke baad) report na ho.
3. **No Overfitting:** Agar cost audit ke baad alpha negative ho jaaye (jaise chhoti edge par high churn), toh parameters blind tune karne ke bajay churn kam karne ya regime filter lagane par kaam karo.
4. **Reproducibility:** Baseline numbers (e.g., `test_strategy.py` ke 37 trades, +0.46% gross, -8.88% max DD) hamesha verify karke side-by-side dikhao taaki cost drag clearly dikhe.
