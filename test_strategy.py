import duckdb
import pandas as pd

# 1. DuckDB se clean sorted data load karna
con = duckdb.connect()
con.execute("SET memory_limit='4GB';")
df = con.execute("""
    SELECT *
    FROM 'nifty_test.parquet'
    ORDER BY 1 ASC
""").fetchdf()

# 2. Moving Averages calculate karna (Feature Engineering)
df["ema_9"] = df["Close"].ewm(span=9, adjust=False).mean()
df["ema_21"] = df["Close"].ewm(span=21, adjust=False).mean()

# 3. Signal generation (1 = Bullish/Buy, 0 = Cash/Exit)
# Important: shift(1) lagate hain taaki Lookahead Bias na ho!
df["signal"] = (df["ema_9"] > df["ema_21"]).astype(int)
df["position"] = df["signal"].shift(1).fillna(0)

# 4. Candle-by-candle returns
df["market_ret"] = df["Close"].pct_change().fillna(0)
df["strategy_ret"] = df["position"] * df["market_ret"]

# 5. Equity curve & Drawdown (₹1,00,000 starting capital)
capital = 100000
df["equity"] = capital * (1 + df["strategy_ret"]).cumprod()
df["peak"] = df["equity"].cummax()
df["drawdown_pct"] = ((df["equity"] - df["peak"]) / df["peak"]) * 100

# 6. Trades count (jab position 0 se 1 hoti hai)
df["entry"] = (df["position"] == 1) & (df["position"].shift(1) == 0)
total_trades = int(df["entry"].sum())
final_equity = round(df["equity"].iloc[-1], 2)
total_return_pct = round(((final_equity - capital) / capital) * 100, 2)
buy_hold_pct = round(((1 + df["market_ret"]).prod() - 1) * 100, 2)
max_dd_pct = round(df["drawdown_pct"].min(), 2)

print("=== NIFTY 1H EMA (9/21) BACKTEST ===")
print(f"Total Trades     : {total_trades}")
print(f"Starting Capital : ₹{capital:,.0f}")
print(f"Final Capital    : ₹{final_equity:,.2f}")
print(f"Strategy Return  : {total_return_pct}%")
print(f"Buy & Hold Return: {buy_hold_pct}%")
print(f"Max Drawdown     : {max_dd_pct}%")