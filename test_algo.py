import time
import duckdb
import yfinance as yf

start = time.time()
print("1. NIFTY sample data download ho raha hai...")
df = yf.download("^NSEI", period="1y", interval="1h", progress=False, auto_adjust=False)

# MultiIndex columns ko clean flat names mein badalna
if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
    df.columns = [
        "_".join([str(c) for c in col if c not in ("", None)]).strip("_")
        for col in df.columns.to_flat_index()
    ]

df = df.reset_index()
# Normalize common names like 'Low_^NSEI' -> 'Low'
rename_map = {}
for c in df.columns:
    base = c.split("_")[0]
    if base in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        rename_map[c] = base
df = df.rename(columns=rename_map)

df.to_parquet("nifty_test.parquet", index=False)

print("2. DuckDB se fast scan chal raha hai (4GB memory limit ke saath)...")
con = duckdb.connect()
con.execute("SET memory_limit='4GB';")
result = con.execute("""
    SELECT COUNT(*) AS total_candles,
           ROUND(MIN("Low"), 2) AS low_price,
           ROUND(MAX("High"), 2) AS high_price
    FROM 'nifty_test.parquet'
""").fetchdf()

print("\n--- RESULT ---")
print(result)
print(f"\nTotal Time: {round(time.time() - start, 2)} seconds")