"""Will Bitcoin finish this 15-minute window at or above its starting target?
Read-only. Learns from 1-minute candles."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SYMBOL = "BTC/USD"
FEATURES = ["z", "mom_1", "mom_5", "trend_1h", "trend_4h"]


def fetch_minutes(exchange, n):
    """Last n CLOSED 1-minute candles."""
    now = exchange.milliseconds()
    end = now - now % 60_000
    since = end - n * 60_000
    rows = []
    while since < end:
        batch = [r for r in exchange.fetch_ohlcv(SYMBOL, "1m", since=since,
                                                 limit=300) if r[0] >= since]
        if not batch:
            since += 300 * 60_000
            continue
        rows.extend(batch)
        since = batch[-1][0] + 60_000
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low",
                                     "close", "volume"])
    df = df[df["t"] < end].drop_duplicates("t").sort_values("t")
    df.index = pd.to_datetime(df.pop("t"), unit="ms", utc=True)
    return df


def features(df):
    """One row per closed minute. Uses only that minute and earlier ones."""
    grid = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="1min"))
    close = grid["close"].ffill()
    # Kalshi compares 1-minute averages; approximate them from each candle
    avg = grid[["open", "high", "low", "close"]].mean(axis=1, skipna=False)
    window = grid.index.floor("15min")
    target = avg.shift(1).where(grid.index == window).groupby(window).transform("first")
    done = grid.index.minute % 15 + 1             # minutes completed
    left = 15 - done
    sigma = close.pct_change().rolling(240, min_periods=60).std()
    scale = sigma * np.sqrt(np.maximum(left, 0.5))

    f = pd.DataFrame(index=grid.index)
    f["z"] = (close / target - 1) / scale
    f["mom_1"] = close.pct_change(1) / sigma
    f["mom_5"] = close.pct_change(5) / (sigma * np.sqrt(5))
    f["trend_1h"] = close.pct_change(60) / (sigma * np.sqrt(60))
    f["trend_4h"] = close.pct_change(240) / (sigma * np.sqrt(240))
    f["window"], f["left"], f["target"] = window, left, target
    f["price"] = close
    # Label: final-minute average at or above the target
    last = avg.where(grid.index.minute % 15 == 14).groupby(window).transform("last")
    f["label"] = (last >= target).astype(float).where(last.notna() & target.notna())
    f = f.replace([np.inf, -np.inf], np.nan)
    return f[grid["close"].notna()]


def train(df):
    """Test on the newest 20% of windows, then refit on everything."""
    data = features(df)
    data = data[data["left"] > 0].dropna(subset=FEATURES + ["label"])
    windows = data["window"].unique()
    cut = windows[int(len(windows) * 0.8)]
    past, future = data[data["window"] < cut], data[data["window"] >= cut]

    model = LogisticRegression(max_iter=1000).fit(past[FEATURES], past["label"])
    p = model.predict_proba(future[FEATURES])[:, 1]
    test = future.assign(correct=(p >= 0.5) == (future["label"] == 1),
                         simple=(future["z"] >= 0) == (future["label"] == 1),
                         conf=np.maximum(p, 1 - p))
    by_time = [{"Minutes left": m,
                "Model": f"{g['correct'].mean():.0%}",
                "Side price is on": f"{g['simple'].mean():.0%}"}
               for m in (14, 10, 5, 2)
               for g in [test[test["left"] == m]] if len(g)]
    by_conf = []
    for low, high in [(.57, .60), (.60, .65), (.65, .80), (.80, 1.01)]:
        g = test[(test["conf"] >= low) & (test["conf"] < high)]
        by_conf.append({"Model said": f"{low:.0%} to {min(high, 1):.0%}",
                        "Actually right": f"{g['correct'].mean():.0%}" if len(g) else "n/a",
                        "Cases": len(g)})
    model = LogisticRegression(max_iter=1000).fit(data[FEATURES], data["label"])
    return model, {"windows": len(windows) - int(len(windows) * 0.8),
                   "by_time": by_time, "by_conf": by_conf}


def predict(model, df):
    """Chance of UP for the current window, or None if not ready."""
    f = features(df)
    row = f.iloc[-1]
    now_window = pd.Timestamp.now(tz="UTC").floor("15min")
    if row["window"] != now_window or row["left"] <= 0 or row[FEATURES].isna().any():
        return None
    p_up = float(model.predict_proba(f[FEATURES].iloc[[-1]])[0, 1])
    return {"p_up": p_up, "start": row["window"],
            "end": row["window"] + pd.Timedelta(minutes=15),
            "price": row["price"], "target": row["target"]}
