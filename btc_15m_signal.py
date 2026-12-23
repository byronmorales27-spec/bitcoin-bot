#!/usr/bin/env python3
"""BTC/USD 15-minute direction predictor. READ-ONLY: places no orders.

Usage:
    python btc_15m_signal.py
    python btc_15m_signal.py --candles 6000
"""
import argparse
import sys

import ccxt
import numpy as np
import pandas as pd
import ta
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, roc_auc_score)
from xgboost import XGBClassifier

SYMBOL = "BTC/USD"      # Kalshi settles on a USD index
TIMEFRAME = "15m"
TF_MS = 15 * 60 * 1000
WARMUP = 100          # rows discarded while indicators stabilise
LIVE_CANDLES = 500    # history fetched to compute live features


# ---------------------------------------------------------------- 1. Data
def make_exchange(name: str):
    exchange = getattr(ccxt, name)({"enableRateLimit": True})
    exchange.load_markets()
    if SYMBOL not in exchange.markets:
        raise ValueError(f"{name} does not list {SYMBOL}")
    return exchange


def fetch_ohlcv(exchange, n_candles: int) -> pd.DataFrame:
    """Return up to n_candles of CLOSED candles, oldest first."""
    now = exchange.milliseconds()
    current_open = now - now % TF_MS          # the still-forming candle
    since = current_open - n_candles * TF_MS
    rows = []

    while since < current_open:
        batch = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, since=since, limit=300)
        batch = [r for r in batch if r[0] >= since]
        if not batch:                         # gap in exchange history
            since += 300 * TF_MS
            continue
        rows.extend(batch)
        since = batch[-1][0] + TF_MS

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high",
                                     "low", "close", "volume"])
    df = df[df["timestamp"] < current_open]   # drop the unfinished candle
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.reset_index(drop=True)


# ------------------------------------------------------------ 2. Features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Every feature uses only the current and earlier candles.

    Price-based values are expressed as ratios so the model does not
    depend on the absolute BTC price level.
    """
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    f = pd.DataFrame(index=df.index)

    f["rsi_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()
    f["rsi_7"] = ta.momentum.RSIIndicator(close, window=7).rsi()

    macd = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    f["macd"] = macd.macd() / close
    f["macd_signal"] = macd.macd_signal() / close
    f["macd_hist"] = macd.macd_diff() / close

    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    f["bb_position"] = bb.bollinger_pband()   # 0 = lower band, 1 = upper
    f["bb_width"] = bb.bollinger_wband()

    ema9 = ta.trend.EMAIndicator(close, window=9).ema_indicator()
    ema21 = ta.trend.EMAIndicator(close, window=21).ema_indicator()
    f["ema_spread"] = (ema9 - ema21) / close
    above = (ema9 > ema21).astype(int)
    f["ema_above"] = above
    f["ema_cross"] = above.diff()             # +1 bullish, -1 bearish cross

    f["volume_roc_1"] = volume.pct_change(1)
    f["volume_roc_10"] = volume.pct_change(10)

    atr = ta.volatility.AverageTrueRange(high, low, close, window=14)
    f["atr_pct"] = atr.average_true_range() / close

    returns = close.pct_change()
    f["ret_1"] = returns                      # latest closed candle
    f["ret_2"] = returns.shift(1)             # one before that
    f["ret_3"] = returns.shift(2)

    # Longer trends (1 hour, 4 hours, 1 day)
    f["trend_1h"] = close.pct_change(4)
    f["trend_4h"] = close.pct_change(16)
    ema96 = ta.trend.EMAIndicator(close, window=96).ema_indicator()
    f["trend_1d"] = close / ema96 - 1

    # Zero-volume candles cause divide-by-zero; XGBoost handles NaN natively
    return f.replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------ 3. Target & model
def build_dataset(df: pd.DataFrame):
    X = build_features(df)
    next_close = df["close"].shift(-1)
    # Label only if the next row really is the next 15-minute candle.
    # The newest row has no future yet, so it is excluded (not labelled 0).
    valid = df["timestamp"].shift(-1) - df["timestamp"] == pd.Timedelta(minutes=15)
    y = (next_close > df["close"]).astype(int)
    valid.iloc[:WARMUP] = False
    return X[valid], y[valid]


def new_model() -> XGBClassifier:
    # Shallow, heavily regularised: the data is mostly noise
    return XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
        reg_lambda=5.0, eval_metric="logloss", random_state=42,
    )


# ---------------------------------------------------------- 4. Evaluation
def evaluate(X: pd.DataFrame, y: pd.Series) -> dict:
    split = int(len(X) * 0.8)
    # Drop the last training row: its label uses the first test candle's close
    X_train, y_train = X.iloc[:split - 1], y.iloc[:split - 1]
    X_test, y_test = X.iloc[split:], y.iloc[split:]

    model = new_model().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    majority = int(y_train.mean() >= 0.5)
    baseline = accuracy_score(y_test, np.full(len(y_test), majority))
    accuracy = accuracy_score(y_test, pred)
    margin = 1.96 * np.sqrt(accuracy * (1 - accuracy) / len(y_test))
    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    # Does being more confident actually mean being right more often?
    conf = np.maximum(proba, 1 - proba)
    by_conf = []
    for level in (0.50, 0.55, 0.60, 0.65):
        mask = conf >= level
        hit = float((pred[mask] == y_test.values[mask]).mean()) if mask.any() else None
        by_conf.append({"Confidence at least": f"{level:.0%}",
                        "Signals": int(mask.sum()),
                        "Correct": "n/a" if hit is None else f"{hit:.1%}"})

    print("\n=== Out-of-sample test (chronological, last 20%) ===")
    print(f"Train rows: {len(X_train)}   Test rows: {len(X_test)}")
    print(f"Accuracy       : {accuracy:.2%}  (about +/- {margin:.1%}, 95%)")
    print(f"Baseline       : {baseline:.2%}  (always guess the train majority)")
    print(f"Precision (UP) : {precision_score(y_test, pred, zero_division=0):.2%}")
    if y_test.nunique() == 2:
        print(f"ROC AUC        : {roc_auc_score(y_test, proba):.3f}  (0.5 = coin flip)")
    print("\nConfusion matrix:")
    print(pd.DataFrame(cm, index=["actual DOWN", "actual UP"],
                       columns=["pred DOWN", "pred UP"]))
    print("\nBy confidence level:")
    print(pd.DataFrame(by_conf).to_string(index=False))
    if accuracy - margin <= baseline:
        print("\nWARNING: no statistically clear edge over the baseline.")
    return {"accuracy": accuracy, "margin": margin, "baseline": baseline,
            "precision": precision_score(y_test, pred, zero_division=0),
            "test_rows": len(y_test), "cm": cm, "by_conf": by_conf}


# ------------------------------------------------------ 5. Live inference
def predict_live(exchange, model) -> dict:
    """Predict the candle following the most recently closed one."""
    df = fetch_ohlcv(exchange, LIVE_CANDLES)
    if len(df) < WARMUP:
        raise RuntimeError("Not enough recent candles for a prediction")

    last = df.iloc[-1]
    closed_at = last["timestamp"] + pd.Timedelta(minutes=15)
    target_end = closed_at + pd.Timedelta(minutes=15)
    now = pd.Timestamp(exchange.milliseconds(), unit="ms", tz="UTC")
    if now >= target_end:
        raise RuntimeError("Exchange data is stale; no signal produced")

    p_up = float(model.predict_proba(build_features(df).iloc[[-1]])[0, 1])
    direction = "UP" if p_up >= 0.5 else "DOWN"   # DOWN includes unchanged
    price = exchange.fetch_ticker(SYMBOL)["last"]

    print("\n=== Live signal ===")
    print(f"Current BTC price  : {price:,.2f} USD")
    print(f"Reference close    : {last['close']:,.2f} USD "
          f"(candle closed {closed_at:%Y-%m-%d %H:%M} UTC)")
    print(f"Prediction window  : {closed_at:%H:%M} to {target_end:%H:%M} UTC")
    print(f"Predicted direction: {direction} (vs. reference close)")
    print(f"Model confidence   : {max(p_up, 1 - p_up):.1%} (uncalibrated)")
    print(f"Time left in window: {(target_end - now).total_seconds() / 60:.1f} min")
    print("\nSignal only. Not financial advice. No orders were placed.")
    return {"price": price, "direction": direction,
            "confidence": max(p_up, 1 - p_up), "ref_close": last["close"],
            "start": closed_at, "end": target_end, "candles": df}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exchange", default="coinbase",
                        choices=["coinbase", "binanceus"])
    parser.add_argument("--candles", type=int, default=6000)
    args = parser.parse_args()
    if args.candles < 1000:
        parser.error("--candles must be at least 1000")

    try:
        exchange = make_exchange(args.exchange)
        print(f"Fetching {args.candles} {TIMEFRAME} candles from {args.exchange}...")
        df = fetch_ohlcv(exchange, args.candles)
        print(f"Got {len(df)} closed candles: "
              f"{df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")

        X, y = build_dataset(df)
        if len(X) < 500:
            sys.exit("Too little usable data to train.")
        evaluate(X, y)

        # Metrics above come from the 80% model. For the live signal, refit
        # the same settings on all labelled rows so recent data is included.
        model = new_model().fit(X, y)
        predict_live(exchange, model)
    except ccxt.BaseError as err:
        sys.exit(f"Exchange error ({args.exchange}): {err}\n"
                 "Check your connection or try another --exchange.")


if __name__ == "__main__":
    main()
