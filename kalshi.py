"""Read-only Kalshi market data for the BTC 15-minute market.
Uses public endpoints only: no account, no API key, no orders."""
import math

import pandas as pd
import requests

BASE = "https://external-api.kalshi.com/trade-api/v2"


def _get(path, **params):
    r = requests.get(BASE + path, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def _num(value):
    return None if value in (None, "") else float(value)


def market_for_window(end):
    """The open market that closes when the bot's window ends, or None."""
    data = _get("/markets", series_ticker="KXBTC15M", status="open")
    for m in data.get("markets", []):
        close = pd.Timestamp(m["close_time"])
        if abs((close - end).total_seconds()) < 60:
            return {"ticker": m["ticker"],
                    "target": _num(m.get("floor_strike")),
                    "UP": _num(m.get("yes_ask_dollars")),     # cost of YES
                    "DOWN": _num(m.get("no_ask_dollars"))}    # cost of NO
    return None


def result(ticker):
    """'UP', 'DOWN', or None if Kalshi has not posted a result yet."""
    value = _get(f"/markets/{ticker}")["market"].get("result")
    return {"yes": "UP", "no": "DOWN"}.get(value)


def fee(price):
    """Taker fee for one contract, rounded up to the next cent."""
    return math.ceil(round(7 * price * (1 - price), 9)) / 100
