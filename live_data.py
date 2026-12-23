"""Public, read-only market data. No account or API key."""
from datetime import datetime

import requests

import kalshi

CB = "https://api.exchange.coinbase.com/products/BTC-USD"


def _stamp(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def trades(now, seconds=180, max_pages=6):
    out, after = [], None
    for _ in range(max_pages):
        r = requests.get(f"{CB}/trades", timeout=5,
                         params={"limit": 1000, **({"after": after} if after else {})})
        r.raise_for_status()
        page = r.json()
        # Coinbase reports the maker side: 'sell' means the buyer was aggressive
        out += [(_stamp(t["time"]), float(t["price"]), float(t["size"]),
                 1 if t["side"] == "sell" else -1) for t in page]
        after = r.headers.get("CB-AFTER")
        if not page or not after or _stamp(page[-1]["time"]) < now - seconds:
            break
    return sorted(out)


def candles():
    r = requests.get(f"{CB}/candles", params={"granularity": 60}, timeout=5)
    r.raise_for_status()
    return {row[0]: tuple(row[1:6]) for row in r.json()}


def market(start):
    """(ticker, opening reference) for the window that began at `start`."""
    data = kalshi._get("/markets", series_ticker="KXBTC15M", status="open")
    for m in data.get("markets", []):
        if abs(_stamp(m["close_time"]) - (start + 900)) < 60:
            target = m.get("floor_strike")
            return m["ticker"], float(target) if target else None
    return None, None


def find_ticker(start):
    """Ticker of a finished window (for rows imported without one)."""
    data = kalshi._get("/markets", series_ticker="KXBTC15M", status="settled",
                       min_close_ts=int(start + 840), max_close_ts=int(start + 960))
    found = data.get("markets", [])
    return found[0]["ticker"] if found else None
