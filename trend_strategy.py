"""Trend strategy for Kalshi's BTC 15-minute market. Pure logic, no network.

The thresholds and weights are judgment calls that have NOT been validated
on real data. Treat grades as signal strength, not as win rates.
"""
import math
from bisect import bisect_right

FLIP_LEVELS = ["Low", "Moderate", "High", "Very High"]
CONFIRM_SECONDS = 15
MIN_ELAPSED, MIN_LEFT = 60, 300     # early lock: minute 1 through minute 10
MAX_GAP = 8                          # seconds between checks while confirming


class BadData(Exception):
    """Data is stale or missing: make no call."""


def grade(conf):
    for floor, letter in [(.85, "A"), (.75, "B"), (.65, "C"), (.57, "D")]:
        if conf >= floor:
            return letter
    return "F"


def flip_level(p_other, crossings, near):
    level = 0 if p_other < .30 else 1 if p_other < .38 else 2 if p_other < .45 else 3
    level += (crossings >= 2) + (crossings >= 4) + near
    return FLIP_LEVELS[min(level, 3)]


def analyse(trades, candles, target, start, now):
    """trades: [(time, price, size, taker_sign)] oldest first.
    candles: {minute_start: (low, high, open, close, volume)}.
    target: Kalshi's official opening average. Times are epoch seconds."""
    end = start + 900
    if not target:
        raise BadData("Kalshi has not posted the opening reference")
    if not trades or now - trades[-1][0] > 10:
        raise BadData("Price feed is stale")
    times = [t[0] for t in trades]
    if times[0] > now - 90:
        raise BadData("Not enough recent trades")

    def price_at(t):
        return trades[max(bisect_right(times, t) - 1, 0)][1]

    recent = sorted(m for m in candles if now - 3900 <= m and m + 60 <= now)
    if len(recent) < 40 or now - recent[-1] > 240:
        raise BadData("Minute candles are missing")
    rets = [math.log(candles[b][3] / candles[a][3])
            for a, b in zip(recent, recent[1:]) if b - a == 60]
    if len(rets) < 30:
        raise BadData("Minute candles have gaps")
    sigma = max(math.sqrt(sum(r * r for r in rets) / len(rets) / 60), 1e-6)

    # Coinbase differs from the BRTI index. Measure the gap at the open.
    opening = candles.get(start - 60)
    if not opening:
        raise BadData("Opening-minute price is not available yet")
    basis = target - sum(opening[:4]) / 4
    if abs(basis / target) > .003:
        raise BadData("Coinbase and Kalshi prices disagree too much")

    price = trades[-1][1]
    adj = price + basis
    left = max(end - now, 0.0)

    moves = {s: price / price_at(now - s) - 1 for s in (15, 30, 60)}
    zmom = {s: moves[s] / (sigma * math.sqrt(s)) for s in moves}
    earlier = price_at(now - 15) / price_at(now - 60) - 1
    accel = (moves[15] / 15 - earlier / 45) / (sigma / math.sqrt(15))

    last60 = [t for t in trades if t[0] > now - 60]
    volume = sum(t[2] for t in last60)
    flow = sum(t[2] * t[3] for t in last60) / volume if volume else 0.0
    vols = sorted(candles[m][4] for m in recent)
    ratio = volume / vols[len(vols) // 2] if vols[len(vols) // 2] else 0.0

    # Settlement is a 60-second average, which moves less than the last price
    if left > 60:
        mean, var = adj, sigma ** 2 * (left - 40)
    else:
        seen = [price_at(s) + basis for s in range(int(end - 60), int(now) + 1)]
        done = 60 - left
        avg_seen = sum(seen) / len(seen) if seen else adj
        mean = (done * avg_seen + left * adj) / 60
        var = sigma ** 2 * (left / 3) * (left / 60) ** 2
    # extra uncertainty: Coinbase is only a stand-in for BRTI
    sd = math.sqrt(var * 1.44 + .0001 ** 2)
    tilt = sum(max(-2, min(2, z)) for z in zmom.values()) / 6 * .25
    z = (mean / target - 1) / sd + tilt
    p_up = 0.5 * math.erfc(-z / math.sqrt(2))

    side = "UP" if p_up >= .5 else "DOWN"
    sign = 1 if side == "UP" else -1
    checks = {
        "momentum": all(moves[s] * sign > 0 for s in moves),
        "not fading": accel * sign > -1.0,
        "volume": ratio >= 0.8 and flow * sign > 0.05,
        "distance": (mean - target) * sign > 0,
    }

    path = [price_at(t) + basis >= target
            for t in range(int(now - 120), int(now) + 1, 5) if t >= start]
    crossings = sum(a != b for a, b in zip(path, path[1:]))
    near = abs(adj / target - 1) < sigma * math.sqrt(30)

    return {"p_up": p_up, "side": side, "confidence": max(p_up, 1 - p_up),
            "checks": checks, "crossings": crossings, "near": near,
            "left": left, "elapsed": now - start,
            "estimate_final_minute": left <= 60}


def flip_for(a, side):
    """Flip risk for a particular direction (used after locking)."""
    p_other = 1 - a["p_up"] if side == "UP" else a["p_up"]
    return flip_level(p_other, a["crossings"], a["near"])


def eligible(a):
    return (MIN_ELAPSED <= a["elapsed"] and a["left"] >= MIN_LEFT
            and grade(a["confidence"]) in "ABC"
            and all(a["checks"].values())
            and flip_for(a, a["side"]) == "Low")


def confirm(state, a, now):
    """Update the confirmation timer. Returns seconds confirmed (0 if none).
    a=None means bad data, which resets the timer."""
    if a is None or not eligible(a):
        state.clear()
        return 0
    if state.get("side") != a["side"] or now - state["last"] > MAX_GAP:
        state.update(side=a["side"], since=now)
    state["last"] = now
    return now - state["since"]
