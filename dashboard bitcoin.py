"""Web dashboard for btc_15m_signal.py. Read-only: places no orders.

Run:  streamlit run dashboard.py
"""
import math
import time

import streamlit as st
import pandas as pd

import btc_15m_signal as bot
import kalshi

st.set_page_config(page_title="BTC 15m Signal", page_icon="📈")


@st.cache_resource
def get_exchange(name):
    return bot.make_exchange(name)


@st.cache_resource(ttl=3600, max_entries=3, show_spinner="Training model...")
def train(name):
    X, y = bot.build_dataset(bot.fetch_ohlcv(get_exchange(name), 6000))
    return bot.new_model().fit(X, y), bot.evaluate(X, y)


def flip_risk(live):
    """Chance the price ends the window on the other side of the reference
    close from where it is now. Assumes a simple random walk."""
    sigma = live["candles"]["close"].pct_change().tail(96).std()
    left = (live["end"] - pd.Timestamp.now(tz="UTC")).total_seconds()
    frac = min(max(left / 900, 1e-6), 1.0)
    move = live["price"] / live["ref_close"] - 1
    z = abs(move) / max(sigma * math.sqrt(frac), 1e-12)
    return 0.5 * math.erfc(z / math.sqrt(2)), move


@st.cache_resource
def get_history(name):
    return {}          # window start -> call; cleared when the app restarts


def grade(confidence):
    for floor, letter in [(0.65, "A"), (0.60, "B"), (0.57, "C"), (0.53, "D")]:
        if confidence >= floor:
            return letter
    return "F"


def lock_call(name, live, market):
    """Lock the first call graded C or better; None means keep waiting."""
    log = get_history(name)
    if live["start"] not in log and grade(live["confidence"]) not in "ABC":
        return None
    if live["start"] not in log:
        price = market.get(live["direction"]) if market else None
        log[live["start"]] = {
            "call": live["direction"], "confidence": live["confidence"],
            "grade": grade(live["confidence"]),
            "locked": pd.Timestamp.now(tz="UTC"), "result": None,
            "ticker": market["ticker"] if market else None, "price": price}
    return log[live["start"]]


def scorecard(name, live):
    log = get_history(name)
    for row in log.values():
        if row["result"] is None and row["ticker"]:
            try:
                went = kalshi.result(row["ticker"])   # official result
            except Exception:
                continue
            if went:
                row["result"] = "Correct" if went == row["call"] else "Wrong"

    st.subheader("Scorecard")
    done = [r for r in log.values() if r["result"]]
    for title, rows in [("All calls", done),
                        ("Grade A and B calls",
                         [r for r in done if r["confidence"] >= 0.60])]:
        right = sum(r["result"] == "Correct" for r in rows)
        st.write(f"**{title}**")
        a, b, c = st.columns(3)
        a.metric("✅ Correct", right)
        b.metric("❌ Wrong", len(rows) - right)
        c.metric("Win rate", f"{right / len(rows):.0%}" if rows else "n/a")

    paid = [r for r in done if r["price"]]
    profit = sum((1 if r["result"] == "Correct" else 0) - r["price"]
                 - kalshi.fee(r["price"]) for r in paid)
    st.metric("Paper profit, 1 contract per call", f"${profit:+.2f}")

    st.write("**By grade**")
    by_grade = []
    for letter in "ABC":
        rows = [r for r in done if r["grade"] == letter]
        right = sum(r["result"] == "Correct" for r in rows)
        by_grade.append({"Grade": letter, "Correct": right,
                         "Wrong": len(rows) - right,
                         "Win rate": f"{right / len(rows):.0%}" if rows else "n/a"})
    st.table(pd.DataFrame(by_grade).set_index("Grade"))

    table = pd.DataFrame(
        [{"Window (Pacific)":
              f"{k.tz_convert('America/Los_Angeles'):%m-%d %H:%M}",
          "Call": r["call"], "Grade": r["grade"], "Confidence": f"{r['confidence']:.0%}",
          "Price": f"{r['price']:.0%}" if r["price"] else "n/a",
          "Result": r["result"] or "Pending"}
         for k, r in sorted(log.items(), reverse=True)])
    st.dataframe(table.head(20), hide_index=True)
    st.download_button("Download history", table.to_csv(index=False),
                       "scorecard.csv")


@st.fragment(run_every="1s")
def countdown():
    left = 900 - int(time.time()) % 900
    st.metric("Time left in this 15-minute window",
              f"{left // 60:02d}:{left % 60:02d}")


@st.fragment(run_every="5s")
def panel(name):
    try:
        model, m = train(name)
        if time.time() % 900 < 10:      # let the last candle finish
            st.info("New window. Locking the next call...")
            return
        live = bot.predict_live(get_exchange(name), model)
    except RuntimeError:
        st.info("Waiting for the newest price data...")
        return
    except Exception as err:
        st.error(f"Could not get data from {name}: {err}")
        return

    zone = "America/Los_Angeles"
    st.metric("BTC price (USD)", f"{live['price']:,.2f}")
    try:
        market = kalshi.market_for_window(live["end"])
    except Exception as err:
        market = None
        st.warning(f"Kalshi prices unavailable: {err}")

    if market:
        x, y, z = st.columns(3)
        x.metric("Kalshi target",
                 f"{market['target']:,.2f}" if market["target"] else "n/a")
        for col, side in ((y, "UP"), (z, "DOWN")):
            col.metric(f"{side} costs",
                       f"{market[side] * 100:.0f}¢" if market[side] else "n/a")
    else:
        st.caption("No matching Kalshi market for this window yet.")

    locked = lock_call(name, live, market)
    if locked is None:
        st.metric("Call", "⏳ WAIT")
        st.info(f"No confident call. Current grade is "
                f"{grade(live['confidence'])} ({live['confidence']:.1%}).")
    else:
        a, b, c = st.columns(3)
        a.metric("🔒 Locked call",
                 "🟢 UP" if locked["call"] == "UP" else "🔴 DOWN")
        b.metric("Grade", locked["grade"])
        c.metric("Confidence", f"{locked['confidence']:.1%}")
        st.caption(f"Locked at "
                   f"{locked['locked'].tz_convert(zone):%H:%M:%S} Pacific")

    if locked is not None and market and market[locked["call"]]:
        price = market[locked["call"]]
        edge = locked["confidence"] - price - kalshi.fee(price)
        early = time.time() % 900 < 120
        if not early:
            st.info("Too late to judge value: the model has not seen price "
                    "moves since this window opened.")
        elif edge > 0:
            st.success(f"Price is {edge * 100:.0f}¢ under the model's estimate "
                       "after fees. The estimate is unproven.")
        else:
            st.error("PASS: the price is too high for this call.")

    closes = live["candles"]["close"]
    for col, (label, n) in zip(st.columns(3),
                               [("1h trend", 4), ("4h trend", 16), ("24h trend", 96)]):
        change = closes.iloc[-1] / closes.iloc[-1 - n] - 1
        col.metric(label, f"{'⬆️' if change >= 0 else '⬇️'} {change:+.2%}")
    if locked is not None:
        risk, move = flip_risk(live)
        level = "🟢 Low" if risk < 0.15 else "🟡 Medium" if risk < 0.30 else "🔴 High"
        side = "above" if move >= 0 else "below"
        st.metric("Flip risk", f"{level} ({risk:.0%})")
        st.progress(min(risk * 2, 1.0))
        st.caption(
            f"Price is {abs(move):.2%} {side} the reference close. Flip risk is a "
            f"rough estimate that it finishes on the other side."
        )
        if (move >= 0) != (locked["call"] == "UP"):
            st.info("The price is currently going against the prediction.")

    st.caption(
        f"Window {live['start'].tz_convert(zone):%H:%M} to "
        f"{live['end'].tz_convert(zone):%H:%M} Pacific, compared with "
        f"a close of {live['ref_close']:,.2f}"
    )

    scorecard(name, live)

    st.subheader("Last 24 hours")
    recent = live["candles"].tail(96).set_index("timestamp")["close"]
    recent.index = recent.index.tz_convert(zone).tz_localize(None)
    st.line_chart(recent)

    st.subheader("How much to trust it")
    c, d, e = st.columns(3)
    c.metric("Test accuracy", f"{m['accuracy']:.1%}")
    d.metric("Naive baseline", f"{m['baseline']:.1%}")
    e.metric("UP precision", f"{m['precision']:.1%}")
    if m["accuracy"] - m["margin"] <= m["baseline"]:
        st.warning("No clear edge over guessing on the test data.")
    st.write("Past test results by confidence level")
    st.table(pd.DataFrame(m["by_conf"]).set_index("Confidence at least"))
    st.table(pd.DataFrame(m["cm"], index=["Actual DOWN", "Actual UP"],
                          columns=["Predicted DOWN", "Predicted UP"]))


st.title("BTC 15-minute signal")
exchange_name = st.sidebar.selectbox("Exchange",
                                     ["coinbase", "binanceus"])
countdown()
panel(exchange_name)
st.caption("Signal only, not financial advice. Confidence is not a win rate.")
