"""Web dashboard for btc_15m_signal.py. Read-only: places no orders.

Run:  streamlit run dashboard.py
"""
import math
import time

import streamlit as st
import pandas as pd

import btc_15m_signal as bot

st.set_page_config(page_title="BTC 15m Signal", page_icon="📈")


@st.cache_resource
def get_exchange(name):
    return bot.make_exchange(name)


@st.cache_resource(ttl=3600, max_entries=3, show_spinner="Training model...")
def train(name):
    X, y = bot.build_dataset(bot.fetch_ohlcv(get_exchange(name), 2000))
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


@st.fragment(run_every="1s")
def countdown():
    left = 900 - int(time.time()) % 900
    st.metric("Time left in this 15-minute window",
              f"{left // 60:02d}:{left % 60:02d}")


@st.fragment(run_every="15s")
def panel(name):
    try:
        model, m = train(name)
        live = bot.predict_live(get_exchange(name), model)
    except Exception as err:
        st.error(f"Could not get data from {name}: {err}")
        return

    zone = "America/Los_Angeles"
    st.metric("BTC price (USDT)", f"{live['price']:,.2f}")
    a, b = st.columns(2)
    a.metric("Prediction", "🟢 UP" if live["direction"] == "UP" else "🔴 DOWN")
    b.metric("Model confidence", f"{live['confidence']:.1%}")
    risk, move = flip_risk(live)
    level = "🟢 Low" if risk < 0.15 else "🟡 Medium" if risk < 0.30 else "🔴 High"
    side = "above" if move >= 0 else "below"
    st.metric("Flip risk", f"{level} ({risk:.0%})")
    st.progress(min(risk * 2, 1.0))
    st.caption(
        f"Price is {abs(move):.2%} {side} the reference close. Flip risk is a "
        f"rough estimate that it finishes on the other side."
    )
    if (move >= 0) != (live["direction"] == "UP"):
        st.info("The price is currently going against the prediction.")

    st.caption(
        f"Window {live['start'].tz_convert(zone):%H:%M} to "
        f"{live['end'].tz_convert(zone):%H:%M} Pacific, compared with "
        f"a close of {live['ref_close']:,.2f}"
    )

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
    st.table(pd.DataFrame(m["cm"], index=["Actual DOWN", "Actual UP"],
                          columns=["Predicted DOWN", "Predicted UP"]))


st.title("BTC 15-minute signal")
exchange_name = st.sidebar.selectbox("Exchange",
                                     ["coinbase", "binanceus", "binance"])
countdown()
panel(exchange_name)
st.caption("Signal only, not financial advice. Confidence is not a win rate.")
