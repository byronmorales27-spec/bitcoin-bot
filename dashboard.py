"""Web dashboard for btc_15m_signal.py. Read-only: places no orders.

Run:  streamlit run dashboard.py
"""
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


@st.fragment(run_every="60s")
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
panel(exchange_name)
st.caption("Signal only, not financial advice. Confidence is not a win rate.")
