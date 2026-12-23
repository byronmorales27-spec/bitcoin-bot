"""Kalshi BTC 15-minute dashboard. Read-only: places no orders.

Run:  streamlit run "dashboard bitcoin.py"
"""
import time

import ccxt
import pandas as pd
import streamlit as st

import kalshi
import target_model as tm

st.set_page_config(page_title="BTC 15m Signal", page_icon="📈")
ZONE = "America/Los_Angeles"


@st.cache_resource
def get_exchange():
    return ccxt.coinbase({"enableRateLimit": True})


@st.cache_resource(ttl=6 * 3600, max_entries=2,
                   show_spinner="Training on 3 weeks of minute data...")
def get_model():
    return tm.train(tm.fetch_minutes(get_exchange(), 30_000))


@st.cache_resource
def get_history():
    return {}          # window start -> call; cleared when the app restarts


def grade(confidence):
    for floor, letter in [(0.65, "A"), (0.60, "B"), (0.57, "C"), (0.53, "D")]:
        if confidence >= floor:
            return letter
    return "F"


def scorecard():
    log = get_history()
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


@st.fragment(run_every="10s")
def panel():
    try:
        model, stats = get_model()
        df = tm.fetch_minutes(get_exchange(), 600)
        live = tm.predict(model, df)
    except Exception as err:
        st.error(f"Could not get price data: {err}")
        return
    if live is None:
        st.info("New window. Waiting for the first full minute...")
        scorecard()
        return

    try:
        market = kalshi.market_for_window(live["end"])
    except Exception as err:
        market = None
        st.warning(f"Kalshi prices unavailable: {err}")

    side = "UP" if live["p_up"] >= 0.5 else "DOWN"
    conf = max(live["p_up"], 1 - live["p_up"])
    log = get_history()
    if live["start"] not in log and market and grade(conf) in "ABC":
        log[live["start"]] = {
            "call": side, "confidence": conf, "grade": grade(conf),
            "locked": pd.Timestamp.now(tz="UTC"), "result": None,
            "ticker": market["ticker"], "price": market[side]}
    locked = log.get(live["start"])

    if locked is None:
        st.metric("Call", "⏳ WAIT")
        st.info("Waiting for a confident call and a matching Kalshi market.")
    else:
        a, b, c = st.columns(3)
        a.metric("🔒 Locked call", "🟢 UP" if locked["call"] == "UP" else "🔴 DOWN")
        b.metric("Grade", locked["grade"])
        c.metric("Confidence", f"{locked['confidence']:.0%}")
        price = f", at {locked['price'] * 100:.0f}¢" if locked["price"] else ""
        st.caption(f"Locked {locked['locked'].tz_convert(ZONE):%H:%M:%S} Pacific{price}")

    st.subheader("Right now")
    chance = live["p_up"] if (locked or {}).get("call", side) == "UP" else 1 - live["p_up"]
    held = (locked or {}).get("call", side)
    a, b = st.columns(2)
    a.metric(f"Model chance of {held}", f"{chance:.0%}")
    risk = 1 - chance
    level = "🟢 Low" if risk < 0.15 else "🟡 Medium" if risk < 0.30 else "🔴 High"
    b.metric("Flip risk", level)

    if market:
        x, y, z = st.columns(3)
        x.metric("Kalshi target",
                 f"{market['target']:,.2f}" if market["target"] else "n/a")
        for col, s in ((y, "UP"), (z, "DOWN")):
            col.metric(f"{s} costs",
                       f"{market[s] * 100:.0f}¢" if market[s] else "n/a")
        ask = market[held]
        if ask:
            edge = chance - ask - kalshi.fee(ask)
            if edge >= 0.05:
                st.success(f"{held} is {edge * 100:.0f}¢ under the model's estimate "
                           "after fees. The estimate is unproven.")
            else:
                st.error(f"PASS: {held} has too little value at this price.")
    move = live["price"] / live["target"] - 1
    st.caption(f"Coinbase price is {abs(move):.3%} "
               f"{'above' if move >= 0 else 'below'} its starting average.")

    scorecard()

    st.subheader("Last 4 hours")
    recent = df["close"].tail(240).copy()
    recent.index = recent.index.tz_convert(ZONE).tz_localize(None)
    st.line_chart(recent)

    st.subheader("Past test")
    st.caption(f"{stats['windows']} windows the model did not train on. "
               "Compare the two columns: a small gap means the model adds little.")
    st.table(pd.DataFrame(stats["by_time"]).set_index("Minutes left"))
    st.table(pd.DataFrame(stats["by_conf"]).set_index("Model said"))


st.title("BTC 15-minute signal")
countdown()
panel()
st.caption("Signal only, not financial advice. Grades are not win rates.")
