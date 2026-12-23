"""Kalshi BTC 15-minute trend signal. Prediction only: places no orders.

Run:  streamlit run dashboard_v2.py
"""
import threading
import time

import streamlit as st
import pandas as pd

import history_store as hs
import kalshi
import live_data
import trend_strategy as ts

st.set_page_config(page_title="BTC 15m Trend", page_icon="📈")


@st.cache_resource
def shared():
    """One copy for every open tab, so they all see the same locked call."""
    return {"log": hs.load(), "confirm": {}, "mutex": threading.Lock(),
            "checked": 0.0}


@st.cache_data(ttl=2, show_spinner=False)
def get_trades():
    return live_data.trades(time.time())


@st.cache_data(ttl=15, show_spinner=False)
def get_candles():
    return live_data.candles()


@st.cache_data(ttl=5, show_spinner=False)
def get_market(start):
    return live_data.market(start)


def settle_results(state, now):
    if now - state["checked"] < 20:
        return
    state["checked"] = now
    changed = False
    for key, row in list(state["log"].items()):
        start = int(key.split(":")[1])
        if row.get("outcome") or start + 900 > now:
            continue
        try:
            row["ticker"] = row.get("ticker") or live_data.find_ticker(start)
            official = kalshi.result(row["ticker"]) if row["ticker"] else None
        except Exception:
            continue                        # try again later
        if official:
            hs.settle(row, official)
            changed = True
    if changed:
        hs.save(state["log"])


@st.fragment(run_every="1s")
def countdown():
    left = 900 - int(time.time()) % 900
    st.metric("Time remaining", f"{left // 60:02d}:{left % 60:02d}")


@st.fragment(run_every="3s")
def signal():
    state = shared()
    now = time.time()
    start = int(now // 900 * 900)
    key = f"trend:{start}"
    analysis, problem, ticker = None, None, None
    try:
        ticker, target = get_market(start)
        if not ticker:
            raise ts.BadData("No open Kalshi market found")
        trades, candles = get_trades(), get_candles()
        now = time.time()
        if int(now // 900 * 900) != start:
            return
        analysis = ts.analyse(trades, candles, target, start, now)
    except ts.BadData as err:
        problem = str(err)
    except Exception as err:
        problem = f"Data unavailable ({type(err).__name__})"

    with state["mutex"]:
        log = state["log"]
        row = log.get(key)
        held = 0
        if row is None:
            held = ts.confirm(state["confirm"], analysis, now)
            if analysis and held >= ts.CONFIRM_SECONDS:
                row = log[key] = {
                    "version": "trend", "call": analysis["side"],
                    "grade": ts.grade(analysis["confidence"]),
                    "confidence": f"{analysis['confidence']:.0%}",
                    "flip_at_lock": "Low", "worst_flip": "Low",
                    "ticker": ticker, "official": None, "outcome": None}
                hs.save(log)
        flip = None
        if analysis:
            flip = ts.flip_for(analysis, row["call"] if row else analysis["side"])
            if row and (ts.FLIP_LEVELS.index(flip)
                        > ts.FLIP_LEVELS.index(row["worst_flip"])):
                row["worst_flip"] = flip
                hs.save(log)
        settle_results(state, now)

    arrow = {"UP": "🟢 UP", "DOWN": "🔴 DOWN"}
    a, b, c = st.columns(3)
    a.metric("Prediction", arrow[row["call"]] if row else "—")
    b.metric("Grade", row["grade"] if row else
             ts.grade(analysis["confidence"]) if analysis else "—")
    c.metric("Flip risk", flip or "—")

    if row:
        st.success("🔒 LOCKED until settlement")
    elif held:
        st.info(f"🔎 SCANNING: confirming {int(held)}/{ts.CONFIRM_SECONDS}s")
    elif analysis and (analysis["left"] < ts.MIN_LEFT):
        st.info("🔎 SCANNING: no call this window")
    else:
        st.info("🔎 SCANNING")
    if problem:
        st.warning(f"⚠️ {problem}. No new call.")
    elif analysis["estimate_final_minute"]:
        st.caption("Final minute: estimated from Coinbase, not live BRTI.")


@st.fragment(run_every="15s")
def record():
    state = shared()
    with state["mutex"]:
        rows = dict(state["log"])
    new = [r for r in rows.values() if r["version"] == "trend"]
    total = hs.tally(new)
    st.subheader("Record")
    a, b, c = st.columns(3)
    a.metric("✅ Correct", total["Correct"])
    b.metric("❌ Wrong", total["Wrong"])
    c.metric("Accuracy", total["Accuracy"])

    with st.expander("Accuracy by grade and flip risk"):
        st.table(pd.DataFrame(
            [{"Grade": g, **hs.tally([r for r in new if r["grade"] == g])}
             for g in "ABC"]).set_index("Grade"))
        st.caption("Highest flip risk seen after the call locked")
        st.table(pd.DataFrame(
            [{"Flip risk": f, **hs.tally([r for r in new if r["worst_flip"] == f])}
             for f in ts.FLIP_LEVELS]).set_index("Flip risk"))
        old = [r for r in rows.values() if r["version"] == "old"]
        if old:
            st.caption("Imported from your previous bot (not included above)")
            st.table(pd.DataFrame([hs.tally(old)]))


def backup():
    state = shared()
    with st.expander("Download or restore history"):
        with state["mutex"]:
            data = hs.to_csv(state["log"])
        st.download_button("Download history", data, "history.csv",
                           on_click="ignore")
        upload = st.file_uploader("Restore history.csv or old scorecard.csv",
                                  type="csv")
        if upload and st.button("Import"):
            try:
                with state["mutex"]:
                    n = hs.from_csv(upload.getvalue().decode("utf-8-sig"),
                                    state["log"])
                    hs.save(state["log"])
                st.success(f"Imported {n} rows.")
            except Exception:
                st.error("That file is not a history download.")


st.title("BTC 15-minute trend")
countdown()
signal()
record()
backup()
st.caption("Prediction only. No orders are placed. Grades are not win rates.")
