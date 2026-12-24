"""Kalshi BTC 15-minute: original model + trend checks. Places no orders.

Run:  streamlit run dashboard_combined.py
"""
import math
import os
import threading
import time

import ccxt
import pandas as pd
import streamlit as st

import book_evidence as be
import combined_rules as cr
import history_store as hs
import kalshi
import live_data
import order_book
import target_model as tm
import trend_strategy as ts

st.set_page_config(page_title="BTC 15m Combined", page_icon="📈")
CONTRACTS = 10
hs.PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "history_combined.json")


@st.cache_resource
def shared():
    return {"log": hs.load(), "confirm": {}, "mutex": threading.Lock(),
            "checked": 0.0}


@st.cache_resource
def get_book():
    return order_book.start()


@st.cache_resource
def get_exchange():
    return ccxt.coinbase({"enableRateLimit": True})


@st.cache_resource(ttl=6 * 3600, max_entries=2,
                   show_spinner="Training on 3 weeks of minute data...")
def get_model():
    return tm.train(tm.fetch_minutes(get_exchange(), 30_000))[0]


@st.cache_data(ttl=10, show_spinner=False)
def get_minutes():
    return tm.fetch_minutes(get_exchange(), 600)


@st.cache_data(ttl=2, show_spinner=False)
def get_trades():
    return live_data.trades(time.time())


@st.cache_data(ttl=15, show_spinner=False)
def get_candles():
    return live_data.candles()


@st.cache_data(ttl=5, show_spinner=False)
def get_market(start):
    return kalshi.market_for_window(pd.Timestamp(start + 900, unit="s", tz="UTC"))


def settle_results(state, now):
    if now - state["checked"] < 20:
        return
    state["checked"] = now
    for key, row in list(state["log"].items()):
        start = int(key.split(":")[1])
        if row.get("outcome") or start + 900 > now or not row.get("ticker"):
            continue
        try:
            official = kalshi.result(row["ticker"])
        except Exception:
            continue
        if official:
            hs.settle(row, official)
            hs.save(state["log"])


@st.fragment(run_every="1s")
def countdown():
    left = 900 - int(time.time()) % 900
    st.metric("Time remaining", f"{left // 60:02d}:{left % 60:02d}")


@st.fragment(run_every="2s")
def market_panel():
    now = time.time()
    try:
        trades, candles = get_trades(), get_candles()
        if not trades or now - trades[-1][0] > 10:
            raise ValueError("stale")
        market = get_market(int(now // 900 * 900))
    except Exception:
        st.warning("⚠️ Live market data unavailable.")
        return
    price = trades[-1][1]
    target = market["target"] if market else None
    a, b = st.columns(2)
    a.metric("Bitcoin price (Coinbase)", f"${price:,.2f}")
    if target:
        gap = price - target
        b.metric("Distance from target",
                 f"{'▲' if gap >= 0 else '▼'} ${abs(gap):,.2f}")
        st.caption(f"Kalshi target ${target:,.2f}. Coinbase differs slightly "
                   "from the index Kalshi settles on.")
    else:
        b.metric("Distance from target", "—")

    st.write("**Momentum**")
    for col, secs in zip(st.columns(3), (15, 30, 60)):
        earlier = [t[1] for t in trades if t[0] <= now - secs]
        if earlier:
            move = price - earlier[-1]
            arrow = "⬆️" if move > 0 else "⬇️" if move < 0 else "➡️"
            col.metric(f"{secs}s", f"{arrow} ${abs(move):,.0f}")
        else:
            col.metric(f"{secs}s", "—")

    # typical one-minute move: last 15 minutes against the last hour
    closes = [candles[m][3] for m in sorted(candles) if now - 3700 <= m <= now - 60]
    moves = [abs(y / x - 1) for x, y in zip(closes, closes[1:])]
    flow = [t for t in trades if t[0] > now - 60]
    total = sum(t[2] for t in flow)
    a, b = st.columns(2)
    if len(moves) >= 30 and sum(moves):
        recent = sum(moves[-15:]) / 15
        ratio = recent / (sum(moves) / len(moves))
        level = "High" if ratio > 1.3 else "Low" if ratio < 0.7 else "Normal"
        a.metric("Volatility", level)
        a.caption(f"About ${recent * price:,.0f} per minute lately")
    else:
        a.metric("Volatility", "—")
    if total:
        buys = sum(t[2] for t in flow if t[3] > 0) / total
        b.metric("Trades, last 60s", f"{buys:.0%} buys")
        b.caption(f"{1 - buys:.0%} sells")
    else:
        b.metric("Trades, last 60s", "—")


@st.fragment(run_every="3s")
def signal():
    state = shared()
    start = int(time.time() // 900 * 900)
    key = f"combined:{start}"
    combo, problem, market = None, None, None
    try:
        model = get_model()
        market = get_market(start)
        if not market:
            raise ts.BadData("No open Kalshi market found")
        trades, candles = get_trades(), get_candles()
        prediction = tm.predict(model, get_minutes())
        if not prediction:
            raise ts.BadData("Model is waiting for minute data")
        now = time.time()
        if int(now // 900 * 900) != start:
            return
        analysis = ts.analyse(trades, candles, market["target"], start, now)
        analysis = be.apply(analysis, get_book().signals())
        combo = cr.combine(analysis, prediction["p_up"])
    except ts.BadData as err:
        problem = str(err)
    except Exception as err:
        problem = f"Data unavailable ({type(err).__name__})"

    now = time.time()
    with state["mutex"]:
        log = state["log"]
        row, held = log.get(key), 0
        if row is None:
            held = cr.confirm(state["confirm"], combo, now)
            if combo and held >= ts.CONFIRM_SECONDS:
                row = log[key] = {
                    "version": "combined", "call": combo["side"],
                    "grade": combo["grade"],
                    "confidence": f"{combo['confidence']:.0%}",
                    "flip_at_lock": combo["flip"], "worst_flip": combo["flip"],
                    "ticker": market["ticker"], "official": None,
                    "outcome": None, "price": market[combo["side"]]}
                hs.save(log)
        flip = None
        if combo:
            flip = combo["flip"]
            if row:                       # risk for the side we locked
                p = analysis["p_up"] if prediction is None else prediction["p_up"]
                flip = be.flip_for(dict(analysis, p_up=p), row["call"])
                if (ts.FLIP_LEVELS.index(flip)
                        > ts.FLIP_LEVELS.index(row["worst_flip"])):
                    row["worst_flip"] = flip
                    hs.save(log)
        settle_results(state, now)

    a, b, c = st.columns(3)
    a.metric("Prediction", {"UP": "🟢 UP", "DOWN": "🔴 DOWN"}[row["call"]]
             if row else "—")
    b.metric("Grade", row["grade"] if row else combo["grade"] if combo else "—")
    c.metric("Flip risk", flip or "—")
    if row:
        st.success("🔒 LOCKED until settlement")
    elif held:
        st.info(f"🔎 SCANNING: confirming {int(held)}/{ts.CONFIRM_SECONDS}s")
    else:
        st.info("🔎 SCANNING")
    if problem:
        st.warning(f"⚠️ {problem}. No new call.")
    elif not row:
        st.markdown(f"**Checks for {combo['side']}** "
                    f"(model {combo['confidence']:.0%})")
        mark = {True: "✅", False: "❌", None: "➖ unavailable:"}
        st.markdown("  \n".join(f"{mark[v]} {k}"
                                for k, v in combo["checks"].items()))


@st.fragment(run_every="1s")
def pressure():
    book = get_book().signals()
    if book is None:
        st.caption("Order book: unavailable")
        return
    buyers = (1 + book["imbalance"]) / 2
    st.progress(buyers, text=f"Buyers {buyers:.0%} · Sellers {1 - buyers:.0%}")


@st.fragment(run_every="15s")
def record():
    state = shared()
    with state["mutex"]:
        rows = [r for r in state["log"].values() if r["version"] == "combined"]
    total = hs.tally(rows)
    st.subheader("Record")
    a, b, c = st.columns(3)
    a.metric("✅ Correct", total["Correct"])
    b.metric("❌ Wrong", total["Wrong"])
    c.metric("Accuracy", total["Accuracy"])
    profit = 0.0
    for r in rows:
        if r.get("outcome") and r.get("price"):
            p = float(r["price"])
            profit += (CONTRACTS * ((r["outcome"] == "Correct") - p)
                       - math.ceil(round(7 * CONTRACTS * p * (1 - p), 9)) / 100)
    st.metric(f"Paper profit, {CONTRACTS} contracts per call", f"${profit:+.2f}")
    with st.expander("Accuracy by grade"):
        st.table(pd.DataFrame(
            [{"Grade": g, **hs.tally([r for r in rows if r["grade"] == g])}
             for g in "ABC"]).set_index("Grade"))


def backup():
    state = shared()
    with st.expander("Download or restore history"):
        with state["mutex"]:
            data = hs.to_csv(state["log"])
        st.download_button("Download history", data, "history_combined.csv",
                           on_click="ignore")
        upload = st.file_uploader("Restore history_combined.csv", type="csv")
        if upload and st.button("Import"):
            try:
                with state["mutex"]:
                    n = hs.from_csv(upload.getvalue().decode("utf-8-sig"),
                                    state["log"])
                    hs.save(state["log"])
                st.success(f"Imported {n} rows.")
            except Exception:
                st.error("That file is not a history download.")


st.title("BTC 15-minute combined")
countdown()
signal()
st.subheader("Live market")
market_panel()
st.caption("Waiting orders")
pressure()
record()
backup()
st.caption("Prediction only. No orders are placed. Grades are not win rates.")
