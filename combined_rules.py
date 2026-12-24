"""Original model picks the direction; trend checks must agree before a lock."""
import book_evidence as be
import trend_strategy as ts


def grade(conf):                     # same grades as the original bot
    for floor, letter in [(.65, "A"), (.60, "B"), (.57, "C"), (.53, "D")]:
        if conf >= floor:
            return letter
    return "F"


def combine(a, p_up):
    """a: trend analysis (with book evidence). p_up: the original model."""
    side = "UP" if p_up >= .5 else "DOWN"
    checks = {"Trend rules agree": a["side"] == side}
    for name, label in [("momentum", "15s / 30s / 60s momentum"),
                        ("not fading", "Momentum not fading"),
                        ("volume", "Trade volume"),
                        ("distance", "Distance from target")]:
        checks[label] = a["side"] == side and a["checks"][name]
    book = a.get("book")
    checks["Order book not against"] = not a["book_veto"] if book else None
    flip = be.flip_for(dict(a, p_up=p_up), side)
    checks["Flip risk Low or Moderate"] = flip in ("Low", "Moderate")
    conf = max(p_up, 1 - p_up)
    ok = (a["elapsed"] >= ts.MIN_ELAPSED and a["left"] >= ts.MIN_LEFT
          and grade(conf) in "ABC"
          and all(v is not False for v in checks.values()))
    return {"side": side, "confidence": conf, "grade": grade(conf),
            "flip": flip, "checks": checks, "eligible": ok}


def confirm(state, c, now):
    if c is None or not c["eligible"]:
        state.clear()
        return 0
    if state.get("side") != c["side"] or now - state["last"] > ts.MAX_GAP:
        state.update(side=c["side"], since=now)
    state["last"] = now
    return now - state["since"]
