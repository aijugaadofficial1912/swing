"""Pick rules on data up to 2024, then check the pick on 2025-2026."""
import pandas as pd
import swing

SPLIT = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2027-01-01")

def signals(d, market_up, kind):
    d = d.copy()
    trend = (d.Close > d.ema50) & (d.ema50 > d.ema200) & market_up.reindex(d.index).eq(True)
    if kind == "breakout":
        entry = (d.Close > d.High.shift().rolling(20).max()) & (d.Volume > 1.5 * d.Volume.shift().rolling(20).mean())
    else:  # pullback to the 20-day average, then strength
        ema20 = d.Close.ewm(span=20, adjust=False).mean()
        entry = (d.Low <= ema20) & (d.Close > ema20) & (d.Close > d.High.shift())
    d["signal"] = trend & entry
    d.iloc[:200, d.columns.get_loc("signal")] = False
    return d

def line(trades):
    if not trades:
        return 0, 0.0, "0 trades"
    total = sum(t["net"] for t in trades)
    wins = sum(t["net"] > 0 for t in trades) / len(trades)
    return len(trades), total / len(trades), f"{len(trades)} trades, {wins:.0%} won, ₹{total:,.0f}"

def compare(data, market_up):
    results = []
    for kind in ("breakout", "pullback"):
        sig = {s: signals(d, market_up, kind) for s, d in data.items()}
        for days in (15, 40):
            for max_open, risk in ((3, 100), (2, 200)):
                swing.MAX_DAYS, swing.MAX_OPEN, swing.RISK = days, max_open, risk
                train = {s: d[d.index < SPLIT] for s, d in sig.items()}
                n1, avg1, text1 = line(swing.simulate(train)[0])
                check = swing.simulate({s: d[d.index < END] for s, d in sig.items()}, SPLIT)[0]
                n2, avg2, text2 = line(check)
                results.append(dict(name=f"{kind}, hold {days} days, risk ₹{risk}", n1=n1, avg1=avg1,
                                    text1=text1, n2=n2, avg2=avg2, text2=text2))
    pool = [r for r in results if r["n1"] >= 30]
    best = max(pool, key=lambda r: r["avg1"]) if pool else None
    out = ["# Rule comparison (₹10,000 paper capital)", ""]
    out += [f"- {r['name']}: {r['text1']}" for r in results]
    out += ["", "## Verdict (chosen on data before 2025 only)"]
    if not best or best["avg1"] <= 0:
        out.append("FAIL: no rule made money before 2025. Do not trade.")
    else:
        passed = best["avg2"] > 0 and best["n2"] >= 20
        out += [f"Chosen: {best['name']}", f"Check on 2025-2026: {best['text2']}",
                "PASS: paper trade it next. This does not prove future profit." if passed
                else "FAIL: it did not hold up on newer data. Do not trade."]
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    data = swing.load()
    import yfinance as yf
    nifty = yf.download("^NSEI", period="6y", auto_adjust=False, progress=False, multi_level_index=False).Close.dropna()
    text = compare(data, nifty > nifty.ewm(span=50, adjust=False).mean())
    open("compare.md", "w", encoding="utf-8").write(text)
    print(text)
