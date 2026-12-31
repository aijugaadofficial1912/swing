"""Paper swing trading on NSE shares. Places no real orders."""
import math
import pandas as pd

STOCKS = ["RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "ITC", "GAIL", "TATASTEEL",
          "ONGC", "NTPC", "POWERGRID", "COALINDIA", "BPCL", "WIPRO", "HINDALCO", "BEL"]
CAPITAL, RISK, MAX_OPEN, MAX_DAYS = 10000, 100, 3, 15
PAPER_START = pd.Timestamp("2027-01-01")

def charges(buy, sell, qty):
    """Delivery estimate; check the rates with your broker."""
    turnover = (buy + sell) * qty
    return turnover * (0.001 + 0.000031 * 1.18) + buy * qty * 0.00015 + 16

def prepare(df, nifty):
    d = df.dropna().copy()
    d["ema50"] = d.Close.ewm(span=50, adjust=False).mean()
    d["ema200"] = d.Close.ewm(span=200, adjust=False).mean()
    prev = d.Close.shift()
    tr = pd.concat([d.High - d.Low, (d.High - prev).abs(), (d.Low - prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    market_up = (nifty > nifty.ewm(span=50, adjust=False).mean()).reindex(d.index).eq(True)
    d["signal"] = ((d.Close > d.ema50) & (d.ema50 > d.ema200)
                   & (d.Close > d.High.shift().rolling(20).max())
                   & (d.Volume > 1.5 * d.Volume.shift().rolling(20).mean()) & market_up)
    d.iloc[:200, d.columns.get_loc("signal")] = False  # warm-up
    return d

def simulate(data, start=None):
    cash, held, trades = CAPITAL, {}, []
    pending = {}
    for day in sorted(set().union(*[d.index for d in data.values()])):
        # buy at today's open what signalled at the last close
        for s, d in data.items():
            if day not in d.index or s not in pending:
                continue
            close, atr = pending.pop(s)
            price = d.at[day, "Open"]
            if s in held or len(held) >= MAX_OPEN or price > close * 1.02 or price <= close - 2 * atr:
                continue
            stop, target = price - 2 * atr, price + 4 * atr
            qty = min(math.floor((RISK - 20) / (price - stop)), math.floor((cash - 20) / (price * 1.002)))
            while qty > 0 and (price - stop) * qty + charges(price, stop, qty) > RISK:
                qty -= 1
            if qty > 0:
                cash -= price * qty
                held[s] = dict(stock=s, buy_date=day, buy=price, qty=qty, stop=stop, target=target, days=0, last=price)
        for s in list(held):
            d, t = data[s], held[s]
            if day not in d.index:
                continue
            r = d.loc[day]
            t["days"] += 1
            t["last"] = r.Close
            sell = why = None
            if r.Low <= t["stop"]:          # if both levels hit, assume the stop
                sell, why = min(r.Open, t["stop"]), "stop"
            elif r.High >= t["target"]:
                sell, why = max(r.Open, t["target"]), "target"
            elif t["days"] >= MAX_DAYS:
                sell, why = r.Close, "time"
            if sell is not None:
                cost = charges(t["buy"], sell, t["qty"])
                cash += sell * t["qty"] - cost
                t.update(sell_date=day, sell=sell, why=why, charges=cost, net=(sell - t["buy"]) * t["qty"] - cost)
                trades.append(held.pop(s))
        pending = {}
        for s, d in data.items():
            if day in d.index and d.at[day, "signal"] and s not in held and (start is None or day >= start):
                pending[s] = (d.at[day, "Close"], d.at[day, "atr"])
    return trades, held, pending

def stats(trades):
    if not trades:
        return "No closed trades yet."
    net = [t["net"] for t in trades]
    total = peak = drop = 0
    for n in net:
        total += n
        peak = max(peak, total)
        drop = max(drop, peak - total)
    return (f"Trades: {len(net)} | Win rate: {sum(n > 0 for n in net) / len(net):.0%} | "
            f"Net profit: ₹{total:,.0f} | Per trade: ₹{total / len(net):,.1f} | Worst fall: ₹{drop:,.0f}")

def report(data):
    past, _, _ = simulate(data)
    trades, held, pending = simulate(data, PAPER_START)
    last = max(d.index[-1] for d in data.values())
    lines = [f"# Swing report, prices up to {last:%d %b %Y}", "",
             f"Stocks loaded: {len(data)} of {len(STOCKS)}", "", "## Buy signals for next session"]
    free = MAX_OPEN - len(held)
    lines += [f"- {s}: closed ₹{c:.2f}; skip if it opens above ₹{c * 1.02:.2f}"
              for s, (c, _) in pending.items()] if pending and free > 0 else ["- No trade"]
    lines += ["", "## Open paper trades"]
    lines += [f"- {s}: bought {t['qty']} at ₹{t['buy']:.2f}, stop ₹{t['stop']:.2f}, target ₹{t['target']:.2f}, "
              f"now ₹{t['last']:.2f}, day {t['days']}/{MAX_DAYS}" for s, t in held.items()] or ["- None"]
    lines += ["", "## Paper results", stats(trades), "", "## Test on past 5 years", stats(past), ""]
    pd.DataFrame(trades).drop(columns=["days", "last"], errors="ignore").to_csv("trades.csv", index=False)
    pd.DataFrame(past).drop(columns=["days", "last"], errors="ignore").to_csv("backtest.csv", index=False)
    open("report.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))

def load():
    import yfinance as yf
    def get(ticker):
        d = yf.download(ticker, period="6y", auto_adjust=False, progress=False, multi_level_index=False)
        # drop today's unfinished candle
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        if len(d) and d.index[-1].date() == now.date() and now.hour < 16:
            d = d.iloc[:-1]
        return d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    nifty = get("^NSEI").Close
    data = {}
    for s in STOCKS:
        d = get(s + ".NS")
        if len(d) > 250:
            data[s] = prepare(d, nifty)
    if len(nifty) < 250 or len(data) < len(STOCKS) * 0.8:
        raise SystemExit("Price download failed; keeping the old report.")
    return data

if __name__ == "__main__":
    report(load())
