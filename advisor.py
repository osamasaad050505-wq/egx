"""«لو كنت مكاني» — daily server side:
verdict per holding (same rules as the phone app), alerts when a verdict changes,
a log of every piece of advice and how it turned out, a historical test of the rules,
beta / worst-month per stock for the stress test, and dividends since purchase."""
import os, json, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "state")
LAST = os.path.join(STATE, "verdicts.json")
LOG = os.path.join(STATE, "advice_log.csv")
RBT = os.path.join(STATE, "rules_backtest.json")
VTXT = {"sell": "بيع كله", "trim": "بيع جزء", "add": "زوّد", "hold": "احتفظ"}


# ------------------------------------------------------------------ verdict (mirror of analyzeHolding in index.html)
def verdict(h, st, total, mode, max_pos, cash_ok=True):
    c, buy = st["close"], h["buy_price"]
    pnl, val = c / buy - 1, h["qty"] * c
    w, maxW = val / total, 1 / max_pos
    sig = st["sw"] if mode == "swing" else st["wk"]
    score = (st["above200"]) + (st["above50"]) + (st["rs"] >= .6) + (sig is not None) \
        - (st["rsi"] > 75) - ((st.get("chg5") or 0) > .15) - (st["rs"] < .35)
    new_stop = st["stop"]
    if pnl > 0 and c - buy >= c - st["stop"] and st["stop"] < buy:
        new_stop = buy
    if c <= st["stop"]:
        return "sell", f"كسر سعر الحماية {st['stop']:.2f}. بيعه في أول جلسة.", new_stop, score
    if c >= st["target"] * .995 or (st["rsi"] > 75 and pnl > .15):
        return "trim", f"وصل الهدف أو طلع كتير بسرعة. بيع النص وارفع الحماية لـ{max(new_stop, buy):.2f}.", new_stop, score
    if score <= 1 and not st["above50"]:
        return ("sell", "السهم ضعيف وإنت خسران فيه. اخرج منه وحط الفلوس في سهم أقوى.", new_stop, score) if pnl < 0 else \
               ("trim", "الاتجاه ضعف وإنت كسبان. بيع النص واحمي المكسب.", new_stop, score)
    if w > maxW * 1.5:
        return "trim", f"السهم واخد {w:.0%} من فلوسك. خفف منه علشان ميبقاش متركز.", new_stop, score
    if score >= 3 and sig is not None and sig <= 2 and pnl >= 0 and w < maxW * .9 and cash_ok:
        return "add", "قوي وفيه إشارة جديدة وإنت كسبان. ممكن تزود بحدود.", new_stop, score
    return "hold", f"احتفظ وحط الحماية عند {new_stop:.2f}.", new_stop, score


# ------------------------------------------------------------------ per-stock risk stats
def risk_stats(inds):
    rets = pd.concat({s: i.c.pct_change() for s, i in inds.items()}, axis=1).tail(250)
    mkt = rets.mean(axis=1)
    out = {}
    for s, i in inds.items():
        r = rets[s].dropna()
        m = mkt.loc[r.index]
        beta = float(np.cov(r, m)[0, 1] / m.var()) if len(r) > 60 and m.var() > 0 else 1.0
        worst = float((i.c / i.c.shift(21) - 1).tail(500).min())
        out[s] = dict(beta=round(min(max(beta, .3), 2.5), 2), worst_m=round(worst, 3) if worst == worst else None)
    return out


def dividends(symbols_dates, demo=False):
    """Cash dividends per share paid since each purchase date (Yahoo)."""
    if demo or not symbols_dates:
        return {}
    out = {}
    try:
        import yfinance as yf
        for s, since in symbols_dates.items():
            try:
                d = yf.Ticker(f"{s}.CA").dividends
                d.index = pd.to_datetime(d.index).tz_localize(None)
                v = float(d[d.index >= pd.Timestamp(since)].sum())
                if v > 0:
                    out[s] = v
            except Exception:
                pass
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ alerts + advice log
def track(v, stocks, mode, max_pos, last_date, log=print):
    pf = v.data["portfolio"]
    cash = float(v.data["settings"].get("cash") or 0)
    vals = sum(p["qty"] * stocks[p["symbol"]]["close"] for p in pf if p["symbol"] in stocks)
    total = (vals + cash) or 1
    old = json.load(open(LAST, encoding="utf-8")) if os.path.exists(LAST) else {}
    now, changes, rows = {}, [], []
    for p in pf:
        st = stocks.get(p["symbol"])
        if not st:
            continue
        vd, txt, stop, score = verdict(p, st, total, mode, max_pos, cash_ok=cash > 1000)
        now[p["symbol"]] = vd
        rows.append(dict(symbol=p["symbol"], name=st["name"], verdict=vd, text=txt, stop=stop, score=int(score)))
        prev = old.get(p["symbol"])
        if prev != vd and (prev is not None or vd in ("sell", "trim")):
            changes.append(dict(symbol=p["symbol"], name=st["name"], old=VTXT.get(prev, "جديد"), new=VTXT[vd], text=txt))
    json.dump(now, open(LAST, "w", encoding="utf-8"), ensure_ascii=False)
    # log advice when it changes (one row per change, not per day)
    lg = pd.read_csv(LOG, dtype={"symbol": str}) if os.path.exists(LOG) else \
        pd.DataFrame(columns=["date", "symbol", "verdict", "price", "qty"])
    lastv = lg.groupby("symbol").verdict.last().to_dict() if len(lg) else {}
    new = [dict(date=last_date, symbol=r["symbol"], verdict=r["verdict"], price=stocks[r["symbol"]]["close"],
                qty=next(p["qty"] for p in pf if p["symbol"] == r["symbol"]))
           for r in rows if lastv.get(r["symbol"]) != r["verdict"]]
    if new:
        lg = pd.concat([lg, pd.DataFrame(new)], ignore_index=True)
        lg.to_csv(LOG, index=False)
    return rows, changes, scorecard(lg, stocks, v, last_date)


def scorecard(lg, stocks, v, today):
    if lg.empty:
        return None
    lg = lg.copy()
    lg["now"] = lg.symbol.map(lambda s: stocks.get(s, {}).get("close"))
    lg = lg.dropna(subset=["now"])
    lg["age"] = (pd.Timestamp(today) - pd.to_datetime(lg.date)).dt.days
    lg = lg[lg.age >= 7]
    if lg.empty:
        return dict(pending=True)
    lg["ret"] = lg.now / lg.price - 1
    good = lambda r: (r.ret < 0) if r.verdict in ("sell", "trim") else (r.ret > 0)
    lg["right"] = lg.apply(good, axis=1)
    sold = {}
    for c in v.data["closed"]:
        sold.setdefault(c["symbol"], []).append(c["date"])
    fol, saved = [], 0.0
    for _, r in lg[lg.verdict.isin(["sell", "trim"])].iterrows():
        f = any(0 <= (pd.Timestamp(d) - pd.Timestamp(r.date)).days <= 4 for d in sold.get(r.symbol, []))
        fol.append(f)
        saved += (r.price - r.now) * float(r.qty) * (1 if r.verdict == "sell" else .5)
    by = []
    for vd, g in lg.groupby("verdict"):
        by.append(dict(verdict=VTXT.get(vd, vd), n=len(g), right=float(g.right.mean()), avg=float(g.ret.mean())))
    return dict(n=len(lg), right=float(lg.right.mean()), by=by, followed=(sum(fol) / len(fol)) if fol else None,
                sell_value=saved)


# ------------------------------------------------------------------ historical test of the rules
def backtest_rules(inds, lb, cfg, force=False, log=print):
    if os.path.exists(RBT) and not force:
        old = json.load(open(RBT, encoding="utf-8"))
        if (dt.date.today() - dt.date.fromisoformat(old["date"])).days < 7:
            return old
    from engine import state
    top = [s for s in lb["strategies"] if s["name"] in {"pullback", "rsi_rev", "bollinger", "vol_break"}][:3] or lb["strategies"][:3]
    roc = pd.concat({s: i.roc(63) for s, i in inds.items()}, axis=1).rank(axis=1, pct=True)
    recs = []
    for s, i in inds.items():
        c = i.c
        stop = i.chandelier(cfg["stop_atr_mult"])
        stop = stop.where(stop < c, c - 2 * i.atr())
        target = c + 2 * (c - stop)
        a50, a200, rsi, chg5 = c > i.sma(50), c > i.sma(200), i.rsi(14), c.pct_change(5)
        rs = roc[s]
        sig = pd.concat([state(i, t["name"], t["params"], cfg["stop_atr_mult"]) for t in top], axis=1).max(axis=1) > 0
        fresh = sig & (~sig.shift(3, fill_value=False))
        buy = c.shift(20)
        pnl = c / buy - 1
        score = a200.astype(int) + a50.astype(int) + (rs >= .6).astype(int) + sig.astype(int) \
            - (rsi > 75).astype(int) - (chg5 > .15).astype(int) - (rs < .35).astype(int)
        weak = (score <= 1) & ~a50
        sell = (c <= stop) | (weak & (pnl < 0))
        trim = ~sell & ((c >= target * .995) | ((rsi > 75) & (pnl > .15)) | (weak & (pnl >= 0)))
        add = ~sell & ~trim & (score >= 3) & fresh & (pnl >= 0)
        vd = pd.Series("hold", c.index).mask(add, "add").mask(trim, "trim").mask(sell, "sell")
        fwd = c.shift(-20) / c - 1
        df = pd.DataFrame({"v": vd, "fwd": fwd}).iloc[-520:-20:5].dropna()
        recs.append(df)
    allr = pd.concat(recs)
    if allr.empty:
        return None
    base = float(allr.fwd.mean())
    by = [dict(verdict=VTXT[k], n=int(len(g)), avg=float(g.fwd.mean()), up=float((g.fwd > 0).mean()))
          for k, g in allr.groupby("v")]
    m = {b["verdict"]: b["avg"] for b in by}
    ok_sell = m.get("بيع كله", 0) < m.get("احتفظ", 0)
    ok_add = m.get("زوّد", -1) > m.get("احتفظ", 0)
    verdict_txt = ("القواعد بتفرق صح: الأسهم اللي قالت بيعها عملت أسوأ من اللي قالت احتفظ بيها" if ok_sell else
                   "قاعدة البيع مكانتش بتفرق بوضوح في الفترة دي") + "، " + \
                  ("والأسهم اللي قالت زوّد فيها عملت أحسن." if ok_add else "وقاعدة الزيادة مكانتش أحسن من الاحتفاظ.")
    res = dict(date=str(dt.date.today()), base=base, by=by, ok_sell=bool(ok_sell), ok_add=bool(ok_add), text=verdict_txt,
               note="الاختبار بيفترض إنك اشتريت كل سهم قبلها بشهر، وبيقيس اللي حصل في الشهر اللي بعد كل نصيحة، على آخر سنتين تقريبًا.")
    json.dump(res, open(RBT, "w", encoding="utf-8"), ensure_ascii=False)
    log("  اختبار قواعد «لو كنت مكاني»: " + verdict_txt)
    return res
