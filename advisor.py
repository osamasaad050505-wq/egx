"""«لو كنت مكاني» — daily server side:
verdict per holding (same rules as the phone app), alerts when a verdict changes,
a log of every piece of advice and how it turned out, a historical test of the rules,
beta / worst-month per stock for the stress test, and dividends since purchase."""
import os, json, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "state")
RBT = os.path.join(STATE, "rules_backtest2.json")
VTXT = {"sell": "بيع كله", "trim": "بيع جزء", "add": "زوّد", "hold": "احتفظ", "check": "راجعه بنفسك"}


def px(x):
    """Prices under 1 pound need 4 digits: 0.082 must not become 0.08."""
    return "—" if x is None else f"{x:.{4 if abs(x) < 1 else 3 if abs(x) < 10 else 2}f}"


# ------------------------------------------------------------------ fixed protection level + target per holding
def update_levels(levels, portfolio, inds, stop_k):
    """The stop is written down when the stock is first seen, only moves UP, and breaking it is remembered.
    (It must never be recalculated from today's price: that way a falling stock can never break it.)
    A split or dividend rescales the levels, because the provider rescales the whole price history."""
    held = {p["symbol"] for p in portfolio}
    for s in [s for s in levels if s not in held]:
        del levels[s]
    for p in portfolio:
        s, buy, qty, ust = p["symbol"], float(p["buy_price"]), float(p["qty"]), p.get("stop")
        i = inds.get(s)
        if i is None:
            continue
        c, ch, atr = i.c, i.chandelier(stop_k), i.atr()
        lv = levels.get(s)
        if lv is None or lv.get("since") != p.get("buy_date"):
            x = float(c.iloc[-1])
            st = float(ust) if ust else float(ch.iloc[-1]) if ch.iloc[-1] < x else x - 2 * float(atr.iloc[-1])
            tg = buy + 2 * (buy - st) if st < buy else x + 2 * (x - st)
            if tg <= x:
                tg = x + 2 * abs(x - st)
            levels[s] = dict(since=p.get("buy_date"), stop=st, target=tg, init=st, user=ust, ref=str(c.index[-1].date()), ref_close=x,
                             hit_stop=str(c.index[-1].date()) if x <= st else None, hit_target=None, tq=None, split=None)
            continue
        ref = pd.Timestamp(lv["ref"])
        base = c[c.index <= ref]
        if len(base) and lv["ref_close"]:
            k = float(base.iloc[-1]) / lv["ref_close"]
            if abs(k - 1) > .002:
                for f in ("stop", "target", "init"):
                    lv[f] *= k
                if k < .7 or k > 1.4:
                    lv["split"] = dict(k=k, qty=qty, buy=buy)
        if lv.get("split") and (lv["split"]["qty"] != qty or lv["split"]["buy"] != buy):
            lv["split"] = None                                 # you corrected the quantity / average price
        if ust != lv.get("user"):                              # you typed your own stop: it wins
            lv["user"] = ust
            if ust:
                lv["stop"], lv["hit_stop"] = float(ust), None
                if c.iloc[-1] <= lv["stop"]:
                    lv["hit_stop"] = str(c.index[-1].date())
        for d in c.index[c.index > ref]:
            x = float(c[d])
            if lv["hit_stop"]:
                break
            if x <= lv["stop"]:
                lv["hit_stop"] = str(d.date()); break
            if not lv["hit_target"] and float(i.h[d]) >= lv["target"]:
                lv["hit_target"] = str(d.date())
                lv["tq"] = lv["tq"] or qty
            new = float(ch[d]) if ch[d] == ch[d] else lv["stop"]
            if not lv.get("split") and buy < x and (lv["hit_target"] or (lv["init"] < buy and x - buy >= buy - lv["init"])):
                new = max(new, buy)                            # the trade paid its risk once: no loss from here
            if new < x:
                lv["stop"] = max(lv["stop"], new)
        lv["ref"], lv["ref_close"] = str(c.index[-1].date()), float(c.iloc[-1])
    return levels


def manual_levels(p, prices):
    """Stocks with no automatic prices: you type the close. Same rules as manLevels in index.html."""
    buy, s0 = float(p["buy_price"]), float(p["stop"]) if p.get("stop") else None
    stop, hit, tgt = s0, None, None
    target = buy + 2 * (buy - s0) if s0 and s0 < buy else None
    since = max(p.get("buy_date") or "", p.get("stop_date") or "")
    for x in prices if s0 else []:
        if x["d"] < since:
            continue
        if x["c"] <= stop:
            hit = x["d"]; break
        if target and x["c"] >= target:
            tgt = tgt or x["d"]
        if s0 < buy and x["c"] - buy >= buy - s0:
            stop = max(stop, buy)
    return dict(stop=stop, target=target, hit_stop=hit, hit_target=tgt)


def manual_verdict(p, prices, today=None):
    today = today or dt.date.today()
    lv = manual_levels(p, prices)
    if lv["hit_stop"]:
        return "sell", f"قفل تحت سعر الحماية {px(lv['stop'])} يوم {lv['hit_stop']}. القاعدة: بيعه في أول جلسة.", lv
    if not lv["stop"]:
        return "check", "السهم ده من غير سعر حماية. اكتبه من صفحة أسهمي.", lv
    last = dt.date.fromisoformat(prices[-1]["d"]) if prices else None
    gap = [last + dt.timedelta(days=k) for k in range(1, min(15, (today - last).days))] if last else []
    if not last or any(d.weekday() not in (4, 5) for d in gap):
        return "check", f"اكتب آخر سعر إقفال في التطبيق علشان يتقارن بالحماية {px(lv['stop'])}.", lv
    if lv["hit_target"] and not p.get("trimmed"):
        return "watch", f"وصل الهدف {px(lv['target'])}. القاعدة: بيع النص، وحماية الباقي عند {px(lv['stop'])}.", lv
    return "ok", f"احتفظ، وسعر الحماية {px(lv['stop'])}.", lv


# ------------------------------------------------------------------ verdict (mirror of analyzeHolding in index.html)
def verdict(h, st, lv, total, mode, max_pos, cash_ok=True):
    c, buy = st["close"], h["buy_price"]
    pnl, val = c / buy - 1, h["qty"] * c
    w, maxW = val / total, 1 / max_pos
    sig = st["sw"] if mode == "swing" else st["wk"]
    score = (st["above200"]) + (st["above50"]) + ((st["rs"] or 0) >= .6) + (sig is not None) \
        - (st["rsi"] > 75) - ((st.get("chg5") or 0) > .15) - ((st["rs"] or 0) < .35)
    stop, done = lv["stop"], bool(lv.get("tq") and h["qty"] < lv["tq"])
    if lv.get("split"):
        return "check", "سعره اتغير بسبب تجزئة أو توزيع أسهم. عدّل الكمية ومتوسط السعر زي ما هما في برنامج السمسرة.", stop, score
    if st.get("problem"):
        return "check", st["problem"], stop, score
    if lv.get("hit_stop"):
        return "sell", f"قفل تحت سعر الحماية {px(stop)} يوم {lv['hit_stop']}. القاعدة: بيعه في أول جلسة.", stop, score
    if not done and lv.get("hit_target"):
        return "trim", f"وصل الهدف {px(lv['target'])}. بيع النص، وحماية الباقي عند {px(max(stop, buy) if buy < c else stop)}.", stop, score
    if not done and st["rsi"] > 75 and pnl > .15:
        return "trim", f"طلع كتير بسرعة. بيع النص، وحماية الباقي عند {px(stop)}.", stop, score
    if score <= 1 and not st["above50"]:
        if pnl < 0:
            return "sell", "السهم ضعيف وإنت خسران فيه. القاعدة: اخرج منه.", stop, score
        if not done:
            return "trim", "الاتجاه ضعف وإنت كسبان. بيع النص واحمي المكسب.", stop, score
    if w > maxW * 1.5:
        return "trim", f"السهم واخد {w:.0%} من فلوسك. خفف منه علشان ميبقاش متركز.", stop, score
    if score >= 3 and sig is not None and sig <= 2 and pnl >= 0 and w < maxW * .9 and cash_ok:
        return "add", "قوي وفيه إشارة جديدة وإنت كسبان. ممكن تزود بحدود.", stop, score
    return "hold", f"احتفظ، وسعر الحماية {px(stop)}.", stop, score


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
def track(v, priv, stocks, mode, max_pos, last_date, log=print):
    pf, levels = v.data["portfolio"], priv["levels"]
    cash = float(v.data["settings"].get("cash") or 0)
    total = (sum(p["qty"] * stocks[p["symbol"]]["close"] for p in pf if p["symbol"] in stocks) + cash
             + sum(p["qty"] * (v.data.get("manual", {}).get(p["symbol"], {}).get("prices") or [dict(c=p["buy_price"])])[-1]["c"] for p in pf if p["symbol"] not in stocks)) or 1
    old, now, changes, rows = priv["verdicts"], {}, [], []
    for p in pf:
        s = p["symbol"]
        st, lv = stocks.get(s), levels.get(s)
        if not st or not lv:
            continue
        vd, txt, stop, score = verdict(p, st, lv, total, mode, max_pos, cash_ok=cash > 1000)
        if vd == "trim" and "متركز" not in txt and not lv.get("tq"):
            lv["tq"] = p["qty"]                                # remember the size, so "sell half" is asked only once
        now[s] = vd
        rows.append(dict(symbol=s, name=st["name"], verdict=vd, text=txt, stop=stop, target=lv["target"], score=int(score)))
        prev = old.get(s)
        if prev != vd and (prev is not None or vd in ("sell", "trim", "check")):
            changes.append(dict(symbol=s, name=st["name"], old=VTXT.get(prev, "جديد"), new=VTXT[vd], text=txt))
    priv["verdicts"] = now
    lg = pd.DataFrame(priv["advice_log"], columns=["date", "symbol", "verdict", "price", "qty"])
    lg[["price", "qty"]] = lg[["price", "qty"]].astype(float)
    lastv = lg.groupby("symbol").verdict.last().to_dict() if len(lg) else {}
    new = [dict(date=last_date, symbol=r["symbol"], verdict=r["verdict"], price=stocks[r["symbol"]]["close"],
                qty=next(p["qty"] for p in pf if p["symbol"] == r["symbol"]))
           for r in rows if r["verdict"] != "check" and lastv.get(r["symbol"]) != r["verdict"]]
    if new:
        lg = pd.concat([lg, pd.DataFrame(new)], ignore_index=True) if len(lg) else pd.DataFrame(new)
    priv["advice_log"] = lg.to_dict("records")[-1500:]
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
    top = [s for s in lb["strategies"] if s.get("used")] or lb["strategies"][:3]
    roc = pd.concat({s: i.roc(63) for s, i in inds.items()}, axis=1).rank(axis=1, pct=True)
    recs = []
    for s, i in inds.items():
        c = i.c
        ch = i.chandelier(cfg["stop_atr_mult"])
        first = ch.where(ch < c, c - 2 * i.atr()).shift(20)          # level written down on the buying day (20 sessions ago)
        stop = pd.concat([first, ch.where(ch < c).shift(1).rolling(19, min_periods=1).max()], axis=1).max(axis=1)
        target = c.shift(20) + 2 * (c.shift(20) - first)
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
        trim = ~sell & ((c >= target) | ((rsi > 75) & (pnl > .15)) | (weak & (pnl >= 0)))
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
