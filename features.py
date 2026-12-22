"""Newer features (server side):
- reach_table: how often each stock historically hit +X% before -Y% (for judging outside recommendations)
- track_recs: follow every saved outside recommendation on real daily highs/lows, and score each source
- strategy lab: test any simple chart rule (presets from social media + your own) on all EGX history
- dividends: history, "سد الكوبون" behaviour, upcoming distributions (Yahoo + news + your entries)
- IPOs / rights issues from the news + your entries, and how past listings did
- reminders (zakat, dividends, IPO deadlines)"""
import os, re, json, hashlib, datetime as dt, urllib.parse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "state")
T_GRID = [.03, .05, .07, .10, .15, .20, .30]
S_GRID = [.03, .05, .07, .10, .15]
COST = .0015


def _jload(p, default):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def _jsave(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w", encoding="utf-8"), ensure_ascii=False)


# ================================================================== reach table
def reach_table(inds, horizons=(20, 60)):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    out = {}
    for s, i in inds.items():
        c, h, l = i.c.values[-1600:], i.h.values[-1600:], i.l.values[-1600:]
        res = {}
        for H in horizons:
            if len(c) < H + 100:
                continue
            idx = np.arange(0, len(c) - H - 1, 2)
            Wh, Wl = swv(h[1:], H)[idx], swv(l[1:], H)[idx]
            e = c[idx][:, None]
            first = lambda m: np.where(m.any(1), m.argmax(1), 10 ** 6)
            ft = {t: first(Wh >= e * (1 + t)) for t in T_GRID}
            fs = {x: first(Wl <= e * (1 - x)) for x in S_GRID}
            grid = [[round(float(np.mean(ft[t] < fs[x])), 3) for x in S_GRID] for t in T_GRID]
            days = [int(np.median(ft[t][ft[t] < 10 ** 6]) + 1) if (ft[t] < 10 ** 6).any() else None for t in T_GRID]
            res[str(H)] = dict(g=grid, d=days)
        out[s] = res
    return dict(t=T_GRID, s=S_GRID, by=out)


# ================================================================== outside recommendations
def track_recs(recs, prices, today):
    """recs: [{id, source, symbol, date, buy, now(bool), targets[], stop}] -> outcome per rec + per-source score."""
    res, by_src = {}, {}
    for r in recs or []:
        df = prices.get(r.get("symbol"))
        if df is None or not r.get("buy"):
            continue
        d0 = pd.Timestamp(r["date"])
        win = df[df.index >= d0]
        if win.empty:
            res[r["id"]] = dict(status="wait", text="لسه مفيش أسعار بعد تاريخ التوصية")
            continue
        b, tg = float(r["buy"]), sorted(float(x) for x in (r.get("targets") or []) if x)
        st = float(r["stop"]) if r.get("stop") else None
        # fill
        fill_i = None
        if r.get("now") or b >= win.Close.iloc[0]:
            fill_i = 0
        else:
            hit = np.where(win.Low.values[:20] <= b)[0]
            fill_i = int(hit[0]) if len(hit) else None
        if fill_i is None:
            res[r["id"]] = dict(status="not_filled" if len(win) > 20 else "wait",
                                text="السعر موصلش لسعر الشراء" + (" خلال 20 جلسة، فالتوصية انتهت" if len(win) > 20 else " لسه"))
            continue
        after = win.iloc[fill_i + 1: fill_i + 121]
        reached, outcome, day_out, exit_p = 0, None, None, None
        mfe = float(after.High.max() / b - 1) if len(after) else 0.0
        mae = float(after.Low.min() / b - 1) if len(after) else 0.0
        for k, (hi, lo) in enumerate(zip(after.High.values, after.Low.values)):
            if st and lo <= st:
                outcome, day_out, exit_p = "stop", k + 1, st
                break
            while reached < len(tg) and hi >= tg[reached]:
                reached += 1
                if reached == 1:
                    day_out = k + 1
            if reached == len(tg) and tg:
                outcome = f"t{reached}"
                break
        if outcome is None:
            if reached:
                outcome = f"t{reached}"
            elif len(after) >= 120:
                outcome = "expired"
            else:
                outcome = "open"
        cur = float(after.Close.iloc[-1]) if len(after) else float(win.Close.iloc[fill_i])
        ret = (st / b - 1) if outcome == "stop" else (tg[0] / b - 1) if outcome.startswith("t") else (cur / b - 1)
        ret -= 2 * COST
        res[r["id"]] = dict(status=outcome, reached=reached, ret=round(ret, 4), mfe=round(mfe, 4), mae=round(mae, 4),
                            days=day_out, fill_date=str(win.index[fill_i].date()), now=round(cur, 3))
        src = by_src.setdefault(r.get("source") or "بدون مصدر", dict(n=0, filled=0, win=0, loss=0, open=0, rets=[]))
        src["n"] += 1; src["filled"] += 1
        if outcome.startswith("t"):
            src["win"] += 1
        elif outcome == "stop":
            src["loss"] += 1
        else:
            src["open"] += 1
        src["rets"].append(ret)
    for k, v in by_src.items():
        closed = v["win"] + v["loss"]
        v["hit"] = v["win"] / closed if closed else None
        v["avg"] = float(np.mean(v.pop("rets"))) if v["filled"] else None
    for r in recs or []:      # count unfilled ones too
        if r.get("id") in res and res[r["id"]]["status"] == "not_filled":
            by_src.setdefault(r.get("source") or "بدون مصدر", dict(n=0, filled=0, win=0, loss=0, open=0, hit=None, avg=None))["n"] += 1
    return dict(items=res, sources=by_src)


# ================================================================== strategy lab
PRESETS = [
    dict(id="p1", name="3 شمعات خضرا ورا بعض", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="green_candles", k=3)], exit=dict(tp=.05, sl=.03, days=10)),
    dict(id="p2", name="اشتري لما RSI يبقى تحت 30", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="rsi_below", x=30)], exit=dict(sl=.07, days=20, cond=[dict(t="rsi_above", x=50)])),
    dict(id="p3", name="التقاطع الذهبي 50 و200", source="كلاسيكية",
         entry=[dict(t="ma_cross_up", a=50, b=200)], exit=dict(sl=.10, cond=[dict(t="ma_cross_down", a=50, b=200)])),
    dict(id="p4", name="اختراق قمة 20 يوم بحجم ضعف المعتاد", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="breakout_high", n=20), dict(t="volume_spike", m=2)], exit=dict(tp=.10, sl=.05, days=20)),
    dict(id="p5", name="ارتداد من حد بولينجر السفلي", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="bb_lower")], exit=dict(sl=.05, days=15, cond=[dict(t="price_above_ma", n=20)])),
    dict(id="p6", name="MACD يعدّي لفوق والسهم فوق 200", source="كلاسيكية",
         entry=[dict(t="macd_cross_up"), dict(t="price_above_ma", n=200)], exit=dict(sl=.07, cond=[dict(t="macd_cross_down")])),
    dict(id="p7", name="اشتري الفجوة لفوق 2%", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="gap_up", p=.02)], exit=dict(tp=.05, sl=.03, days=5)),
    dict(id="p8", name="سهم قريب من قمة السنة (زخم)", source="مشهورة عند المحترفين",
         entry=[dict(t="near_high", p=.03), dict(t="price_above_ma", n=50)], exit=dict(sl=.08, cond=[dict(t="price_below_ma", n=50)])),
    dict(id="p9", name="اشتري السهم اللي وقع 20% في شهر", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="drop_pct", n=21, p=.20)], exit=dict(tp=.10, sl=.10, days=30)),
    dict(id="p10", name="شمعتين حمرا في اتجاه طالع", source="مشهورة على السوشيال ميديا",
         entry=[dict(t="red_candles", k=2), dict(t="price_above_ma", n=200)], exit=dict(tp=.06, sl=.04, days=10)),
]


def _cond(i, c):
    t = c.get("t"); C, O, Hh, L, V = i.c, i.df.Open, i.h, i.l, i.v
    n = int(c.get("n", 20)); x = float(c.get("x", 30)); p = float(c.get("p", .02))
    if t == "price_above_ma": return C > i.sma(n)
    if t == "price_below_ma": return C < i.sma(n)
    if t == "ma_cross_up": a, b = int(c.get("a", 50)), int(c.get("b", 200)); return (i.sma(a) > i.sma(b)) & (i.sma(a).shift() <= i.sma(b).shift())
    if t == "ma_cross_down": a, b = int(c.get("a", 50)), int(c.get("b", 200)); return (i.sma(a) < i.sma(b)) & (i.sma(a).shift() >= i.sma(b).shift())
    if t == "rsi_below": return i.rsi(14) < x
    if t == "rsi_above": return i.rsi(14) > x
    if t == "rsi_cross_up": return (i.rsi(14) > x) & (i.rsi(14).shift() <= x)
    if t == "rsi_cross_down": return (i.rsi(14) < x) & (i.rsi(14).shift() >= x)
    if t == "breakout_high": return C > i.hh(n)
    if t == "breakdown_low": return C < i.ll(n)
    if t == "volume_spike": return V > float(c.get("m", 2)) * i.vavg(20)
    if t in ("green_candles", "red_candles"):
        k = int(c.get("k", 3)); g = (C > O) if t == "green_candles" else (C < O)
        return g.astype(int).rolling(k).sum() == k
    if t == "bb_lower": m, up = i.bb(20, 2.0); return C < 2 * m - up
    if t == "bb_upper": m, up = i.bb(20, 2.0); return C > up
    if t in ("macd_cross_up", "macd_cross_down"):
        m, s = i.macd()
        return ((m > s) & (m.shift() <= s.shift())) if t == "macd_cross_up" else ((m < s) & (m.shift() >= s.shift()))
    if t == "gap_up": return O > Hh.shift() * (1 + p)
    if t == "gap_down": return O < L.shift() * (1 - p)
    if t == "near_high": return C >= Hh.rolling(250).max() * (1 - p)
    if t == "drop_pct": return C.pct_change(n) <= -p
    if t == "rise_pct": return C.pct_change(n) >= p
    return pd.Series(False, C.index)


def _sig(i, conds):
    s = pd.Series(True, i.c.index)
    for c in conds or []:
        s &= _cond(i, c).fillna(False).astype(bool)
    return s.values


def _simulate(i, entry_idx, ex, max_hold=120):
    O, Hh, L, C = i.df.Open.values, i.h.values, i.l.values, i.c.values
    xs = _sig(i, ex.get("cond")) if ex.get("cond") else None
    tp, sl, days = ex.get("tp"), ex.get("sl"), int(ex.get("days") or max_hold)
    trades, busy_until = [], -1
    n = len(C)
    for k in entry_idx:
        if k <= busy_until or k + 1 >= n:
            continue
        e = O[k + 1] if O[k + 1] == O[k + 1] and O[k + 1] > 0 else C[k]
        out_p, j = None, k + 1
        while j < n:
            if sl and L[j] <= e * (1 - sl):
                out_p = min(e * (1 - sl), O[j]) if O[j] == O[j] else e * (1 - sl); break
            if tp and Hh[j] >= e * (1 + tp):
                out_p = max(e * (1 + tp), O[j]) if O[j] == O[j] else e * (1 + tp); break
            if (xs is not None and xs[j]) or j - k >= days:
                out_p = C[j]; break
            j += 1
        if out_p is None:
            break  # still open at the end of data
        trades.append((k, out_p / e - 1 - 2 * COST, j - k))
        busy_until = j
    return trades


def _test(inds, strat, idx_dates):
    from forecast import CRISES
    T, base = [], []
    for s, i in inds.items():
        sig = _sig(i, strat.get("entry"))
        ent = np.where(sig)[0]
        for k, r, d in _simulate(i, ent, strat.get("exit") or {}):
            T.append((i.c.index[k], r, d))
        for k, r, d in _simulate(i, np.arange(250, len(i.c) - 2, 7), strat.get("exit") or {}):
            base.append(r)
    if not T:
        return dict(n=0, verdict="none", text="الاستراتيجية دي مدّتش ولا إشارة في كل التاريخ. ممكن شروطها صعبة أوي.")
    t = pd.DataFrame(T, columns=["date", "r", "d"])
    r, b = t.r.values, float(np.mean(base)) if base else 0.0
    pf = float(r[r > 0].sum() / -r[r < 0].sum()) if (r < 0).any() else None
    last = t[t.date >= t.date.max() - pd.Timedelta(days=365)]
    cr = []
    for name, a, z in CRISES:
        g = t[(t.date >= a) & (t.date <= z)]
        if len(g) >= 3:
            cr.append(dict(name=name, n=int(len(g)), avg=float(g.r.mean())))
    avg, edge, n = float(r.mean()), float(r.mean() - b), int(len(r))
    if n < 30:
        v, txt = "few", f"الإشارات قليلة ({n} صفقة بس)، فالنتيجة مش كفاية علشان نحكم."
    elif avg < 0:
        v, txt = "bad", "الاستراتيجية دي **بتخسّر** في المتوسط على البورصة المصرية."
    elif edge > .005 and (pf or 0) > 1.2:
        v, txt = "good", "الاستراتيجية دي **بتشتغل**: نتيجتها أحسن بوضوح من الدخول العشوائي بنفس طريقة الخروج."
    else:
        v, txt = "random", "الاستراتيجية دي **زي الصدفة**: نتيجتها قريبة من الدخول في أي يوم عشوائي."
    return dict(n=n, win=float((r > 0).mean()), avg=avg, med=float(np.median(r)), pf=pf, days=float(t.d.mean()),
                base=b, edge=edge, per_year=float(n / max(1, (t.date.max() - t.date.min()).days / 365) / max(1, len(inds))),
                last=dict(n=int(len(last)), avg=float(last.r.mean()) if len(last) else None), crises=cr, verdict=v, text=txt)


def run_lab(inds, custom, force=False, log=print):
    strats = PRESETS + [dict(s, custom=True) for s in (custom or [])]
    key = hashlib.md5(json.dumps(strats, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    cache = _jload(os.path.join(STATE, "lab.json"), {})
    fresh = cache.get("key") == key and (dt.date.today() - dt.date.fromisoformat(cache.get("date", "2000-01-01"))).days < 7
    if fresh and not force:
        results = cache["results"]
    else:
        log("معمل الاستراتيجيات: بختبر الاستراتيجيات...")
        results = {s["id"]: _test(inds, s, None) for s in strats}
        _jsave(os.path.join(STATE, "lab.json"), dict(key=key, date=str(dt.date.today()), results=results))
    today = {}
    for s in strats:
        today[s["id"]] = [sym for sym, i in inds.items() if len(i.c) > 210 and _sig(i, s.get("entry"))[-1]][:15]
    return dict(strategies=[dict(s, res=results.get(s["id"]), today=today[s["id"]]) for s in strats])


# ================================================================== news helper
def _gnews(q, days=30, n=15):
    try:
        import feedparser
        url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(f"{q} when:{days}d") + "&hl=ar&gl=EG&ceid=EG:ar"
        f = feedparser.parse(url)
        return [dict(title=e.title, link=e.link, date=e.get("published", "")[:16]) for e in f.entries[:n]]
    except Exception:
        return []


def _match_symbol(title, meta):
    t = title.replace("«", " ").replace("»", " ")
    best = None
    for s, m in meta.items():
        nm = m["name"]
        for cand in {nm, nm.split()[0] if len(nm.split()[0]) > 3 else nm}:
            if cand and cand in t and (best is None or len(cand) > best[1]):
                best = (s, len(cand))
    return best[0] if best else None


# ================================================================== dividends
def dividends(inds, meta, fund, manual, demo=False, log=print):
    cache_p = os.path.join(STATE, "divs.json")
    cache = _jload(cache_p, None)
    if demo:
        rng = np.random.default_rng(11)
        hist = {}
        for s, i in list(inds.items())[:25]:
            idx = i.c.index
            evs = []
            for y in range(5):
                k = len(idx) - 60 - 250 * y
                if k > 30 and rng.random() < .8:
                    pre = float(i.c.iloc[k - 1]); amt = round(pre * rng.uniform(.02, .08), 2)
                    rec = int(rng.integers(3, 90))
                    evs.append(dict(date=str(idx[k].date()), amount=amt, pre=pre, drop=-amt / pre * rng.uniform(.7, 1.1),
                                    runup=float(rng.normal(.02, .03)), recover=rec if rec < 85 else None))
            if evs:
                hist[s] = evs
        cache = dict(date=str(dt.date.today()), hist=hist)
    elif cache is None or (dt.date.today() - dt.date.fromisoformat(cache["date"])).days >= 7:
        hist = {}
        try:
            import yfinance as yf
            for s in inds:
                try:
                    t = yf.Ticker(f"{s}.CA")
                    d = t.dividends
                    if d is None or not len(d):
                        continue
                    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                    d = d[d.index >= pd.Timestamp.today() - pd.DateOffset(years=6)]
                    if not len(d):
                        continue
                    raw = t.history(period="7y", auto_adjust=False)
                    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
                    c = raw.Close
                    evs = []
                    for when, amt in d.items():
                        pos = c.index.searchsorted(when)
                        if pos < 11 or pos >= len(c):
                            continue
                        pre = float(c.iloc[pos - 1])
                        after = c.iloc[pos: pos + 121]
                        rec = np.where(after.values >= pre)[0]
                        evs.append(dict(date=str(when.date()), amount=float(amt), pre=pre,
                                        drop=float(raw.Open.iloc[pos] / pre - 1) if raw.Open.iloc[pos] > 0 else float(c.iloc[pos] / pre - 1),
                                        runup=float(pre / c.iloc[pos - 11] - 1), recover=int(rec[0]) if len(rec) else None))
                    if evs:
                        hist[s] = evs
                except Exception:
                    continue
        except Exception as e:
            log(f"تحذير: مقدرتش أجيب التوزيعات من Yahoo ({e}).")
        cache = dict(date=str(dt.date.today()), hist=hist)
        _jsave(cache_p, cache)
    hist = cache.get("hist", {})
    summary = {}
    today = pd.Timestamp.today()
    for s, evs in hist.items():
        yrs = {e["date"][:4] for e in evs if pd.Timestamp(e["date"]) >= today - pd.DateOffset(years=5)}
        ttm = sum(e["amount"] for e in evs if pd.Timestamp(e["date"]) >= today - pd.DateOffset(years=1))
        recs = [e["recover"] for e in evs if e["recover"] is not None]
        miss = sum(1 for e in evs if e["recover"] is None)
        price = float(inds[s].c.iloc[-1]) if s in inds else None
        summary[s] = dict(years=len(yrs), ttm=ttm, yld=ttm / price if price else None,
                          rec_med=float(np.median(recs)) if recs else None, rec_fail=miss, n=len(evs),
                          runup=float(np.median([e["runup"] for e in evs])), last=evs[-1], events=evs[-6:])
    # upcoming: Yahoo dates + news + manual
    upcoming = []
    for s, evs in (fund.get("events") or {}).items():
        for e in evs:
            if "توزيع" in e["type"]:
                upcoming.append(dict(symbol=s, ex_date=e["date"], amount=None, src="Yahoo"))
    news = [] if demo else _gnews("توزيع كوبون نقدي للسهم البورصة", 30, 25)
    if demo:
        news = [dict(title="«أبوقير للأسمدة» تقرر توزيع كوبون نقدي 2.5 جنيه للسهم", link="", date=str(dt.date.today()))]
    for nw in news:
        s = _match_symbol(nw["title"], meta)
        m = re.search(r"([\d.]+)\s*(جنيه|قرش)", nw["title"].translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")))
        if s and m:
            amt = float(m.group(1)) / (100 if m.group(2) == "قرش" else 1)
            upcoming.append(dict(symbol=s, ex_date=None, amount=amt, src="أخبار", title=nw["title"], link=nw["link"] if nw["link"].startswith("https://") else ""))
    for e in manual or []:
        upcoming.append(dict(symbol=e["symbol"], ex_date=e.get("ex_date"), amount=e.get("amount"), src="إنت", last_buy=e.get("last_buy"), pay_date=e.get("pay_date")))
    seen, up2 = set(), []
    for u in upcoming:
        k = (u["symbol"], u.get("ex_date"), u.get("amount"))
        if k not in seen and (not u.get("ex_date") or u["ex_date"] >= str(dt.date.today())):
            seen.add(k); up2.append(u)
    return dict(summary=summary, upcoming=up2, date=cache.get("date"))


# ================================================================== IPOs / rights issues
def ipos(inds, meta, manual, demo=False):
    news = []
    if demo:
        news = [dict(title="بدء الاكتتاب العام في أسهم شركة تجريبية بسعر 8.5 جنيه للسهم", link="", date=str(dt.date.today()), kind="ipo", price=8.5),
                dict(title="«جهينة» تدعو قدامى المساهمين للاكتتاب في زيادة رأس المال بسعر 10 جنيهات", link="", date=str(dt.date.today()), kind="rights", price=10.0, symbol="JUFO")]
    else:
        for q, kind in (("طرح عام أولي اكتتاب البورصة المصرية", "ipo"), ("اكتتاب زيادة رأس المال قدامى المساهمين", "rights")):
            for nw in _gnews(q, 45, 12):
                t = nw["title"].translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
                m = re.search(r"بسعر\s*([\d.]+)\s*(جنيه|قرش)", t)
                news.append(dict(nw, kind=kind, link=nw["link"] if nw["link"].startswith("https://") else "",
                                 price=(float(m.group(1)) / (100 if m.group(2) == "قرش" else 1)) if m else None,
                                 symbol=_match_symbol(nw["title"], meta)))
    # past listings inside the universe (first price after 2018) -> how they did
    hist = []
    for s, i in inds.items():
        c = i.c
        if c.index[0] > pd.Timestamp("2018-03-01") and len(c) > 70:
            hist.append(dict(symbol=s, name=meta[s]["name"], first=str(c.index[0].date()),
                             d1=float(c.iloc[1] / c.iloc[0] - 1), m1=float(c.iloc[21] / c.iloc[0] - 1), m3=float(c.iloc[63] / c.iloc[0] - 1)))
    return dict(news=news, manual=manual or [], history=hist)


# ================================================================== reminders
def reminders(vault_data, divs, ipo, today=None, save=True):
    today = today or dt.date.today()
    out = []
    z = vault_data.get("zakat") or {}
    if z.get("next_due"):
        dd = (dt.date.fromisoformat(z["next_due"]) - today).days
        if 0 <= dd <= 7:
            out.append(dict(kind="zakat", key="zakat-" + z["next_due"], text=f"ميعاد زكاة مالك بعد {dd} يوم ({z['next_due']}). افتح حاسبة الزكاة في التطبيق."))
    held = {p["symbol"] for p in vault_data.get("portfolio", [])}
    for u in divs.get("upcoming", []):
        d = u.get("last_buy") or u.get("ex_date")
        if d and 0 <= (dt.date.fromisoformat(d) - today).days <= 3:
            who = "معاك" if u["symbol"] in held else "ممكن يكون فرصة"
            out.append(dict(kind="div", key=f"div-{u['symbol']}-{d}", text=f"توزيع {u['symbol']} ({who}): آخر يوم مهم {d}."))
    for m in ipo.get("manual", []):
        d = m.get("end")
        if d and 0 <= (dt.date.fromisoformat(d) - today).days <= 2:
            out.append(dict(kind="ipo", key=f"ipo-{m.get('name')}-{d}", text=f"اكتتاب {m.get('name')} بيقفل يوم {d}."))
    sent = set(_jload(os.path.join(STATE, "reminded.json"), []))
    new = [r for r in out if r["key"] not in sent]
    if save:
        _jsave(os.path.join(STATE, "reminded.json"), sorted(sent | {r["key"] for r in out})[-300:])
    return out, new
