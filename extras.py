"""Company numbers (fundamentals), important dates, replay data for practice, and system health."""
import os, json, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
FUND = os.path.join(ROOT, "state", "fundamentals.json")
HEALTH = os.path.join(ROOT, "state", "health.json")
FIELDS = {"trailingPE": "pe", "priceToBook": "pb", "dividendYield": "dy", "marketCap": "mcap",
          "returnOnEquity": "roe", "profitMargins": "margin", "debtToEquity": "de", "trailingEps": "eps"}


def fundamentals(symbols, demo=False, log=print):
    """Best-effort from Yahoo, refreshed weekly. Missing numbers stay missing."""
    old = json.load(open(FUND, encoding="utf-8")) if os.path.exists(FUND) else None
    if old and (dt.date.today() - dt.date.fromisoformat(old["date"])).days < 7 and not demo:
        return old
    data, events = {}, {}
    if demo:
        rng = np.random.default_rng(5)
        for s in symbols:
            data[s] = dict(pe=float(rng.uniform(4, 25)), pb=float(rng.uniform(.5, 4)), dy=float(rng.uniform(0, .1)),
                           roe=float(rng.uniform(-.05, .35)), margin=float(rng.uniform(-.05, .3)), de=float(rng.uniform(0, 150)))
        today = dt.date.today()
        for s in symbols[:4]:
            events[s] = [dict(type="توزيع أرباح (تاريخ الاستحقاق)", date=str(today + dt.timedelta(days=int(rng.integers(2, 20)))))]
        return dict(date=str(dt.date.today()), data=data, events=events, n=len(data))
    try:
        import yfinance as yf
    except Exception:
        return old or dict(date=str(dt.date.today()), data={}, events={}, n=0)
    for s in symbols:
        try:
            t = yf.Ticker(f"{s}.CA")
            info = t.info or {}
            row = {v: info.get(k) for k, v in FIELDS.items() if isinstance(info.get(k), (int, float))}
            if "dy" in row and row["dy"] > 1:      # some feeds give percent instead of fraction
                row["dy"] = row["dy"] / 100
            if row:
                data[s] = row
            ev = []
            for k, lab in (("exDividendDate", "توزيع أرباح (تاريخ الاستحقاق)"), ("earningsTimestamp", "نتايج أعمال")):
                v = info.get(k)
                if isinstance(v, (int, float)) and v > 0:
                    d = dt.datetime.utcfromtimestamp(v).date()
                    if d >= dt.date.today() - dt.timedelta(days=3):
                        ev.append(dict(type=lab, date=str(d)))
            if ev:
                events[s] = ev
        except Exception:
            continue
    res = dict(date=str(dt.date.today()), data=data, events=events, n=len(data))
    os.makedirs(os.path.dirname(FUND), exist_ok=True)
    json.dump(res, open(FUND, "w", encoding="utf-8"), ensure_ascii=False)
    log(f"أرقام الشركات: لقيت بيانات لـ{len(data)} شركة من {len(symbols)}.")
    return res


def replay_data(inds, df, n=16, bars=700):
    """Closing prices of liquid stocks for the chart-practice game."""
    liq = df[df.liquid].sort_values("rs", ascending=False).symbol.tolist()
    pick = liq[::max(1, len(liq) // n)][:n]
    out = {}
    for s in pick:
        c = inds[s].c.tail(bars)
        out[s] = dict(start=str(c.index[0].date()), c=[round(float(x), 3) for x in c.values])
    return out


def health(run_started, last_date, prices, expected, macro, mk, fc, fund, warnings, problems=None):
    today = dt.date.today()
    lag = np.busday_count(pd.Timestamp(last_date).date(), today, weekmask="Sun Mon Tue Wed Thu") if last_date else None
    checks = []
    add = lambda name, ok, text: checks.append(dict(name=name, ok=bool(ok), text=text))
    add("أسعار الأسهم", lag is not None and lag <= 2, f"آخر سعر بتاريخ {last_date}" + ("" if lag is None or lag <= 2 else f"، يعني متأخر {lag} أيام تداول"))
    missing = sorted(set(expected) - set(prices))
    add("تغطية الأسهم", len(missing) <= len(expected) * .15, f"{len(prices)} سهم من {len(expected)}" + (f". ناقص: {', '.join(missing[:12])}" if missing else ""))
    bad = problems or {}
    add("أسهم سعرها محتاج مراجعة", len(bad) <= max(3, len(prices) * .15), ("مستبعدة من الترشيحات: " + "، ".join(sorted(bad)[:12])) if bad else "مفيش")
    add("الذهب والدولار والبترول", bool(macro) and len(macro) >= 4, f"اتحمّل {len(macro or {})} من 5")
    src = (mk or {}).get("source")
    rlag = np.busday_count(pd.Timestamp(src["date"]).date(), today, weekmask="Sun Mon Tue Wed Thu") if src else None
    add("تقرير ختام الجلسة (EGX70/100/33 والتعاملات)", src and rlag <= 2,
        (f"آخر تقرير: {src['date']}" + (" (المواقع بتنشره بالليل، فبيتقري في تحديث بالليل أو اليوم اللي بعده)" if rlag >= 1 else "")) if src
        else "ملقتش تقرير. المواقع بتنشره بالليل، والتطبيق هيجرب تاني في تحديث الساعة 9:30 بالليل.")
    add("نموذج التوقعات", bool(fc), "شغال" + (" ومعدّي الاختبار" if fc and fc.get("ok") else " (بس مش معدّي اختبار الصدفة)" if fc else ""))
    add("أرقام الشركات", bool(fund and fund.get("n")), f"{(fund or {}).get('n', 0)} شركة")
    h = dict(run_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), seconds=round((dt.datetime.now() - run_started).total_seconds()),
             last_date=last_date, lag=int(lag) if lag is not None else None, checks=checks, warnings=warnings[-15:],
             ok=bool(all(c["ok"] for c in checks[:2])))
    os.makedirs(os.path.dirname(HEALTH), exist_ok=True)
    json.dump(h, open(HEALTH, "w", encoding="utf-8"), ensure_ascii=False)
    return h
