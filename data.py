"""Price data: Yahoo Finance (EGX tickers end with .CA), cached as CSV.
A file in data/manual/SYMBOL.csv (Date,Open,High,Low,Close,Volume) overrides Yahoo,
so you can drop in exports from your broker or TradingView for better data."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "prices")
MANUAL = os.path.join(ROOT, "data", "manual")
COLS = ["Open", "High", "Low", "Close", "Volume"]


def _clean(df):
    df = df[[c for c in COLS if c in df.columns]].copy()
    if "Volume" not in df:
        df["Volume"] = np.nan
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _read(path):
    return _clean(pd.read_csv(path, index_col=0, parse_dates=True))


def cairo_now():
    from zoneinfo import ZoneInfo
    return pd.Timestamp.now(tz=ZoneInfo("Africa/Cairo"))


def drop_open_session(df, now=None):
    """Before 15:00 Cairo, today's bar is still moving (or late): it is not a close, so it is not used."""
    now = now or cairo_now()
    if len(df) and df.index[-1].date() == now.date() and now.hour < 15:
        return df.iloc[:-1]
    return df


def history_changed(old, new, tol=.004):
    """The provider re-adjusts the WHOLE history after a split or dividend. If the overlap no longer matches
    the saved copy, gluing them together would create a fake crash. Returns new/old ratio, or None if they agree."""
    j = pd.concat([old.Close, new.Close], axis=1, keys=["o", "n"]).dropna().iloc[:-1]   # last saved bar may be partial
    if len(j) < 2:
        return None
    r = float((j.n / j.o).median())
    return r if abs(r - 1) > tol else None


def quality(d, market_days):
    """lag = market sessions since the stock last really traded; jump = date of an impossible one-day move."""
    traded = d[~(d.Volume.fillna(1) <= 0)]
    last = traded.index[-1] if len(traded) else d.index[0]
    ch = d.Close.pct_change().tail(250).abs()
    return dict(lag=int((market_days > last).sum()), jump=str(ch.idxmax().date()) if len(ch) and ch.max() > .35 else None)


def market_days(prices):
    n = pd.concat([d.Close.notna() & ~(d.Volume.fillna(1) <= 0) for d in prices.values()], axis=1).fillna(False).sum(axis=1).sort_index()
    return n.index[n >= max(2, .4 * len(prices))]


def load_prices(symbols, years=6, log=print):
    os.makedirs(CACHE, exist_ok=True)
    out, need = {}, []
    for s in symbols:
        m = os.path.join(MANUAL, f"{s}.csv")
        if os.path.exists(m):
            out[s] = _read(m)
        else:
            need.append(s)
    if need:
        cached = {s: _read(os.path.join(CACHE, f"{s}.csv")) for s in need
                  if os.path.exists(os.path.join(CACHE, f"{s}.csv"))}
        # incremental: only fetch recent days for symbols already cached
        start_full = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
        mark = os.path.join(CACHE, "_full_refresh.txt")      # whole history again every two weeks, so errors cannot pile up
        try:
            fresh = (pd.Timestamp.today() - pd.Timestamp(open(mark).read().strip())).days < 14
        except Exception:
            fresh = False
        recent = [s for s in need if fresh and s in cached and len(cached[s]) > 100
                  and cached[s].index[-1] >= pd.Timestamp.today() - pd.Timedelta(days=12)]      # refetch after a long gap
        full = [s for s in need if s not in recent]
        fetched = {}
        try:
            import yfinance as yf
            def grab(group, start):
                if not group:
                    return
                raw = yf.download([f"{s}.CA" for s in group], start=start, auto_adjust=True,
                                  group_by="ticker", progress=False, threads=True)
                for s in group:
                    try:
                        df = raw[f"{s}.CA"] if len(group) > 1 or isinstance(raw.columns, pd.MultiIndex) else raw
                        df = _clean(df)
                        if len(df):
                            fetched[s] = df
                    except Exception:
                        pass
            grab(full, start_full)
            if not fresh:
                for s in full:                               # replace, do not glue
                    if s in fetched and len(fetched[s]) > 100:
                        cached.pop(s, None)
                if len(fetched) >= .7 * len(full):
                    open(mark, "w").write(str(pd.Timestamp.today().date()))
            grab(recent, (pd.Timestamp.today() - pd.Timedelta(days=20)).strftime("%Y-%m-%d"))
            moved = {s: r for s in recent if s in fetched for r in [history_changed(cached[s], fetched[s])] if r}
            if moved:                                     # split / dividend: take the whole history again
                short = {s: fetched.pop(s) for s in moved}
                grab(list(moved), start_full)
                for s, r in moved.items():
                    if s in fetched and len(fetched[s]) > 100:
                        cached.pop(s)
                    else:                                 # full download failed: rescale the saved copy instead
                        c = cached[s].copy(); c[["Open", "High", "Low", "Close"]] *= r
                        cached[s], fetched[s] = c, short[s]
        except Exception as e:
            log(f"تحذير: فشل تحميل البيانات من Yahoo ({e}) — هستخدم البيانات المحفوظة.")
        for s in need:
            df = cached.get(s)
            if s in fetched:
                df = fetched[s] if df is None else pd.concat([df, fetched[s]])
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_csv(os.path.join(CACHE, f"{s}.csv"))
            if df is not None and len(df):
                df = drop_open_session(df)
                out[s] = df
    missing = [s for s in symbols if s not in out or len(out[s]) < 120]
    if missing:
        log(f"أسهم مفيش لها بيانات كافية (اتشالت): {', '.join(missing)}")
    return {s: d for s, d in out.items() if len(d) >= 120}


def demo_prices(symbols, days=2300, seed=7):
    """Synthetic data for testing without internet."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    out = {}
    for i, s in enumerate(symbols):
        drift = rng.normal(0.0004, 0.0006)
        regime = np.sin(np.arange(days) / rng.uniform(60, 200)) * 0.0015
        r = rng.normal(drift + regime, rng.uniform(0.012, 0.028))
        c = 10 * np.exp(np.cumsum(r))
        h = c * (1 + np.abs(rng.normal(0, 0.008, days)))
        l = c * (1 - np.abs(rng.normal(0, 0.008, days)))
        o = np.r_[c[0], c[:-1]]
        v = rng.lognormal(13.5, 0.6, days)
        out[s] = pd.DataFrame({"Open": o, "High": np.maximum(h, o), "Low": np.minimum(l, o),
                               "Close": c, "Volume": v}, index=idx)
    return out
