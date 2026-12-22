"""Indicators, strategy library, vectorised backtest and walk-forward selection."""
import itertools
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- indicators
class Ind:
    """Lazy, memoised indicators for one price frame."""
    def __init__(self, df):
        self.df, self.c, self.h, self.l, self.v = df, df.Close, df.High, df.Low, df.Volume
        self._m = {}

    def _get(self, key, fn):
        if key not in self._m:
            self._m[key] = fn()
        return self._m[key]

    def sma(self, n): return self._get(("sma", n), lambda: self.c.rolling(n).mean())
    def ema(self, n): return self._get(("ema", n), lambda: self.c.ewm(span=n, adjust=False).mean())

    def rsi(self, n):
        def f():
            d = self.c.diff()
            up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
            return 100 - 100 / (1 + up / dn.replace(0, np.nan))
        return self._get(("rsi", n), f)

    def atr(self, n=14):
        def f():
            pc = self.c.shift()
            tr = pd.concat([self.h - self.l, (self.h - pc).abs(), (self.l - pc).abs()], axis=1).max(axis=1)
            return tr.ewm(alpha=1 / n, adjust=False).mean()
        return self._get(("atr", n), f)

    def macd(self, f=12, s=26, sig=9):
        def g():
            m = self.ema(f) - self.ema(s)
            return m, m.ewm(span=sig, adjust=False).mean()
        return self._get(("macd", f, s, sig), g)

    def hh(self, n): return self._get(("hh", n), lambda: self.h.rolling(n).max().shift())
    def ll(self, n): return self._get(("ll", n), lambda: self.l.rolling(n).min().shift())
    def roc(self, n): return self._get(("roc", n), lambda: self.c.pct_change(n))
    def vavg(self, n): return self._get(("vavg", n), lambda: self.v.rolling(n).mean())

    def bb(self, n, k):
        def f():
            m, sd = self.c.rolling(n).mean(), self.c.rolling(n).std()
            return m, m + k * sd
        return self._get(("bb", n, k), f)

    def chandelier(self, k, n=22):
        return self._get(("ch", k, n), lambda: self.c.rolling(n).max() - k * self.atr())


def xup(a, b): return (a > b) & (a.shift() <= b.shift())
def xdn(a, b): return (a < b) & (a.shift() >= b.shift())


# ---------------------------------------------------------------- strategies
# each returns (entry, exit) boolean Series; long-only, daily bars.
def s_sma_cross(i, fast, slow):
    return xup(i.sma(fast), i.sma(slow)), xdn(i.sma(fast), i.sma(slow))

def s_ema_ribbon(i, a, b, c):
    up = (i.ema(a) > i.ema(b)) & (i.ema(b) > i.ema(c))
    return up & ~up.shift(fill_value=False), i.ema(a) < i.ema(b)

def s_pullback(i, trend, lvl):
    return (i.c > i.sma(trend)) & (i.rsi(2) < lvl), (i.rsi(2) > 70) | (i.c < i.sma(trend))

def s_rsi_rev(i, lo, hi):
    return xup(i.rsi(14), pd.Series(lo, i.c.index)), i.rsi(14) > hi

def s_macd(i, trend):
    m, s = i.macd()
    filt = i.c > i.sma(trend) if trend else True
    return xup(m, s) & filt, xdn(m, s)

def s_donchian(i, n, m):
    return i.c > i.hh(n), i.c < i.ll(m)

def s_bollinger(i, n, k):
    mid, up = i.bb(n, k)
    return xup(i.c, up), i.c < mid

def s_momentum(i, look, ma):
    return (i.roc(look) > 0.10) & xup(i.c, i.sma(ma)), i.c < i.sma(ma)

def s_vol_break(i, n, mult):
    vol_ok = (i.v > mult * i.vavg(20)) if i.v.notna().any() else True
    return (i.c > i.hh(n)) & vol_ok, i.c < i.sma(20)


STRATS = {
    "sma_cross":   (s_sma_cross, "تقاطع متوسطات", {"fast": [10, 20, 50], "slow": [50, 100, 200]}),
    "ema_ribbon":  (s_ema_ribbon, "ترتيب المتوسطات الأسية", {"a": [8, 10], "b": [21, 30], "c": [55, 100]}),
    "pullback":    (s_pullback, "شراء التصحيح في اتجاه صاعد", {"trend": [100, 200], "lvl": [5, 10, 20]}),
    "rsi_rev":     (s_rsi_rev, "ارتداد RSI من التشبع البيعي", {"lo": [25, 30, 35], "hi": [55, 65, 75]}),
    "macd":        (s_macd, "تقاطع MACD", {"trend": [0, 100, 200]}),
    "donchian":    (s_donchian, "اختراق قناة دونشيان", {"n": [20, 55], "m": [10, 20]}),
    "bollinger":   (s_bollinger, "اختراق بولنجر", {"n": [20, 30], "k": [2.0, 2.5]}),
    "momentum":    (s_momentum, "الزخم (Momentum)", {"look": [63, 126], "ma": [20, 50]}),
    "vol_break":   (s_vol_break, "اختراق بحجم تداول عالي", {"n": [20, 55], "mult": [1.5, 2.0]}),
}


def grid(space):
    keys = list(space)
    for vals in itertools.product(*space.values()):
        p = dict(zip(keys, vals))
        if "fast" in p and p["fast"] >= p["slow"]:
            continue
        if "a" in p and not (p["a"] < p["b"] < p["c"]):
            continue
        yield p


# ---------------------------------------------------------------- backtest
def state(i, name, params, stop_k):
    """1 = holding after today's close, 0 = flat. Exit wins over entry."""
    fn = STRATS[name][0]
    en, ex = fn(i, **params)
    en = pd.Series(en, i.c.index).fillna(False).astype(bool)
    ex = pd.Series(ex, i.c.index).fillna(False).astype(bool)
    if stop_k:
        ex = ex | (i.c < i.chandelier(stop_k))
    raw = pd.Series(np.where(ex, 0.0, np.where(en, 1.0, np.nan)), i.c.index)
    return raw.ffill().fillna(0.0)


def daily_returns(i, st, cost):
    held = st.shift().fillna(0.0)            # trade on next day
    r = i.c.pct_change().fillna(0.0) * held - cost * held.diff().abs().fillna(0.0)
    return r, held


def trade_list(r, held):
    ids = (held.diff().fillna(held) > 0).cumsum() * (held > 0)
    t = (1 + r[ids > 0]).groupby(ids[ids > 0]).prod() - 1
    return t.values


def metrics(r, trades=None, exposure=None):
    r = r.dropna()
    if len(r) < 20:
        return None
    eq = (1 + r).cumprod()
    yrs = len(r) / 250
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    dd = float((eq / eq.cummax() - 1).min())
    sd = r.std()
    m = {"cagr": cagr, "total": eq.iloc[-1] - 1, "maxdd": dd,
         "sharpe": (r.mean() / sd * np.sqrt(250)) if sd > 0 else 0.0}
    if trades is not None:
        t = np.asarray(trades)
        m.update(trades=len(t), win=float((t > 0).mean()) if len(t) else 0.0,
                 avg_trade=float(t.mean()) if len(t) else 0.0,
                 pf=float(t[t > 0].sum() / -t[t < 0].sum()) if (t < 0).any() else float("inf") if len(t) else 0.0)
    if exposure is not None:
        m["exposure"] = exposure
    m["score"] = cagr / max(-dd, 0.05) * min(1.0, (m.get("trades", 20) or 0) / 20)
    return m


def portfolio_run(inds, name, params, cost, stop_k, start=None, end=None):
    """Equal weight across all stocks that are in a position each day (cash when none)."""
    R, H, T = [], [], []
    for i in inds.values():
        st = state(i, name, params, stop_k)
        r, h = daily_returns(i, st, cost)
        r, h = r.loc[start:end], h.loc[start:end]
        R.append(r); H.append(h); T.extend(trade_list(r, h))
    if not R:
        return None
    R = pd.concat(R, axis=1).fillna(0.0)
    H = pd.concat(H, axis=1).fillna(0.0)
    n = H.sum(axis=1)
    port = (R.sum(axis=1) / n.where(n > 0, 1.0))
    return metrics(port, T, float(H.values.mean())), port


def buy_hold(inds, start=None, end=None):
    R = pd.concat([i.c.pct_change().loc[start:end] for i in inds.values()], axis=1)
    return metrics(R.mean(axis=1).fillna(0.0))


def walk_forward(inds, cost, stop_k, test_days, log=print):
    """Pick best params per strategy on the training period, then score on unseen last `test_days`."""
    dates = sorted(set().union(*[i.c.index for i in inds.values()]))
    split = dates[-test_days] if len(dates) > test_days + 300 else dates[len(dates) // 2]
    train_end = dates[dates.index(split) - 1]
    rows = []
    for name, (_, label, space) in STRATS.items():
        best, best_p = None, None
        for p in grid(space):
            res = portfolio_run(inds, name, p, cost, stop_k, end=train_end)
            if res and res[0] and (best is None or res[0]["score"] > best["score"]):
                best, best_p = res[0], p
        if best is None:
            continue
        test = portfolio_run(inds, name, best_p, cost, stop_k, start=split)
        if not test or not test[0]:
            continue
        rows.append({"name": name, "label": label, "params": best_p, "train": best, "test": test[0],
                     "equity": [round(x, 4) for x in (1 + test[1]).cumprod().iloc[::5].tolist()]})
        log(f"  {label}: تدريب {best['cagr']:.1%} سنوياً | اختبار {test[0]['cagr']:.1%}")
    rows.sort(key=lambda x: x["test"]["score"], reverse=True)
    return {"split": str(split.date()), "strategies": rows,
            "bench_train": buy_hold(inds, end=train_end), "bench_test": buy_hold(inds, start=split)}
