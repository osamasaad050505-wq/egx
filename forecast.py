"""Probability forecast: chance each stock rises (>+3%) or falls (<-3%) over the next ~month (21 sessions).
- Learns from all EGX history incl. crises (COVID 2020, Ukraine war + EGP devaluations 2022-2024, Gaza war).
- Market-stress features (volatility, drawdown, USD/EGP jumps, gold) let it behave differently in crises.
- Honest validation: trained on the past, tested on a year it never saw, and separately on each crisis.
  If it isn't clearly better than chance, it says so and the app doesn't use it."""
import os, json, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(ROOT, "state", "forecast_eval.json")
H = 21          # horizon (sessions)
TH = 0.03       # +-3% defines up / down
CRISES = [("كورونا", "2020-02-23", "2020-05-31"),
          ("حرب أوكرانيا وتخفيض الجنيه (مارس 2022)", "2022-02-24", "2022-05-31"),
          ("تعويم أكتوبر 2022 ويناير 2023", "2022-10-27", "2023-02-28"),
          ("حرب غزة", "2023-10-07", "2023-12-15"),
          ("تحرير سعر الصرف (مارس 2024)", "2024-03-06", "2024-05-15")]
FEATS = ["t50", "t200", "r5", "r21", "r63", "r126", "rsi", "vol20", "volx", "hi", "rs", "sec",
         "breadth", "m21", "mvol", "mdd", "usd21", "usd63", "gold21", "oil21", "stress"]


def build_frame(inds, meta, macro):
    C = pd.concat({s: i.c for s, i in inds.items()}, axis=1).sort_index()
    V = pd.concat({s: i.v for s, i in inds.items()}, axis=1).reindex(C.index)
    R = C.pct_change(fill_method=None)
    mkt = R.mean(axis=1).fillna(0)
    midx = (1 + mkt).cumprod()
    sma50, sma200 = C.rolling(50).mean(), C.rolling(200).mean()
    mk = pd.DataFrame(index=C.index)
    mk["breadth"] = (C > sma50).sum(axis=1) / C.notna().sum(axis=1).clip(lower=1)
    mk["m21"] = midx.pct_change(21)
    mk["mvol"] = mkt.rolling(20).std()
    mk["mdd"] = midx / midx.cummax() - 1
    usd = macro.get("USD"); gold = macro.get("GOLD"); oil = macro.get("BRENT")
    mk["usd21"] = usd.reindex(C.index, method="ffill").pct_change(21) if usd is not None else 0.0
    mk["usd63"] = usd.reindex(C.index, method="ffill").pct_change(63) if usd is not None else 0.0
    mk["gold21"] = gold.reindex(C.index, method="ffill").pct_change(21) if gold is not None else 0.0
    mk["oil21"] = oil.reindex(C.index, method="ffill").pct_change(21) if oil is not None else 0.0
    mk = mk.fillna(0)
    # market stress index 0..1 (volatility, drawdown, currency shock, oil crash = global crisis)
    parts_s = [mk.mvol.rank(pct=True), (-mk.mdd).rank(pct=True), mk.usd21.abs().rank(pct=True)]
    if oil is not None:
        parts_s.append((-mk.oil21).rank(pct=True))
    mk["stress"] = pd.concat(parts_s, axis=1).mean(axis=1)
    rs = C.pct_change(63, fill_method=None).rank(axis=1, pct=True)
    sectors = pd.Series({s: meta[s]["sector"] for s in C.columns})
    sec = rs.T.groupby(sectors).transform("mean").T
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    parts = {"t50": C / sma50 - 1, "t200": C / sma200 - 1, "r5": C.pct_change(5, fill_method=None),
             "r21": C.pct_change(21, fill_method=None), "r63": C.pct_change(63, fill_method=None),
             "r126": C.pct_change(126, fill_method=None), "rsi": rsi, "vol20": R.rolling(20).std(),
             "volx": np.log((V / V.rolling(20).mean()).replace(0, np.nan)), "hi": C / C.rolling(250).max() - 1,
             "rs": rs, "sec": sec}
    long = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
    long.index.names = ["date", "symbol"]
    long = long.join(mk, on="date")
    fwd = (C.shift(-H) / C - 1).stack(future_stack=True)
    long["fwd"] = fwd
    long["fwd5"] = (C.shift(-5) / C - 1).stack(future_stack=True)
    long["fwd10"] = (C.shift(-10) / C - 1).stack(future_stack=True)
    long["y"] = np.where(long.fwd > TH, 2, np.where(long.fwd < -TH, 0, 1))
    long.loc[long.fwd.isna(), "y"] = -1
    long = long.dropna(subset=["t200", "r126", "rsi", "vol20"])
    return long, mk, midx


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=80,
                                          l2_regularization=1.0, random_state=0)


def evaluate_block(train, test):
    if len(train) < 3000 or len(test) < 200 or train.y.nunique() < 3:
        return None
    m = model().fit(train[FEATS], train.y)
    p = m.predict_proba(test[FEATS])
    t = test.assign(pu=p[:, 2], pd_=p[:, 0])
    top = t.groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(max(1, len(g) // 10), "pu"))
    bot = t.groupby(level="date", group_keys=False).apply(lambda g: g.nlargest(max(1, len(g) // 10), "pd_"))
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(t.y == 2, t.pu))
    except Exception:
        auc = None
    return dict(n=int(len(t)), all=float(t.fwd.mean()), top=float(top.fwd.mean()), bot=float(bot.fwd.mean()),
                hit_all=float((t.fwd > 0).mean()), hit_top=float((top.fwd > 0).mean()), auc=auc)


def validate(df, log=print):
    lab = df[df.y >= 0]
    dates = lab.index.get_level_values("date").unique().sort_values()
    if len(dates) < 600:
        return None
    test_start = dates[-250]
    emb = dates[max(0, list(dates).index(test_start) - H)]
    main = evaluate_block(lab[lab.index.get_level_values("date") < emb], lab[lab.index.get_level_values("date") >= test_start])
    crises = []
    for name, a, b in CRISES:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        d = lab.index.get_level_values("date")
        r = evaluate_block(lab[d < a - pd.Timedelta(days=35)], lab[(d >= a) & (d <= b)])
        if r:
            crises.append(dict(name=name, **r))
    ok = bool(main and main["top"] - main["all"] > .005 and (main["auc"] or 0) > .53 and main["bot"] < main["all"])
    res = dict(date=str(dt.date.today()), main=main, crises=crises, ok=ok,
               text=("النموذج أحسن من الصدفة: الأسهم اللي رجّح صعودها في السنة اللي ماشافهاش عملت أحسن من المتوسط، "
                     "واللي رجّح نزولها عملت أسوأ." if ok else
                     "النموذج حاليًا مش أحسن من الصدفة بوضوح، فالتطبيق مش هيعتمد عليه في النصايح. وهيعيد التجربة كل أسبوع."))
    log("  التوقعات: " + res["text"])
    return res


def stress_now(mk, midx):
    s = mk.stress
    cur = float(s.iloc[-1])
    lvl = "أزمة" if cur > .85 else "متوتر" if cur > .6 else "عادي"
    fwd = midx.shift(-H) / midx - 1
    sim = fwd[(s - cur).abs() < .07].dropna()
    near = None
    best = 9
    vec = mk[["mvol", "mdd", "usd21", "oil21"]]
    z = (vec - vec.mean()) / vec.std()
    for name, a, b in CRISES:
        w = z.loc[a:b]
        if len(w):
            dist = float(np.sqrt(((z.iloc[-1] - w.mean()) ** 2).sum()))
            if dist < best:
                best, near = dist, name
    return dict(value=cur, level=lvl, mvol=float(mk.mvol.iloc[-1]), mdd=float(mk.mdd.iloc[-1]), usd21=float(mk.usd21.iloc[-1]),
                oil21=float(mk.oil21.iloc[-1]),
                after=dict(n=int(len(sim)), avg=float(sim.mean()) if len(sim) else None, up=float((sim > 0).mean()) if len(sim) else None,
                           worst=float(sim.min()) if len(sim) else None),
                nearest=near if best < 1.5 else None, similarity=("قوي" if best < .7 else "متوسط") if best < 1.5 else None)


def drivers(row, up=True):
    out = []
    if up:
        if row.t200 > 0 and row.t50 > 0: out.append("اتجاهه طالع")
        if row.rs > .8: out.append("من أقوى أسهم السوق في 3 شهور")
        if row.sec > .65: out.append("قطاعه قوي")
        if row.rsi < 40 and row.t200 > 0: out.append("في تصحيح جوه اتجاه طالع")
        if row.volx > .4: out.append("حجم التداول أعلى من المعتاد")
        if row.hi > -.05: out.append("قريب من قمة السنة")
    else:
        if row.t200 < 0 and row.t50 < 0: out.append("اتجاهه نازل")
        if row.rs < .25: out.append("من أضعف أسهم السوق")
        if row.sec < .35: out.append("قطاعه ضعيف")
        if row.rsi > 75: out.append("طلع كتير بسرعة")
        if row.r21 > .2: out.append("طلع أكتر من 20% في شهر")
        if row.hi < -.3: out.append("بعيد جدًا عن قمته")
    return out[:3] or (["مجموعة إشارات مع بعض"])


TM_FEATS = ["t50", "t200", "r21", "r63", "rsi", "vol20", "rs", "hi", "stress"]


def _stats(g):
    f = g.fwd.values
    return dict(n=int(len(g)), avg5=float(g.fwd5.mean()), avg10=float(g.fwd10.mean()), avg21=float(f.mean()),
                up21=float((f > 0).mean()), best=float(f.max()), worst=float(f.min()), med=float(np.median(f)))


def time_machine(df, meta):
    """For each stock: past moments that looked like today (same stock, and across the market) and what followed."""
    lab = df[(df.y >= 0) & df.fwd5.notna() & df.fwd10.notna()].dropna(subset=TM_FEATS)
    if lab.empty:
        return {}
    mu, sd = lab[TM_FEATS].mean(), lab[TM_FEATS].std().replace(0, 1)
    X = ((lab[TM_FEATS] - mu) / sd).values
    last = df.index.get_level_values("date").max()
    today = df.xs(last, level="date").dropna(subset=TM_FEATS)
    syms = lab.index.get_level_values("symbol").values
    dates = lab.index.get_level_values("date")
    out = {}
    for s, row in today.iterrows():
        q = ((row[TM_FEATS] - mu) / sd).values.astype(float)
        d = np.sqrt(((X - q) ** 2).sum(axis=1))
        # same stock: nearest moments, at least 10 sessions apart so one episode isn't counted many times
        own_idx = np.where(syms == s)[0]
        picked, used = [], []
        for i in own_idx[np.argsort(d[own_idx])]:
            if d[i] > 2.5 or len(picked) >= 25:
                break
            if all(abs((dates[i] - u).days) > 14 for u in used):
                picked.append(i); used.append(dates[i])
        own = lab.iloc[picked]
        mk = lab.iloc[np.argsort(d)[:400]]
        mk = mk[d[np.argsort(d)[:400]] < 2.0]
        o = _stats(own) if len(own) >= 5 else None
        if o:
            o["cases"] = [dict(date=str(dd.date()), r=round(float(r), 3)) for dd, r in
                          sorted(zip(own.index.get_level_values("date"), own.fwd), key=lambda x: x[0], reverse=True)]
        out[s] = dict(own=o, mkt=_stats(mk) if len(mk) >= 30 else None,
                      now=dict(t200=float(row.t200), r63=float(row.r63), rsi=float(row.rsi), stress=float(row.stress)))
    return out


def run(inds, meta, macro, force_eval=False, log=print):
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401 (fail early if missing)
    df, mk, midx = build_frame(inds, meta, macro)
    ev = None
    if os.path.exists(EVAL) and not force_eval:
        ev = json.load(open(EVAL, encoding="utf-8"))
        if (dt.date.today() - dt.date.fromisoformat(ev["date"])).days >= 7:
            ev = None
    if ev is None:
        log("بختبر نموذج التوقعات (ده بياخد شوية)...")
        ev = validate(df, log)
        if ev:
            json.dump(ev, open(EVAL, "w", encoding="utf-8"), ensure_ascii=False)
    lab = df[df.y >= 0]
    m = model().fit(lab[FEATS], lab.y)
    last = df.index.get_level_values("date").max()
    today = df.xs(last, level="date")
    p = m.predict_proba(today[FEATS])
    today = today.assign(pu=p[:, 2], pdn=p[:, 0])
    base_up, base_dn = float((lab.y == 2).mean()), float((lab.y == 0).mean())
    rows = lambda d, col, up: [dict(symbol=s, name=meta[s]["name"], sector=meta[s]["sector"], sharia=meta[s]["sharia"],
                                    p=float(r[col]), why=drivers(r, up)) for s, r in d.iterrows()]
    try:
        tm = time_machine(df, meta)
    except Exception as ex:
        log(f"آلة الزمن فشلت: {ex}"); tm = {}
    return dict(tm=tm, eval=ev, ok=bool(ev and ev.get("ok")), date=str(last.date()), base_up=base_up, base_dn=base_dn,
                stress=stress_now(mk, midx),
                up=rows(today.nlargest(10, "pu"), "pu", True), down=rows(today.nlargest(10, "pdn"), "pdn", False),
                probs={s: [round(float(r.pu), 3), round(float(r.pdn), 3)] for s, r in today.iterrows()},
                horizon=H, th=TH)
