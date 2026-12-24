"""EGX personal scanner — builds the encrypted data for the phone app.
python main.py            normal run (real data)
python main.py --optimize force re-selection of strategies
python main.py --demo     synthetic data (test without internet; uses APP_PIN=demo1234 if unset)
"""
import argparse, json, math, os, sys, datetime as dt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_prices, demo_prices, market_days, quality, ROOT
from engine import Ind, state, daily_returns, trade_list, metrics, walk_forward
from vault import Vault
from notify import send_telegram, fetch_news
from bot import process_commands
import market
import advisor
from advisor import px
import forecast
import extras
import features

STATE = os.path.join(ROOT, "state")
SIGLOG = os.path.join(STATE, "signals_log.csv")
SWING = {"pullback", "rsi_rev", "bollinger", "vol_break"}
PROFILES = {"حذر": dict(risk_per_trade=0.005, max_positions=6, stop_atr_mult=3.0, mode="long"),
            "متوسط": dict(risk_per_trade=0.01, max_positions=5, stop_atr_mult=2.5, mode="weekly"),
            "جريء": dict(risk_per_trade=0.015, max_positions=4, stop_atr_mult=2.0, mode="swing")}
MODE_AR = {"swing": "مضاربة (أيام)", "weekly": "أسبوعي (أسابيع)", "long": "استثمار طويل"}


def clean(x):
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return None
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return clean(x.item())
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def jdump(o, path):
    json.dump(clean(o), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def weekly(df):
    w = df.resample("W-THU").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    w = w.dropna(subset=["Close"])
    return w[w.index <= df.index[-1]]          # finished weeks only: half a week is not a weekly signal


def get_leaderboard(tag, inds, cfg, test_days, force, log, allowed=None):
    path = os.path.join(STATE, f"leaderboard_{tag}.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
    if old and old.get("v") == 2 and not force and (dt.date.today() - dt.date.fromisoformat(old["date"])).days < cfg["reoptimize_every_days"]:
        return old, None
    log(f"بختار أفضل الاستراتيجيات ({tag})...")
    lb = walk_forward(inds, cfg["cost_per_side"] + cfg.get("slippage_per_side", 0), cfg["stop_atr_mult"], test_days, log, allowed, cfg["bank_rate"])
    lb["date"] = str(dt.date.today())
    change = None
    if old and old.get("v") == 2:
        a, b = ([s["name"] for s in x["strategies"] if s.get("used")] for x in (old, lb))
        if a != b:
            change = "اتغيرت استراتيجيات وضع " + MODE_AR.get(tag, tag) + ": " + \
                     ("، ".join(s["label"] for s in lb["strategies"] if s.get("used")) or "مفيش استراتيجية معدّية الاختيار دلوقتي")
    jdump(lb, path)
    return clean(lb), change


def reasons(i, r, sec_rank, top_used, cfg):
    c, out = i.c.iloc[-1], []
    if r["above50"] and r["above200"]:
        out.append("السهم في اتجاه صاعد: سعره فوق متوسط آخر 50 و200 يوم.")
    elif r["above50"]:
        out.append("السهم بدأ يتحسن: سعره فوق متوسط آخر 50 يوم.")
    if r["rs"] is not None and r["rs"] >= 0.7:
        out.append(f"أقوى من {r['rs']:.0%} من أسهم البورصة في آخر 3 شهور.")
    if r["rsi"] < 35:
        out.append("نزل كتير الأيام اللي فاتت، وغالبًا ممكن يرتد (مؤشر RSI منخفض).")
    elif r["rsi"] > 70:
        out.append("طالع بقوة، بس ممكن يهدى شوية الأول (مؤشر RSI عالي)، فمتستعجلش.")
    v, va = i.v.iloc[-1], i.vavg(20).iloc[-1]
    if v == v and va == va and va > 0 and v > 1.5 * va:
        out.append(f"حجم التداول النهارده أكبر من المعتاد بـ{v / va:.1f} مرة، يعني فيه اهتمام بالسهم.")
    if r["from_hi"] > -0.05:
        out.append("قريب من أعلى سعر وصله السنة دي، وممكن يكسره ويطلع.")
    for s in top_used:
        if s["label"] in r["agree"]:
            w = s["test"].get("win")
            out.append(f"استراتيجية «{s['label']}» بتقول اشتري، والاستراتيجية دي كسبت في "
                       f"{(w or 0):.0%} من صفقاتها في آخر سنة.")
    if sec_rank.get(r["sector"], 99) < 3:
        out.append(f"قطاع {r['sector']} من أقوى 3 قطاعات في البورصة دلوقتي.")
    out.append(f"لو نزل لسعر الحماية {px(r['stop'])} هتخسر حوالي {1 - r['stop'] / c:.1%} من السعر. ولو فتح تحته، الخسارة ممكن تزيد.")
    return out


def scan(inds, meta, lb, cfg, fresh_max=2, rs_n=63, problems=()):
    top = [s for s in lb["strategies"] if s.get("used")]          # none good enough -> no signals at all
    wsum = sum(max(s["val"]["score"], 0.01) for s in top) or 1
    rs = pd.Series({k: i.roc(rs_n).iloc[-1] for k, i in inds.items()}).rank(pct=True)
    rows = []
    for sym, i in inds.items():
        c = float(i.c.iloc[-1])
        val = (i.c * i.v).rolling(20).mean().iloc[-1]
        agree, fresh, score = [], 99, 0.0
        for s in top:
            st = state(i, s["name"], s["params"], cfg["stop_atr_mult"])
            if st.iloc[-1] == 1:
                agree.append(s["label"]); fresh = min(fresh, int((st[::-1] == 1).cumprod().sum()) - 1)
                score += max(s["val"]["score"], 0.01) / wsum
        stop = float(i.chandelier(cfg["stop_atr_mult"]).iloc[-1])
        stop = stop if stop < c else c - 2 * float(i.atr().iloc[-1])
        risk = c - stop
        qty = int(cfg["capital"] * cfg["risk_per_trade"] / risk) if risk > 0 else 0
        qty = min(qty, int(cfg["capital"] / cfg["max_positions"] / c))
        rows.append(dict(symbol=sym, name=meta[sym]["name"], sector=meta[sym]["sector"], sharia=meta[sym]["sharia"],
                         close=c, chg=float(i.c.pct_change().iloc[-1]), rsi=float(i.rsi(14).iloc[-1]),
                         rs=float(rs.get(sym, np.nan)), from_hi=c / i.h.tail(250).max() - 1,
                         liquid=bool(np.isnan(val) or val >= cfg["min_value_traded"]),
                         agree=agree, fresh=fresh if agree else None,
                         score=score + 0.3 * float(rs.get(sym, 0) or 0) + (0.2 if agree and fresh <= 1 else 0),
                         stop=stop, target=c + 2 * risk, qty=qty,
                         above50=bool(c > i.sma(50).iloc[-1]), above200=bool(c > i.sma(200).iloc[-1]),
                         volx=float(i.v.iloc[-1] / i.vavg(20).iloc[-1]) if i.vavg(20).iloc[-1] > 0 else None,
                         chg5=float(i.c.pct_change(5).iloc[-1])))
    df = pd.DataFrame(rows)
    df["bad"] = df.symbol.isin(list(problems))
    fr = pd.to_numeric(df.fresh)
    pool = df[df.liquid & ~df.bad & fr.notna() & (fr <= fresh_max)]
    if cfg["sharia_only"]:
        pool = pool[pool.sharia]
    return df, pool.sort_values("score", ascending=False).head(cfg["max_picks"]), top


def sectors(df):
    g = df.groupby("sector").agg(ret=("rs", "mean"), up=("above50", "mean"), n=("symbol", "count"))
    g["score"] = g.ret + g.up
    g = g.sort_values("score", ascending=False)
    return [dict(sector=k, strength=float(r.score / 2), up=float(r.up), n=int(r.n)) for k, r in g.iterrows()]


def long_plan(inds, df, cfg, amount):
    rows = []
    for _, r in df[df.liquid & ~df.bad & df.above200].iterrows():
        i = inds[r.symbol]
        if cfg["sharia_only"] and not r.sharia:
            continue
        rows.append((r.symbol, i.roc(126).iloc[-1], i.c.pct_change().tail(60).std()))
    if not rows:
        return []
    t = pd.DataFrame(rows, columns=["symbol", "mom", "vol"]).dropna()
    t["score"] = t.mom.rank(pct=True) + (-t.vol).rank(pct=True)
    t = t.sort_values("score", ascending=False).head(5)
    each = amount / max(len(t), 1)
    px = df.set_index("symbol")
    return [dict(symbol=s, name=px.at[s, "name"], price=float(px.at[s, "close"]),
                 shares=int(each // px.at[s, "close"]), mom=float(m), sector=px.at[s, "sector"])
            for s, m in zip(t.symbol, t.mom)]


def regime(df):
    b50, b200 = df.above50.mean(), df.above200.mean()
    if b50 >= 0.6 and b200 >= 0.5:
        return dict(b50=b50, b200=b200, name="سوق قوي", tip="الظروف مناسبة للشراء، بس التزم بسعر الحماية.")
    if b50 <= 0.35:
        return dict(b50=b50, b200=b200, name="سوق ضعيف", tip="قلل الشراء الجديد، وركز إنك تحافظ على مكاسبك.")
    return dict(b50=b50, b200=b200, name="سوق محايد", tip="اختار الأسهم القوية بس، وبكميات معتدلة.")


def portfolio_view(v, stk, verdicts, names=None):
    """Same single verdict everywhere: home page, «أسهمي» and Telegram."""
    vd = {r["symbol"]: r for r in verdicts}
    out = []
    for p in v.data["portfolio"]:
        r, x = stk.get(p["symbol"]), vd.get(p["symbol"])
        if not r or not x:
            pr = v.data.get("manual", {}).get(p["symbol"], {}).get("prices") or []
            lv, a, m = advisor.manual_verdict(p, pr)
            c = pr[-1]["c"] if pr else p["buy_price"]
            out.append(dict(p, name=(names or {}).get(p["symbol"], p["symbol"]), close=c, stop=m["stop"], target=m["target"],
                            pnl=(c - p["buy_price"]) * p["qty"], pnl_pct=c / p["buy_price"] - 1, alert=a, level=lv)); continue
        lv, a = {"sell": "sell", "trim": "watch", "check": "check"}.get(x["verdict"], "ok"), x["text"]
        if lv == "ok" and (r["close"] - x["stop"]) / r["close"] < 0.03:
            a, lv = f"قرب من سعر الحماية {px(x['stop'])}. لو قفل تحته بيعه.", "watch"
        out.append(dict(p, name=r["name"], close=r["close"], stop=x["stop"], target=x["target"],
                        pnl=(r["close"] - p["buy_price"]) * p["qty"], pnl_pct=r["close"] / p["buy_price"] - 1,
                        alert=a, level=lv))
    return out


def discipline(v, priv, last):
    """Did you sell when price broke the protection level?"""
    ev = priv["discipline"]["events"]
    held = {p["symbol"] for p in v.data["portfolio"]}
    sold = {}
    for c in v.data["closed"]:
        sold.setdefault(c["symbol"], []).append(c["date"])
    for s in held:
        hit = (priv["levels"].get(s) or {}).get("hit_stop")
        if hit and not any(e["symbol"] == s and e["date"] == hit for e in ev):
            ev.append({"symbol": s, "date": hit, "stop": priv["levels"][s]["stop"], "status": "open"})
    for e in ev:
        if e["status"] != "open":
            continue
        days = (pd.Timestamp(last) - pd.Timestamp(e["date"])).days
        later = [d for d in sold.get(e["symbol"], []) if d >= e["date"]]
        if later:
            e["status"] = "followed" if (pd.Timestamp(min(later)) - pd.Timestamp(e["date"])).days <= 4 else "late"
        elif e["symbol"] not in held:
            e["status"] = "followed"
        elif days > 4:
            e["status"] = "ignored"
    done = [e for e in ev if e["status"] != "open"]
    good = sum(e["status"] == "followed" for e in done)
    return dict(score=good / len(done) if done else None, n=len(done), good=good,
                open=[e["symbol"] for e in ev if e["status"] == "open"],
                recent=[e for e in ev][-8:])


def bank_compare(ret, days, rate):
    bank = (1 + rate) ** (max(days, 0) / 365) - 1
    return dict(ret=ret, bank=bank, days=days, rate=rate, beat=ret > bank)


def real_perf(v, pv, rate):
    closed = v.data["closed"]
    cost = sum(p["qty"] * p["buy_price"] for p in v.data["portfolio"]) + sum(c["qty"] * c["buy_price"] for c in closed)
    if cost <= 0:
        return None
    pnl = sum(p.get("pnl", 0) or 0 for p in pv) + sum(c["pnl"] for c in closed)
    dates = [p["buy_date"] for p in v.data["portfolio"]] + [c.get("buy_date", c["date"]) for c in closed]
    days = (pd.Timestamp.today() - pd.Timestamp(min(dates))).days
    return dict(bank_compare(pnl / cost, days, rate), pnl=pnl, realized=sum(c["pnl"] for c in closed))


def track_signals(picks, df, demo):
    if demo:
        return None
    today = str(dt.date.today())
    log = pd.read_csv(SIGLOG, dtype={"symbol": str}) if os.path.exists(SIGLOG) else \
        pd.DataFrame(columns=["date", "symbol", "price"])
    log = pd.concat([log[log.date != today], pd.DataFrame({"date": today, "symbol": picks.symbol,
                                                           "price": picks.close})], ignore_index=True)
    log.to_csv(SIGLOG, index=False)
    past = log[log.date != today].copy()
    if past.empty:
        return None
    past["ret"] = past.symbol.map(df.set_index("symbol").close) / past.price - 1
    past["age"] = (pd.Timestamp(today) - pd.to_datetime(past.date)).dt.days
    out = []
    for lab, lo, hi in (("بعد أسبوع", 5, 10), ("بعد شهر", 25, 40), ("بعد 3 شهور", 85, 100)):
        g = past[(past.age >= lo) & (past.age <= hi)].ret.dropna()
        if len(g):
            out.append(dict(label=lab, n=len(g), avg=float(g.mean()), hit=float((g > 0).mean())))
    return out or None


def paper_trade(df, picks, cfg, last, demo, inds, keep):
    """Decides after the close, trades at the NEXT session's open, like a real person can."""
    path = os.path.join(STATE, "paper2_demo.json" if demo else "paper2.json")
    p = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else \
        {"start": last, "cash": cfg["capital"], "capital": cfg["capital"], "positions": {}, "orders": {}, "history": [], "trades": []}
    row, cost = df.set_index("symbol"), cfg["cost_per_side"] + cfg.get("slippage_per_side", 0)
    prev = p["history"][-1]["date"] if p["history"] else None
    if prev != last:
        for s, o in list(p["orders"].items()):                      # 1) yesterday's decisions, at the next open
            i = inds.get(s)
            bars = i.df[i.df.index > pd.Timestamp(o["date"])] if i is not None else []
            if not len(bars):
                continue
            x = float(bars.Open.iloc[0]) if bars.Open.iloc[0] > 0 else float(bars.Close.iloc[0])
            del p["orders"][s]
            if o["side"] == "sell" and s in p["positions"]:
                pos = p["positions"].pop(s)
                p["cash"] += pos["qty"] * x * (1 - cost)
                p["trades"].append({"symbol": s, "buy": pos["date"], "sell": str(bars.index[0].date()), "ret": x * (1 - cost) / (pos["price"] * (1 + cost)) - 1})
            elif o["side"] == "buy" and len(p["positions"]) < cfg["max_positions"] and o["stop"] < x <= o["ref"] * 1.03:
                q = min(int(o["qty"]), int(p["cash"] / (x * (1 + cost))))
                if q * x >= 1000:
                    p["cash"] -= q * x * (1 + cost)
                    p["positions"][s] = {"qty": q, "price": x, "date": str(bars.index[0].date()), "stop": o["stop"]}
        lv = p.setdefault("levels", {})                             # 2) same fixed levels as the real portfolio
        advisor.update_levels(lv, [dict(symbol=s, buy_price=q["price"], qty=q["qty"], buy_date=q["date"], stop=q["stop"])
                                   for s, q in p["positions"].items()], inds, cfg["stop_atr_mult"])
        for s in p["positions"]:                                    # 3) today's decisions
            if lv.get(s, {}).get("split"):                          # adjust size and price after a split
                k = lv[s]["split"]["k"]; p["positions"][s]["qty"] = int(p["positions"][s]["qty"] / k); p["positions"][s]["price"] *= k; p["positions"][s]["stop"] *= k
                lv[s].update(split=None, user=p["positions"][s]["stop"])
            if s in row.index and (lv.get(s, {}).get("hit_stop") or s not in keep):
                p["orders"][s] = {"side": "sell", "date": last}
        for _, r in picks[picks.fresh <= 1].iterrows():
            if r.symbol not in p["positions"]:
                p["orders"][r.symbol] = {"side": "buy", "date": last, "qty": int(r.qty), "stop": float(r.stop), "ref": float(r.close)}
        p["history"].append({"date": last, "equity": 0})
    eq = p["cash"] + sum(v["qty"] * float(row.close.get(s, v["price"])) for s, v in p["positions"].items())
    p["history"][-1]["equity"] = eq
    jdump(p, path)
    # same period: equal-weight market
    st = pd.Timestamp(p["start"])
    mk = pd.concat([i.c.pct_change().loc[st:].iloc[1:] for i in inds.values()], axis=1).mean(axis=1)
    t = [x["ret"] for x in p["trades"]]
    days = (pd.Timestamp(last) - st).days
    return dict(start=p["start"], equity=eq, ret=eq / p["capital"] - 1, cash=p["cash"],
                market=float((1 + mk.fillna(0)).prod() - 1), n=len(t),
                win=(sum(x > 0 for x in t) / len(t)) if t else None,
                curve=[round(h["equity"]) for h in p["history"]][-120:],
                positions=[dict(symbol=s, qty=v["qty"], price=v["price"], now=float(row.close.get(s, v["price"])))
                           for s, v in p["positions"].items()], days=days)


def action_plan(pv, picks_mode, mode, reg, long, cfg, proof, market_level):
    held = {p["symbol"] for p in pv}
    picks_mode = picks_mode[~picks_mode.symbol.isin(held)]
    out = []
    for p in pv:
        if p["level"] in ("sell", "watch", "check"):
            out.append(dict(kind=p["level"], symbol=p["symbol"], text=f"{p.get('name', p['symbol'])}: {p['alert']}"))
    if mode == "long":
        if long:
            out.append(dict(kind="buy", text=f"خطة الاستثمار الطويل الشهر ده: وزّع {cfg['monthly_amount']:,} جنيه على "
                                              f"{len(long)} أسهم. التفاصيل في تبويب «الفرص».", symbol=None))
    elif reg["name"] == "سوق ضعيف" or market_level == "bad":
        out.append(dict(kind="wait", symbol=None, text="متشتريش حاجة جديدة النهارده، علشان الجو العام للسوق سلبي. "
                                                        "إنك تستنى هنا قرار صح."))
    elif not proof.get("n"):
        out.append(dict(kind="wait", symbol=None, text="مفيش ترشيحات شراء: ولا استراتيجية كانت أحسن من شراء السوق كله في فترة الاختيار."))
    elif not proof.get("ok"):
        out.append(dict(kind="wait", symbol=None, text="مفيش ترشيح شراء بفلوس حقيقية: الاستراتيجيات لسه معدّتش اختبار آخر سنة. "
                                                        "تقدر تجرب «الفرص» في محفظة التدريب."))
    else:
        fresh = picks_mode[picks_mode.fresh <= 1].head(3)
        for _, r in fresh.iterrows():
            out.append(dict(kind="buy", symbol=r.symbol,
                            text=f"ممكن تشتري {r['name']} ({r.symbol})" + (f": حوالي {int(r.qty) // (1 if market_level == 'good' else 2):,} سهم" if cfg["capital_set"] else "")
                                 + f" بسعر قريب من {px(r.close)}. لو قفل تحت {px(r.stop)} بيعه، ولو وصل {px(r.target)} ممكن تبيع نص الكمية."))
        if not len(fresh):
            out.append(dict(kind="wait", symbol=None, text="مفيش فرص شراء جديدة واضحة النهارده. مش لازم تتداول كل يوم."))
    if pv and not any(o["kind"] in ("sell", "watch", "check") for o in out):
        out.append(dict(kind="ok", symbol=None, text="كل الأسهم اللي معاك تمام، سيبها زي ما هي."))
    return out


def pick_rows(picks, inds, sec_rank, top, cfg):
    return [dict(symbol=r.symbol, name=r["name"], sector=r.sector, sharia=bool(r.sharia), close=r.close, chg=r.chg,
                 stop=r.stop, target=r.target, qty=int(r.qty) if cfg["capital_set"] else 0, fresh=int(r.fresh), agree=r.agree, rsi=r.rsi,
                 why=reasons(inds[r.symbol], r, sec_rank, top, cfg)) for _, r in picks.iterrows()]


def lb_rows(lb):
    return [dict(label=s["label"], params=s["params"], used=bool(s.get("used")), train=s["train"]["cagr"], ret=s["test"]["total"],
                 dd=s["test"]["maxdd"], win=s["test"].get("win"), trades=s["test"].get("trades"),
                 curve=s.get("equity", [])[-60:]) for s in lb["strategies"]] + \
           [dict(label="شراء كل الأسهم والاحتفاظ بيها", ret=(lb.get("bench_test") or {}).get("total"),
                 dd=(lb.get("bench_test") or {}).get("maxdd"), bench=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()
    if a.demo:
        os.environ.setdefault("APP_PIN", "demo1234")
    run_started = dt.datetime.now()
    warns = []
    def log(msg):
        print(msg)
        if any(w in str(msg) for w in ("تحذير", "فشل", "مقدرتش", "ملقتش", "مفيش لها بيانات")):
            warns.append(str(msg))
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    os.makedirs(STATE, exist_ok=True)
    v = Vault()
    if not v.ok:
        sys.exit("لازم تحط APP_PIN في GitHub Secrets (نفس الرقم السري اللي هتفتح بيه التطبيق).")
    if not a.no_telegram:
        process_commands(v, log)
    st = v.data["settings"]
    cfg.update(PROFILES.get(st.get("profile"), PROFILES["متوسط"]))
    if st.get("mode"):
        cfg["mode"] = st["mode"]
    cfg["capital_set"] = bool(st.get("capital"))
    cfg["capital"] = st.get("capital") or cfg["capital"]
    cfg["bank_rate"] = float(st.get("bank_rate") or 0.1885)
    priv = v.load_private()
    cfg["monthly_amount"] = st.get("monthly_amount") or 3000
    cfg["sharia_only"] = bool(st.get("sharia_only"))
    syms = pd.read_csv(os.path.join(ROOT, "symbols.csv"), dtype=str).fillna("")
    sh_list = st.get("sharia")
    meta = {r.symbol.strip(): dict(name=r["name"].strip(), sector=r.sector.strip() or "أخرى",
                                   sharia=(r.symbol in sh_list) if sh_list is not None else r.sharia.strip() == "1")
            for _, r in syms.iterrows()}
    prices = demo_prices(list(meta)) if a.demo else load_prices(list(meta), cfg["history_years"], log)
    if len(prices) < 5:
        sys.exit("البيانات مش كفاية — اتأكد من الإنترنت أو حط ملفات في data/manual")
    expected = list(meta)
    all_meta = meta                              # including stocks the provider has no prices for
    meta = {s: m for s, m in meta.items() if s in prices}
    days, problems = market_days(prices), {}
    for s, d in prices.items():
        q = quality(d, days)
        if q["lag"] >= 2:
            problems[s] = f"مفيش تداول عليه من {q['lag']} جلسات، فالسعر قديم. ممكن يكون موقوف. اتأكد من شركة السمسرة."
        elif q["jump"]:
            problems[s] = f"سعره عمل قفزة غير طبيعية يوم {q['jump']}، وغالبًا فيه تجزئة أو خطأ في البيانات. متعتمدش على أرقامه هنا."
    inds = {s: Ind(d) for s, d in prices.items()}
    winds = {s: Ind(weekly(d)) for s, d in prices.items() if len(weekly(d)) >= 60}
    lb_d, ch1 = get_leaderboard("swing", inds, cfg, cfg["test_days"], a.optimize, log, SWING)
    lb_w, ch2 = get_leaderboard("weekly", winds, cfg, 52, a.optimize, log)
    df, swing, top_s = scan(inds, meta, lb_d, cfg, fresh_max=2, problems=problems)
    wdf, wk, top_w = scan(winds, {s: meta[s] for s in winds}, lb_w, cfg, fresh_max=2, rs_n=13, problems=problems)
    wk = wk[wk.symbol.isin(df[df.liquid].symbol)]
    daily = df.set_index("symbol")                         # weekly signal, daily risk levels & stats
    wk = daily.loc[wk.symbol].drop(columns=["agree", "fresh", "score"]).reset_index() \
        .assign(agree=list(wk.agree), fresh=list(wk.fresh), score=list(wk.score))
    reg = regime(df[~df.bad])
    wsig = {r.symbol: int(r.fresh) for _, r in wdf.iterrows() if r.agree}
    sec = sectors(df)
    sec_rank = {s["sector"]: k for k, s in enumerate(sec)}
    long = long_plan(inds, df, cfg, cfg["monthly_amount"])
    mode = cfg.get("mode", "weekly")
    mode_picks = swing if mode == "swing" else wk
    # which stocks the chosen mode still says "keep"
    if mode == "swing":
        keep = set(df[df.agree.str.len() > 0].symbol)
    elif mode == "weekly":
        keep = set(wdf[wdf.agree.str.len() > 0].symbol)
    else:
        keep = set(df[df.above200].symbol)
    last = str(max(i.c.index[-1] for i in inds.values()).date())
    paper = paper_trade(df, mode_picks if mode != "long" else wk, cfg, last, a.demo, inds, keep)
    rate = cfg["bank_rate"]
    proof = (lb_d if mode == "swing" else lb_w)["proof"]
    news = {}
    if cfg.get("news") and not a.demo:
        for s in [p["symbol"] for p in v.data["portfolio"]] + list(mode_picks.symbol.head(3)):
            news[s] = fetch_news(meta.get(s, {}).get("name", s))
    try:
        macro = market.load_assets(a.demo, log)
        mk = market.build(a.demo, log, macro)
        held_secs = [meta.get(p["symbol"], {}).get("sector") for p in v.data["portfolio"]]
        mk["advice"] = market.advise(mk, reg["name"], mode, [x for x in held_secs if x])
    except Exception as ex:
        log(f"قراءة السوق فشلت: {ex}"); mk = None; macro = {}
    try:
        fc = forecast.run(inds, meta, macro, a.optimize, log)
    except Exception as ex:
        log(f"التوقعات فشلت: {ex}"); fc = None
    change = " | ".join(x for x in (ch1, ch2) if x) or None
    rstat = advisor.risk_stats(inds)
    stk = {r.symbol: dict(symbol=r.symbol, name=r["name"], sector=r.sector, sharia=bool(r.sharia), close=r.close,
                          chg=r.chg, chg5=r.chg5, rsi=r.rsi, rs=r.rs, signal=bool(r.agree), sw=int(r.fresh) if r.agree else None,
                          wk=wsig.get(r.symbol), above50=bool(r.above50), above200=bool(r.above200), from_hi=r.from_hi,
                          liquid=bool(r.liquid), volx=r.volx, stop=r.stop, target=r.target, qty=int(r.qty) if cfg["capital_set"] else 0, problem=problems.get(r.symbol),
                          atr=float(inds[r.symbol].atr().iloc[-1]), a50=float(inds[r.symbol].sma(50).iloc[-1]),
                          hi20=float(inds[r.symbol].h.tail(20).max()), lo20=float(inds[r.symbol].l.tail(20).min()),
                          vavg=float(inds[r.symbol].vavg(20).iloc[-1]) if inds[r.symbol].vavg(20).iloc[-1] == inds[r.symbol].vavg(20).iloc[-1] else None,
                          **rstat.get(r.symbol, {})) for _, r in df.iterrows()}
    fund = extras.fundamentals(list(meta), a.demo, log)
    for s_, f_ in (fund.get("data") or {}).items():
        if s_ in stk:
            stk[s_]["f"] = f_
    stk = clean(stk)
    events = [dict(symbol=s_, name=meta.get(s_, {}).get("name", s_), **e) for s_, evs in (fund.get("events") or {}).items() for e in evs]
    events += [dict(e, name=meta.get(e["symbol"], {}).get("name", e["symbol"]), manual=True) for e in v.data.get("events", [])]
    events = sorted([e for e in events if e["date"] >= str(dt.date.today() - dt.timedelta(days=1))], key=lambda e: e["date"])
    advisor.update_levels(priv["levels"], v.data["portfolio"], inds, cfg["stop_atr_mult"])      # must not fail silently
    vrows, vchanges, vtrack = advisor.track(v, priv, stk, mode, cfg["max_positions"], last, log)
    pv = portfolio_view(v, stk, vrows, {s: m["name"] for s, m in all_meta.items()})
    disc = discipline(v, priv, last)
    plan = action_plan(pv, mode_picks, mode, reg, long, cfg, proof, ((mk or {}).get("advice") or {}).get("level"))
    try:
        mine = dict(verdicts=vrows, changes=vchanges, track=vtrack, levels=priv["levels"],
                    backtest=advisor.backtest_rules(inds, lb_d, cfg, a.optimize, log),
                    divs=advisor.dividends({p["symbol"]: p["buy_date"] for p in v.data["portfolio"]}, a.demo))
    except Exception as ex:
        log(f"اختبار القواعد فشل: {ex}"); mine = dict(verdicts=vrows, changes=vchanges, track=vtrack, levels=priv["levels"])
    payload = clean(dict(
        date=last, generated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), demo=a.demo,
        mode=mode, profile=st.get("profile", "متوسط"), settings=st, change=change,
        regime=reg, plan=plan, sectors=sec, portfolio=pv, discipline=disc, closed=v.data["closed"][-30:],
        real=real_perf(v, pv, rate),
        paper=dict(paper, bank=bank_compare(paper["ret"], paper["days"], rate)),
        picks=dict(swing=pick_rows(swing, inds, sec_rank, top_s, cfg),
                   weekly=pick_rows(wk, inds, sec_rank, top_w, cfg), long=long),
        strategies=dict(swing=lb_rows(lb_d), weekly=lb_rows(lb_w), split=lb_d["split"], updated=lb_d["date"],
                        proof=dict(swing=lb_d["proof"], weekly=lb_w["proof"])),
        scorecard=track_signals(mode_picks, df, a.demo), news=news, market=mk, events=events,
        fund_date=fund.get("date"), replay=extras.replay_data(inds, df),
        stocks=list(stk.values()), mine=mine, forecast=fc,
        cfg=dict(capital=cfg["capital"], capital_set=cfg["capital_set"], risk=cfg["risk_per_trade"], max_positions=cfg["max_positions"], fee=cfg["cost_per_side"],
                 monthly_amount=cfg["monthly_amount"]),
    ))
    if not os.path.exists(os.path.join(ROOT, "vault.enc")):
        v.save()                       # otherwise the app owns this file: rewriting it could undo something you just saved
    vd = v.data
    try:
        payload["untracked"] = [dict(symbol=s, name=m["name"], sector=m["sector"]) for s, m in all_meta.items() if s not in stk]
        payload["reach"] = clean(features.reach_table(inds))
        payload["recs_eval"] = clean(features.track_recs(vd.get("recs", []), prices, last))
        payload["lab"] = clean(features.run_lab(inds, vd.get("lab", []), a.optimize, log))
        payload["dividends"] = clean(features.dividends(inds, meta, fund, vd.get("divs_manual", []), a.demo, log))
        payload["ipos"] = clean(features.ipos(inds, meta, vd.get("ipos", []), a.demo))
        rem_all, rem_new = features.reminders(vd, payload["dividends"], payload["ipos"], priv["reminded"], save=not a.no_telegram)
        payload["reminders"] = rem_all
    except Exception as ex:
        import traceback; traceback.print_exc()
        log(f"فشل في الميزات الجديدة: {ex}"); rem_new = []
    payload["status"] = clean(extras.health(run_started, last, prices, expected, macro if mk else {}, mk, fc, fund, warns, problems))
    v.save_private(priv)
    v.write_app(payload)
    log(f"بيانات التطبيق اتحدثت ({last}).")
    if not a.no_telegram:
        send_telegram(payload, log)
        if rem_new:
            from notify import send
            send("⏰ <b>تذكير:</b>\n" + "\n".join("• " + r["text"] for r in rem_new), log)
        if not payload["status"]["ok"]:
            from notify import send
            send("⚠️ <b>تحذير من التطبيق:</b> " + " | ".join(c["name"] + ": " + c["text"] for c in payload["status"]["checks"] if not c["ok"]), log)


if __name__ == "__main__":
    main()
