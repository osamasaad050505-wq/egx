"""Daily market reading: EGX indices, gold, silver, USD/EGP, and investor flows
(Egyptians / Arabs / foreigners, institutions / individuals).
- EGX30, gold, silver, USD/EGP: Yahoo Finance (history -> trend reading).
- EGX70 / EGX100 / EGX33 and investor flows: parsed from the daily closing report
  published by Arabic financial news sites (WordPress RSS). Parsing is best-effort:
  anything that can't be read is simply left out, never guessed."""
import os, re, html, datetime as dt
import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
MACRO = os.path.join(ROOT, "data", "macro")
from data import drop_open_session
HIST = os.path.join(ROOT, "state", "market_history.csv")
FEEDS = ["https://www.alborsaanews.com/feed/", "https://hapijournal.com/feed/"]
ASSETS = {"EGX30": ("^CASE30", "مؤشر EGX30"), "GOLD": ("GC=F", "الذهب (أوقية بالدولار)"),
          "SILVER": ("SI=F", "الفضة (أوقية بالدولار)"), "USD": ("EGP=X", "الدولار بالجنيه"),
          "BRENT": ("BZ=F", "خام برنت (دولار للبرميل)")}
AR = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


# ------------------------------------------------------------------ prices
def load_assets(demo=False, log=print):
    os.makedirs(MACRO, exist_ok=True)
    out = {}
    if demo:
        rng = np.random.default_rng(3)
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=2300)
        base = {"EGX30": 32000, "GOLD": 2600, "SILVER": 31, "USD": 48, "BRENT": 75}
        for k, b in base.items():
            out[k] = pd.Series(b * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx)))), idx)
        return out
    try:
        import yfinance as yf
        raw = yf.download([v[0] for v in ASSETS.values()], period="10y", auto_adjust=True, progress=False,
                          group_by="ticker", threads=True)
        for k, (t, _) in ASSETS.items():
            try:
                s = raw[t]["Close"].dropna()
                if len(s) > 30:
                    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    if k == "EGX30":
                        s = drop_open_session(s)
                    s.to_csv(os.path.join(MACRO, f"{k}.csv"))
            except Exception:
                pass
    except Exception as e:
        log(f"تحذير: مقدرتش أحمّل الذهب والدولار والمؤشر ({e}).")
    for k in ASSETS:
        p = os.path.join(MACRO, f"{k}.csv")
        if os.path.exists(p):
            s = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0].dropna()
            if len(s) > 30:
                out[k] = s
    return out


def read_series(s):
    c = float(s.iloc[-1])
    sma = lambda n: float(s.rolling(n).mean().iloc[-1]) if len(s) >= n else None
    d = s.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 14).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = float(100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1])) if dn.iloc[-1] > 0 else 100.0
    ch = lambda n: float(c / s.iloc[-1 - n] - 1) if len(s) > n else None
    a50, a200 = sma(50), sma(200)
    trend = "صاعد" if a50 and a200 and c > a50 > a200 else "هابط" if a50 and a200 and c < a50 < a200 else "متذبذب"
    return dict(level=c, d1=ch(1), w1=ch(5), m1=ch(21), y1=ch(250), above50=bool(a50 and c > a50),
                above200=bool(a200 and c > a200), rsi=rsi, trend=trend, date=str(s.index[-1].date()),
                spark=[round(float(x), 4) for x in s.tail(120).values[::2]])


# ------------------------------------------------------------------ news parsing
def _num(x):
    return float(x.translate(AR).replace(",", ""))


IDX_PAT = {"EGX30": r"(?:EGX\s?30(?!\s*(?:Capped|كابد|محدد))|إيجي\s?إكس\s?30(?!\s*(?:Capped|كابد|محدد))|المؤشر الرئيسي)",
           "EGX70": r"(?:EGX\s?70|إيجي\s?إكس\s?70|الشركات الصغيرة والمتوسطة|الأسهم الصغيرة والمتوسطة)",
           "EGX100": r"(?:EGX\s?100|إيجي\s?إكس\s?100|الأوسع نطاق)",
           "EGX33": r"(?:EGX\s?33|إيجي\s?إكس\s?33|الشريعة)"}
UP = r"(?:ارتفع|ارتفاع|صعد|صعود|نمو|نموا|نمواً|زاد|ربح|مكاسب|قفز|ارتفاعا|ارتفاعاً|يرتفع|يصعد)"
DOWN = r"(?:تراجع|انخفض|انخفاض|هبط|هبوط|خسر|فقد|تراجعا|انخفاضا|انخفاضاً|يتراجع|يهبط|نزل)"


def parse_indices(text):
    t = text.translate(AR)
    out = {}
    for k, pat in IDX_PAT.items():
        for m in re.finditer(pat, t):
            win = t[max(0, m.start() - 70): m.end() + 110]
            after = t[m.end(): m.end() + 110]
            pm = re.search(r"([\d.]+)\s*%", after)
            lm = re.search(r"([\d][\d,]*\.?\d*)\s*نقط", after)
            if not pm:
                continue
            pct = _num(pm.group(1)) / 100
            before_pct = t[max(0, m.start() - 70): m.end() + pm.start()]
            u, d = [x.end() for x in re.finditer(UP, before_pct)], [x.end() for x in re.finditer(DOWN, before_pct)]
            if not u and not d:
                continue
            sign = 1 if (max(u) if u else -1) > (max(d) if d else -1) else -1
            out[k] = dict(pct=sign * pct, level=_num(lm.group(1)) if lm else None)
            break
    return out


GROUPS = [("أجانب", r"الأجانب|الاجانب|الأجنبية|الاجنبية"), ("عرب", r"العرب|العربية|الخليجية"),
          ("مصريين", r"المصريين|المصريون|المصرية|المحلية")]
TYPES = [("مؤسسات", r"المؤسسات"), ("أفراد", r"الأفراد|الافراد")]
AMT = r"([\d][\d,]*\.?\d*)\s*(مليار|مليون|ألف|الف)"
MULT = {"مليار": 1e9, "مليون": 1e6, "ألف": 1e3, "الف": 1e3}


def _dir(s):
    b = [m.start() for m in re.finditer(r"شراء|الشراء|مشتريات|للشراء", s)]
    se = [m.start() for m in re.finditer(r"بيع|البيع|مبيعات|للبيع|بيعية", s)]
    if not b and not se:
        return 0
    return 1 if (min(b) if b else 1e9) < (min(se) if se else 1e9) else -1


def parse_flows(text):
    """Returns nationality nets, type nets, and shares (%). Values in EGP; + = net buy."""
    t = html.unescape(text).translate(AR)
    sents = re.split(r"(?<=[.!؟])\s+|\n+", t)
    nat, typ, share = {}, {}, {}
    for s in sents:
        if "صاف" not in s and "مبيعات" not in s and "مشتريات" not in s:
            # shares only
            pass
        for clause in re.split(r"،?\s*(?:فيما|بينما|في حين|مقابل|وفي المقابل)\s+", s):
            amts = [(_num(a) * MULT[u]) for a, u in re.findall(AMT, clause)]
            d = _dir(clause)
            if not amts or not d or "صاف" not in clause and "مبيعات" not in clause and "مشتريات" not in clause:
                continue
            # type + nationality combos, e.g. "المؤسسات الأجنبية"
            tps = [(m.start(), m.end(), n) for n, p in TYPES for m in re.finditer(p, clause)]
            if tps:
                for (pos, end, n), v in zip(sorted(tps), amts):
                    q = next((g for g, p in GROUPS if re.match(rf"\s*(?:{p})", clause[end: end + 15])), None)
                    key = n + (" " + q if q else "")
                    typ.setdefault(key, d * v)
                continue
            gs = []
            for g, p in GROUPS:
                for m in re.finditer(p, clause):
                    gs.append((m.start(), g))
            gs = [g for _, g in sorted(gs)]
            gs = list(dict.fromkeys(gs))
            for g, v in zip(gs, amts):
                nat.setdefault(g, d * v)
        for g, p in GROUPS + TYPES:
            m = re.search(rf"(?:{p})[^%\d]{{0,45}}?(?:نسبة|على|ب)?\s*([\d.]+)\s*%", s)
            if m and g not in share:
                v = _num(m.group(1))
                if 0 < v <= 100:
                    share[g] = v
            m2 = re.search(rf"([\d.]+)\s*%\s*(?:من نصيب|ل|من تعاملات)?\s*(?:{p})", s)
            if m2 and g not in share:
                v = _num(m2.group(1))
                if 0 < v <= 100:
                    share[g] = v
    return dict(nationality=nat, types=typ, share=share)


def _clean_html(x):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x or ""))).strip()


CLOSE_RX = r"ختام|اختتم|أغلق|اغلق|يغلق|إغلاق|اغلاق|نهاية|تعاملات (?:اليوم|جلسة)|جلسة (?:اليوم|الأحد|الاثنين|الإثنين|الثلاثاء|الأربعاء|الخميس)"
EGX_RX = r"EGX\s?30|إيجي\s?إكس|المؤشر الرئيسي|البورصة المصرية|البورصة"


def _article_text(url):
    """Full text of a news article page (the feed often carries only an excerpt)."""
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return ""
        h = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", r.text)
        m = re.search(r'(?is)<div[^>]+class="[^"]*(?:entry-content|post-content|article-content|td-post-content|single-content)[^"]*"[^>]*>(.*)', h)
        part = m.group(1) if m else h
        ps = re.findall(r"(?is)<p[^>]*>(.*?)</p>", part)
        return _clean_html(" ".join(ps))[:12000]
    except Exception:
        return ""


def fetch_wrap(log=print):
    """Latest end-of-day market report from news feeds -> (date, text, title, link).
    Feeds often hold only an excerpt, so the article page is read when needed."""
    try:
        import feedparser
    except Exception:
        return None
    cands = []
    for url in FEEDS:
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            f = feedparser.parse(r.content)
        except Exception as ex:
            log(f"مصدر الأخبار {url} مش متاح: {ex}")
            continue
        for e in f.entries[:80]:
            body = _clean_html((e.get("content") or [{}])[0].get("value") if e.get("content") else e.get("summary", ""))
            title = _clean_html(e.get("title", ""))
            txt = title + ". " + body
            if not re.search(EGX_RX, title) and not re.search(r"EGX\s?30|إيجي\s?إكس", txt):
                continue
            if not re.search(r"EGX\s?30|إيجي\s?إكس|نقطة|مؤشر", txt):
                continue
            pub = e.get("published_parsed")
            when = dt.date(*pub[:3]) if pub else dt.date.today()
            cands.append((when, txt, title, e.get("link", "")))
    cands.sort(key=lambda c: c[0], reverse=True)
    tried = 0
    for when, txt, title, link in cands:
        good = lambda t: re.search(CLOSE_RX, t) and (any(parse_flows(t).values()) or len(parse_indices(t)) >= 2)
        if good(txt):
            return (when, txt, title, link)
        if link and tried < 8:
            tried += 1
            full = _article_text(link)
            if full and good(title + ". " + full):
                return (when, title + ". " + full, title, link)
    log("مقدرتش ألاقي تقرير ختام البورصة في الأخبار.")
    return None


DEMO_WRAP = ("اختتمت البورصة المصرية تعاملات اليوم على ارتفاع، وصعد مؤشر EGX30 بنسبة 0.85% ليغلق عند مستوى 32150 نقطة، "
             "وارتفع مؤشر EGX70 EWI بنسبة 1.2% ليصل إلى 9850 نقطة، كما صعد مؤشر EGX100 بنسبة 1.05% إلى مستوى 13020 نقطة، "
             "وتراجع مؤشر الشريعة EGX33 بنسبة 0.15% مسجلا 3410 نقطة. "
             "واتجه صافي تعاملات الأجانب نحو الشراء بصافي 85.4 مليون جنيه، فيما اتجه المصريين والعرب نحو البيع بصافي 60.1 مليون جنيه و25.3 مليون جنيه على التوالي. "
             "وسجلت المؤسسات صافي شراء بقيمة 70.2 مليون جنيه، مقابل صافي بيع من الأفراد بقيمة 70.2 مليون جنيه. "
             "واستحوذ المصريون على 82.5% من التعاملات، والأجانب على 10.3% والعرب على 7.2%. "
             "وسيطرت المؤسسات على 35.6% من التعاملات مقابل 64.4% من نصيب الأفراد.")


# ------------------------------------------------------------------ reading
def fmt_m(v):
    return f"{abs(v) / 1e6:,.1f} مليون"


def build(demo=False, log=print, assets=None):
    assets = assets if assets is not None else load_assets(demo, log)
    reads = {k: read_series(s) for k, s in assets.items()}
    if "GOLD" in reads and "USD" in assets:
        usd = float(assets["USD"].iloc[-1])
        g = reads["GOLD"]["level"]
        reads["GOLD"]["egp24"] = g * usd / 31.1035
        reads["GOLD"]["egp21"] = g * usd / 31.1035 * 21 / 24
        if "SILVER" in reads:
            reads["SILVER"]["egp"] = reads["SILVER"]["level"] * usd / 31.1035
        if "EGX30" in assets:   # EGX30 measured in dollars
            j = pd.concat([assets["EGX30"], assets["USD"]], axis=1).dropna()
            if len(j) > 60:
                reads["EGX30"]["usd"] = read_series(j.iloc[:, 0] / j.iloc[:, 1])
    wrap = (dt.date.today(), DEMO_WRAP, "مثال تجريبي لتقرير ختام الجلسة", "") if demo else fetch_wrap(log)
    idx, flows, src = {}, {}, None
    if wrap:
        when, txt, title, link = wrap
        idx, flows = parse_indices(txt), parse_flows(txt)
        src = dict(date=str(when), title=title, link=link if str(link).startswith("https://") else "")
    # history (from news) for the indices Yahoo doesn't carry + flows
    hist = pd.read_csv(HIST) if os.path.exists(HIST) else pd.DataFrame(columns=["date"])
    if src and not demo:
        row = {"date": src["date"]}
        for k, v in idx.items():
            row[k] = v.get("level"); row[k + "_pct"] = v["pct"]
        for k, v in flows.get("nationality", {}).items():
            row["net_" + k] = v
        for k, v in flows.get("types", {}).items():
            row["net_" + k] = v
        hist = pd.concat([hist[hist.date != src["date"]], pd.DataFrame([row])], ignore_index=True).sort_values("date")
        os.makedirs(os.path.dirname(HIST), exist_ok=True)
        hist.tail(400).to_csv(HIST, index=False)
    roll = {}
    for col in [c for c in hist.columns if c.startswith("net_")]:
        last = pd.to_numeric(hist[col], errors="coerce").tail(5).dropna()
        if len(last):
            roll[col[4:]] = dict(sum5=float(last.sum()), days=len(last))
    return dict(assets=reads, indices=idx, flows=flows, flows5=roll, source=src,
                readings=readings(reads, idx, flows, roll),
                history={k: [x for x in pd.to_numeric(hist[k], errors="coerce").tail(60).tolist() if x == x]
                         for k in ("EGX70", "EGX100", "EGX33") if k in hist.columns})


EXPORT_SECTORS = {"أسمدة وكيماويات", "بترول وغاز", "منسوجات", "موارد أساسية"}


def readings(r, idx, fl, roll):
    """Each item: fact (what happened), meaning (what it means for you), action (what to do), tone (+1/0/-1)."""
    out = []
    add = lambda fact, meaning, action, tone: out.append(dict(fact=fact, meaning=meaning, action=action, tone=tone))
    e = r.get("EGX30")
    if e:
        if e["trend"] == "صاعد":
            add(f"المؤشر الرئيسي في اتجاه صاعد، وفوق متوسط 200 يوم (RSI {e['rsi']:.0f}).",
                "السوق في صالح المشتري، وأغلب الأسهم بتستفيد.",
                "اشتغل على الفرص عادي، بس التزم بالنظام وسعر الحماية." if e["rsi"] <= 70 else
                "متطاردش الأسهم الطايرة. السوق طلع كتير، واستنى تصحيح صغير قبل ما تدخل.", 1 if e["rsi"] <= 70 else 0)
        elif e["trend"] == "هابط":
            add("المؤشر الرئيسي في اتجاه هابط، وتحت متوسطاته.", "أغلب الأسهم بتنزل مع السوق، حتى الكويسة منها.",
                "متفتحش صفقات جديدة، وارفع سعر الحماية في الأسهم اللي معاك.", -1)
        else:
            add("المؤشر الرئيسي متذبذب، ومن غير اتجاه واضح.", "السوق محتار، والحركات ممكن تعكس بسرعة.",
                "اختار الأسهم الأقوى بس، وادخل بنص الكمية.", 0)
        if e.get("usd") and e.get("y1") is not None and e["usd"].get("y1") is not None:
            gap = e["y1"] - e["usd"]["y1"]
            add(f"في سنة، المؤشر اتغير {e['y1']:+.0%} بالجنيه و{e['usd']['y1']:+.0%} بالدولار.",
                "جزء كبير من الطلوع سببه ضعف الجنيه، مش نمو حقيقي." if gap > .1 else "المكسب حقيقي حتى بالدولار.",
                "قارن مكسبك بالتضخم وبالشهادة، مش بالرقم بالجنيه بس." if gap > .1 else "البورصة بتحافظ على قيمة فلوسك، ودي نقطة في صالح الاستثمار الطويل.",
                0 if gap > .1 else 1)
    if "EGX70" in idx and "EGX30" in idx:
        diff = idx["EGX70"]["pct"] - idx["EGX30"]["pct"]
        if diff > .003:
            add("الأسهم الصغيرة والمتوسطة (EGX70) كانت أقوى من الكبيرة النهارده.", "الأفراد متفائلين وعندهم شهية مخاطرة.",
                "الفرص ممكن تكون في الأسهم المتوسطة. بس اتأكد من السيولة والسبريد قبل ما تدخل، ومتكبرش الكمية.", 1)
        elif diff < -.003:
            add("الأسهم الكبيرة (EGX30) كانت أقوى من الصغيرة النهارده.", "الفلوس رايحة للأمان والأسهم الكبيرة.",
                "الأفضل تركز على الأسهم القيادية، وتقلل في الصغيرة.", 0)
        if idx["EGX70"]["pct"] < 0 < idx["EGX30"]["pct"] or ("EGX100" in idx and idx["EGX100"]["pct"] < 0 < idx["EGX30"]["pct"]):
            add("EGX30 طالع، بس باقي السوق نازل.", "الصعود متركز في أسهم قليلة، والسوق نفسه مش قوي زي ما شكله باين.",
                "متعتبرش ده سوق قوي. اختار بحرص، وبص على حالة السوق في صفحة «النهارده».", -1)
    if "EGX33" in idx:
        p = idx["EGX33"]["pct"]
        add(f"مؤشر الشريعة EGX33 {'طلع' if p > 0 else 'نزل'} {abs(p):.2%} النهارده.",
            "لو بتستثمر في الأسهم المتوافقة بس، ده المؤشر اللي تقارن بيه أداءك.",
            "قارن نتيجة محفظتك بيه. لو المؤشر أحسن منك لفترة طويلة، ممكن يبقى صندوق مؤشر شريعة أنسب ليك.", 0)
    n = fl.get("nationality", {})
    f5 = roll.get("أجانب", {}).get("sum5") if roll.get("أجانب", {}).get("days", 0) >= 3 else None
    if "أجانب" in n or f5 is not None:
        v = f5 if f5 is not None else n["أجانب"]
        per = f"في آخر {roll['أجانب']['days']} جلسات" if f5 is not None else "النهارده"
        if v > 0:
            add(f"الأجانب صافي شراء {fmt_m(v)} جنيه {per}.", "فيه فلوس كبيرة داخلة السوق، وده بيدعم الأسهم الكبيرة.",
                "الأسهم القيادية اللي عدّت من «افحص السهم» فرصتها أحسن.", 1)
        else:
            add(f"الأجانب صافي بيع {fmt_m(v)} جنيه {per}.", "فيه فلوس كبيرة خارجة، وده ممكن يضغط على الأسهم الكبيرة.",
                "خلي بالك من الأسهم القيادية اللي معاك، ومتستعجلش تشتري فيها.", -1)
    t = fl.get("types", {})
    inst = sum(v for k, v in t.items() if k.startswith("مؤسسات"))
    ind = sum(v for k, v in t.items() if k.startswith("أفراد"))
    if inst and ind and inst * ind < 0:
        if inst > 0:
            add("المؤسسات بتشتري والأفراد بيبيعوا.", "اللي عندهم أبحاث وخبرة بيجمعوا، وده غالبًا علامة إيجابية.",
                "متبيعش بسبب الخوف لو أسهمك فوق سعر الحماية.", 1)
        else:
            add("الأفراد بيشتروا والمؤسسات بتبيع.", "المؤسسات ممكن تكون بتبيع للأفراد في الطلوع.",
                "متتحمسش للأسهم اللي طايرة، وخليك ملتزم بالحماية.", -1)
    u = r.get("USD")
    if u and u.get("m1") is not None:
        if u["m1"] > .01:
            add(f"الدولار طلع {u['m1']:.1%} قصاد الجنيه في شهر.", "الجنيه بيضعف. الأسعار بالجنيه هتطلع، والشركات المصدّرة بتستفيد.",
                "لو بتدوّر على فرص، بص على قطاعات الأسمدة والبترول والمنسوجات. ومتسيبش فلوس كتير كاش بالجنيه من غير عائد.", 0)
        elif u["m1"] < -.01:
            add(f"الدولار نزل {abs(u['m1']):.1%} قصاد الجنيه في شهر.", "الجنيه بيقوى. ده كويس للاستقرار، لكنه أقل فايدة للمصدّرين.",
                "فضّل الشركات اللي بتبيع في السوق المحلي، زي الأغذية والبنوك والعقارات.", 0)
        else:
            add("الدولار مستقر قصاد الجنيه.", "الاستقرار بيدّي ثقة للمستثمرين، وخصوصًا الأجانب.", "مفيش حاجة مطلوبة منك.", 1)
    b = r.get("BRENT")
    if b and b.get("m1") is not None:
        if b["m1"] < -.15:
            add(f"خام برنت وقع {abs(b['m1']):.0%} في شهر، ووصل {b['level']:.0f} دولار للبرميل.",
                "الوقعة الكبيرة دي غالبًا بتعني خوف من أزمة أو ركود عالمي، علشان العالم بقى بيستهلك طاقة أقل.",
                "خليك حذر وقلل الكميات. ولما البترول يبدأ يتعافى، غالبًا ده بيبقى علامة إن الأسوأ عدّى.", -1)
        elif b["trend"] == "صاعد" and b.get("y1") is not None and b["m1"] > .05:
            add(f"خام برنت بيتعافى: طلع {b['m1']:.0%} في شهر، ووصل {b['level']:.0f} دولار.",
                "ده غالبًا علامة إن الاقتصاد العالمي بيتحسن والطلب بيرجع. بس لمصر، البترول الغالي بيزود فاتورة الاستيراد وبيضغط على الجنيه.",
                "شركات البترول والبتروكيماويات، زي AMOC وسيدي كرير، ممكن تستفيد. وخلي بالك من الدولار.", 1)
        elif b["m1"] > .15:
            add(f"خام برنت طلع بسرعة {b['m1']:.0%} في شهر.", "لو ده بسبب حرب أو أزمة إمدادات، فهو ضغط على مصر، لأن فاتورة استيراد الوقود هتزيد، والجنيه ممكن يضعف.",
                "قلل المخاطرة في الأسهم اللي بتتأثر بالتكاليف، وخلي بالك من حركة الدولار.", -1)
        else:
            add(f"خام برنت حوالي {b['level']:.0f} دولار للبرميل، في اتجاه {b['trend']}.", "مفيش حركة كبيرة تقلق.", "مفيش حاجة مطلوبة منك.", 0)
    g = r.get("GOLD")
    if g:
        risk_off = g["trend"] == "صاعد" and e and e["trend"] == "هابط"
        add(f"الذهب في اتجاه {g['trend']}" + (f"، وجرام 21 بالسعر العالمي حوالي {g['egp21']:,.0f} جنيه." if g.get("egp21") else "."),
            "الناس خايفة وبتهرب من الأسهم للدهب." if risk_off else "الدهب بيحميك من ضعف الجنيه، بس مبيدّيش توزيعات.",
            "قلل المخاطرة في الأسهم، ومتزودش كميات." if risk_off else "لو حابب تنوّع، جزء صغير في الدهب بيحمي المحفظة. وسعر الصاغة ممكن يختلف عن الرقم ده.",
            -1 if risk_off else 0)
    return out


def advise(mk, regime_name, mode, holdings_sectors):
    """Overall verdict + concrete steps for the user."""
    tones = [x["tone"] for x in mk.get("readings", [])]
    score = sum(tones) + (1 if regime_name == "سوق قوي" else -2 if regime_name == "سوق ضعيف" else 0)
    if score >= 2:
        v = dict(level="good", title="الجو العام إيجابي", text="الظروف في صالحك، بس من غير تهور.")
        steps = ["الفرص اللي تعدّي من «افحص السهم» ادخلها بالكمية الكاملة المقترحة.",
                 "سيب الأسهم الكسبانة تكمل، وارفع سعر الحماية معاها."]
    elif score <= -2:
        v = dict(level="bad", title="الجو العام سلبي", text="وقت حماية مش وقت هجوم.")
        steps = ["متفتحش صفقات جديدة النهارده.",
                 "راجع سعر الحماية لكل سهم معاك، وبيع أي سهم قفل تحته من غير تردد.",
                 "لو بتستثمر شهري (الوضع الطويل)، كمّل عادي، لأن الشراء في النزول بيحسّن متوسطك على المدى البعيد."]
    else:
        v = dict(level="mid", title="الجو العام محايد", text="فيه إشارات حلوة وإشارات تحذير.")
        steps = ["اختار الأسهم الأقوى بس، وادخل بنص الكمية.",
                 "متجريش ورا أي سهم طاير، واستنى إشارة واضحة."]
    usd = next((x for x in mk.get("readings", []) if x["fact"].startswith("الدولار طلع")), None)
    exp = sorted(set(holdings_sectors) & EXPORT_SECTORS)
    if usd and exp:
        steps.append(f"أسهمك في قطاع {'، '.join(exp)} ممكن تستفيد من ارتفاع الدولار. سيبها طول ما هي فوق سعر الحماية.")
    if mode == "long":
        steps.append("إنت على وضع الاستثمار الطويل، فالتقلبات اليومية مش مهمة ليك. كمّل خطتك الشهرية.")
    v["steps"] = steps
    v["score"] = score
    return v
