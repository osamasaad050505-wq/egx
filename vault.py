"""Encryption shared with the phone app (same format as WebCrypto):
key = PBKDF2-SHA256(APP_PIN, salt, iter) -> AES-256-GCM.  Files in docs/ are public on
GitHub Pages, so everything personal is stored only encrypted."""
import os, csv, json, base64, datetime as dt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = ROOT
META = os.path.join(DOCS, "meta.json")
VAULT = os.path.join(DOCS, "vault.enc")
APPDATA = os.path.join(DOCS, "app.enc")
PRIVATE = os.path.join(ROOT, "state", "private.enc")   # daily notes about YOUR stocks: encrypted too
ITER = 310000
b64, unb64 = (lambda b: base64.b64encode(b).decode()), base64.b64decode

DEFAULT = {"portfolio": [], "closed": [], "journal": [], "discipline": {"events": []},
           "settings": {"profile": "متوسط", "capital": None, "bank_rate": 0.1885, "monthly_amount": 3000,
                        "sharia_only": False, "sharia": None}}


def _key(var="APP_PIN"):
    pin = os.getenv(var)
    if not pin:
        return None
    os.makedirs(DOCS, exist_ok=True)
    if not os.path.exists(META):
        json.dump({"salt": b64(os.urandom(16)), "iter": ITER}, open(META, "w"))
    m = json.load(open(META))
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=unb64(m["salt"]), iterations=m["iter"])
    return kdf.derive(pin.encode())


def encrypt(obj, key):
    iv = os.urandom(12)
    ct = AESGCM(key).encrypt(iv, json.dumps(obj, ensure_ascii=False).encode(), None)
    return json.dumps({"v": 1, "iv": b64(iv), "ct": b64(ct)})


def decrypt(text, key):
    e = json.loads(text)
    return json.loads(AESGCM(key).decrypt(unb64(e["iv"]), unb64(e["ct"]), None))


class Vault:
    def __init__(self):
        self.key, self.old = _key(), None
        self.data = json.loads(json.dumps(DEFAULT))
        if self.key and os.path.exists(VAULT):
            text = open(VAULT).read()
            try:
                data = decrypt(text, self.key)
            except Exception:                 # changing the PIN: APP_PIN = new one, APP_PIN_OLD = previous one
                old = _key("APP_PIN_OLD")
                if not old:
                    raise SystemExit("الرقم السري في APP_PIN مش هو اللي البيانات متشفرة بيه. رجّع الرقم القديم.")
                data = decrypt(text, old)
                self.old = old
            self.data.update(data)
            for k, v in DEFAULT["settings"].items():
                self.data["settings"].setdefault(k, v)

        if self.old:
            self.save()

    def load_private(self):
        """Levels, verdicts, reminders and the advice log. Older versions kept some of these as readable files:
        they are moved in here once, and the readable copies are deleted."""
        d = {}
        if os.path.exists(PRIVATE):
            text = open(PRIVATE).read()
            try:
                d = decrypt(text, self.key)
            except Exception:
                d = decrypt(text, self.old) if self.old else {}
        st = os.path.dirname(PRIVATE)
        old = {k: os.path.join(st, f) for k, f in (("verdicts", "verdicts.json"), ("reminded", "reminded.json"), ("advice_log", "advice_log.csv"))}
        for k, p in old.items():
            if os.path.exists(p):
                try:
                    if k not in d:
                        d[k] = list(csv.DictReader(open(p, encoding="utf-8"))) if p.endswith("csv") else json.load(open(p, encoding="utf-8"))
                    os.remove(p)
                except Exception as ex:
                    print(f"تحذير: ملف قديم متنقلش ({type(ex).__name__})")
        if "discipline" not in d:
            d["discipline"] = self.data.get("discipline") or {"events": []}
        for k, v in (("levels", {}), ("verdicts", {}), ("reminded", []), ("advice_log", [])):
            d.setdefault(k, v)
        return d

    def save_private(self, d):
        if self.ok:
            os.makedirs(os.path.dirname(PRIVATE), exist_ok=True)
            open(PRIVATE, "w").write(encrypt(d, self.key))

    @property
    def ok(self):
        return self.key is not None

    def save(self):
        if self.ok:
            open(VAULT, "w").write(encrypt(self.data, self.key))

    def write_app(self, payload):
        if self.ok:
            open(APPDATA, "w").write(encrypt(payload, self.key))

    # ---- portfolio operations (used by Telegram bot) ----
    def buy(self, sym, qty, price, date=None):
        date = date or str(dt.date.today())
        for p in self.data["portfolio"]:
            if p["symbol"] == sym:
                q = p["qty"] + qty
                p["buy_price"] = round((p["qty"] * p["buy_price"] + qty * price) / q, 6)
                p["qty"] = q
                break
        else:
            self.data["portfolio"].append({"symbol": sym, "qty": qty, "buy_price": price, "buy_date": date})
        self.data["journal"].append({"date": date, "type": "buy", "symbol": sym, "qty": qty, "price": price})

    def sell(self, sym, qty, price, date=None):
        date = date or str(dt.date.today())
        for p in self.data["portfolio"]:
            if p["symbol"] == sym:
                qty = min(qty, p["qty"])
                pnl = (price - p["buy_price"]) * qty
                self.data["closed"].append({"symbol": sym, "qty": qty, "buy_price": p["buy_price"],
                                            "sell_price": price, "pnl": round(pnl, 2), "date": date,
                                            "buy_date": p["buy_date"]})
                p["qty"] -= qty
                if p["qty"] <= 0:
                    self.data["portfolio"].remove(p)
                self.data["journal"].append({"date": date, "type": "sell", "symbol": sym, "qty": qty, "price": price})
                return pnl, price / self.data["closed"][-1]["buy_price"] - 1, qty
        return None
