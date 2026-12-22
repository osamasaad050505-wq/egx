"""Encryption shared with the phone app (same format as WebCrypto):
key = PBKDF2-SHA256(APP_PIN, salt, iter) -> AES-256-GCM.  Files in docs/ are public on
GitHub Pages, so everything personal is stored only encrypted."""
import os, json, base64, datetime as dt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = ROOT
META = os.path.join(DOCS, "meta.json")
VAULT = os.path.join(DOCS, "vault.enc")
APPDATA = os.path.join(DOCS, "app.enc")
ITER = 310000
b64, unb64 = (lambda b: base64.b64encode(b).decode()), base64.b64decode

DEFAULT = {"portfolio": [], "closed": [], "journal": [], "discipline": {"events": []},
           "settings": {"profile": "متوسط", "capital": None, "bank_rate": 0.1885, "monthly_amount": 3000,
                        "sharia_only": False, "sharia": None}}


def _key():
    pin = os.getenv("APP_PIN")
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
        self.key = _key()
        self.data = json.loads(json.dumps(DEFAULT))
        if self.key and os.path.exists(VAULT):
            self.data.update(decrypt(open(VAULT).read(), self.key))
            for k, v in DEFAULT["settings"].items():
                self.data["settings"].setdefault(k, v)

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
                p["buy_price"] = round((p["qty"] * p["buy_price"] + qty * price) / q, 4)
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
