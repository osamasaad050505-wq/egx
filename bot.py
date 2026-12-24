"""Telegram commands (optional — the phone app does all of this instantly).
اشتريت COMI 500 9.5  |  بعت COMI 500 10.2  |  محفظتي  |  مساعدة"""
import os, re
import requests
from vault import Vault
from notify import app_url

ROOT = os.path.dirname(os.path.abspath(__file__))
OFFSET = os.path.join(ROOT, "state", "tg_offset.txt")
AR = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
HELP = """🤖 أوامر البوت:
🟢 اشتريت COMI 500 9.5
🔴 بعت COMI 500 10.2
💼 محفظتي
الأسهل إنك تسجل من التطبيق، لأنه بيسجل في ساعتها. أما البوت فبيرد خلال 4 ساعات."""


def reply(chat, text):
    tok = os.getenv("TELEGRAM_TOKEN")
    requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": text[:4000]}, timeout=30)


def handle(v, text, chat):
    t = text.strip().translate(AR)
    m = re.match(r"^/?(اشتريت|شريت|buy|بعت|بيع|sell)\s+([A-Za-z]{3,6})\s+([\d,]+)\s+([\d.]+)", t, re.I)
    if m:
        act, sym = m.group(1).lower(), m.group(2).upper()
        qty, price = int(m.group(3).replace(",", "")), float(m.group(4))
        if act in ("اشتريت", "شريت", "buy"):
            v.buy(sym, qty, price)
            return reply(chat, f"✅ اتسجل شراء {qty:,} سهم {sym} بسعر {price}.")
        r = v.sell(sym, qty, price)
        if not r:
            return reply(chat, f"❌ مش لاقي {sym} في محفظتك.")
        pnl, pct, q = r
        return reply(chat, f"{'🎉' if pnl >= 0 else '📉'} اتسجل بيع {q:,} سهم {sym}. "
                           f"{'كسبت' if pnl >= 0 else 'خسرت'} {abs(pnl):,.0f} جنيه ({pct:+.1%}).")
    if "محفظ" in t or "portfolio" in t.lower():
        pf = v.data["portfolio"]
        lines = [f"• {p['symbol']}: {p['qty']:,} سهم بسعر {p['buy_price']}" for p in pf] or ["محفظتك فاضية."]
        return reply(chat, "💼 محفظتك:\n" + "\n".join(lines))
    url = app_url()
    return reply(chat, HELP + (f"\n\n📱 التطبيق: {url}" if url else ""))


def process_commands(v, log=print):
    tok, me = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not me or not v.ok:
        return
    os.makedirs(os.path.dirname(OFFSET), exist_ok=True)
    off = int(open(OFFSET).read().strip() or 0) if os.path.exists(OFFSET) else 0
    try:
        ups = requests.post(f"https://api.telegram.org/bot{tok}/getUpdates",
                            data={"offset": off + 1, "timeout": 0}, timeout=30).json().get("result", [])
    except Exception as ex:
        return log(f"تيليجرام: {ex}")
    for u in ups:
        off = max(off, u["update_id"])
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) == str(me) and msg.get("text"):
            try:
                handle(v, msg["text"], me)
            except Exception as ex:
                reply(me, f"حصل خطأ: {ex}")
    open(OFFSET, "w").write(str(off))
    if ups:
        v.save()


if __name__ == "__main__":
    process_commands(Vault())
