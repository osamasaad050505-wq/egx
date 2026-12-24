"""Telegram daily message + Google News headlines."""
import os, html, urllib.parse
import requests


def app_url():
    repo = os.getenv("GITHUB_REPOSITORY", "")
    if "/" in repo:
        o, r = repo.split("/", 1)
        return f"https://{o.lower()}.github.io/{r}/"
    return None


def fetch_news(query, n=3, days=7):
    try:
        import feedparser
        q = urllib.parse.quote(f'"{query}" when:{days}d')
        f = feedparser.parse(f"https://news.google.com/rss/search?q={q}&hl=ar&gl=EG&ceid=EG:ar")
        return [{"title": e.title, "link": e.link, "date": e.get("published", "")[:16]} for e in f.entries[:n]]
    except Exception:
        return []


ICON = {"check": "🟠", "buy": "🟢", "sell": "🔴", "watch": "🟡", "wait": "⏸️", "ok": "✅"}


def message(p):
    L = [f"<b>📊 البورصة النهارده ({p['date']})</b>", f"{p['regime']['name']}: {html.escape(p['regime']['tip'])}", ""]
    L += [f"{ICON[x['kind']]} {html.escape(x['text'])}" for x in p["plan"]]
    if p.get("change"):
        L += ["", "🔄 " + html.escape(p["change"])]
    mk = p.get("market") or {}
    adv = mk.get("advice")
    if adv:
        L += ["", f"<b>📈 السوق: {html.escape(adv['title'])}</b> ({html.escape(adv['text'])})"]
        L += [f"👈 {html.escape(x)}" for x in adv["steps"][:3]]
    pp = p.get("paper")
    if pp:
        L += ["", f"🎮 المحفظة الوهمية: {pp['ret']:+.1%} | شهادة البنك في نفس المدة: {pp['bank']['bank']:+.1%}"]
    url = app_url()
    if url:
        L += ["", f'📱 <a href="{url}">افتح التطبيق</a>']
    return "\n".join(L)


def send(text, log=print):
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data={"chat_id": chat, "text": text[:4000], "parse_mode": "HTML",
                            "disable_web_page_preview": "true"}, timeout=30)
    except Exception as ex:
        log(f"فشل الإرسال لتيليجرام: {ex}")


def send_telegram(payload, log=print):
    ch = (payload.get("mine") or {}).get("changes") or []
    if ch:
        send("<b>🔔 «لو كنت مكاني»: النصيحة اتغيرت</b>\n" + "\n".join(
            f"• <b>{html.escape(c['name'])}</b>: {c['old']} ← <b>{c['new']}</b>\n   {html.escape(c['text'])}" for c in ch), log)
    send(message(payload), log)
