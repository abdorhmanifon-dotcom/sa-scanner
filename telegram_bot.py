import html, os, requests

API = "https://api.telegram.org/bot{token}/{method}"

def send(text, token=None, chat_id=None):
    token = token or os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = chat_id or os.environ["TELEGRAM_CHAT_ID"]
    # حد تليجرام 4096 حرف: نقسم الرسالة عند أسطر كاملة
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 3800:
            chunks.append(cur); cur = ""
        cur += line + "\n"
    chunks.append(cur)
    for c in chunks:
        r = requests.post(API.format(token=token, method="sendMessage"),
                          data={"chat_id": chat_id, "text": c, "parse_mode": "HTML",
                                "disable_web_page_preview": True}, timeout=20)
        r.raise_for_status()

def esc(s):
    return html.escape(str(s))

def send_photo(png_bytes, caption, token=None, chat_id=None):
    token = token or os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = chat_id or os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(API.format(token=token, method="sendPhoto"),
                      data={"chat_id": chat_id, "caption": caption[:1024], "parse_mode": "HTML"},
                      files={"photo": ("chart.png", png_bytes, "image/png")}, timeout=40)
    r.raise_for_status()
