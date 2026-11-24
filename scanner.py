"""
سكانر أسهم تداول: يطبق شروط (فلاتر) مساحة العمل على قائمة أسهم ويرسل النتائج لتليجرام.

أمثلة:
  python scanner.py --list-conditions
  python scanner.py --watchlist "جميع الاسهم" --intervals 1day,1week
  python scanner.py --conditions "شموع,سوبر" --symbols 1120,2222 --dry-run
  python scanner.py --demo --dry-run          # تجربة بدون إنترنت
  python scanner.py --test-telegram
"""
import argparse, json, os, sqlite3, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import charts, data_feed, engine, telegram_bot

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OPS = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b,
       "le": lambda a, b: a <= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}

def load(name):
    with open(os.path.join(DATA, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)

INTERVAL_AR = {"5min": "5 دقائق", "15min": "15 دقيقة", "30min": "30 دقيقة",
               "60min": "ساعة", "1day": "يومي", "1week": "أسبوعي"}
INTERVAL_PRIORITY = ["1day", "1week", "60min", "30min", "15min", "5min"]
DAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
SECTOR_AR = {"Basic Materials": "المواد الأساسية", "Financial Services": "الخدمات المالية",
             "Energy": "الطاقة", "Consumer Cyclical": "السلع الكمالية", "Consumer Defensive": "السلع الأساسية",
             "Healthcare": "الرعاية الصحية", "Industrials": "الصناعات", "Real Estate": "العقارات",
             "Technology": "التقنية", "Communication Services": "الاتصالات", "Utilities": "المرافق"}

def load_optional(name):
    path = os.path.join(DATA, f"{name}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def stock_label(code, stocks, names_ar):
    info = stocks.get(code, {})
    name = names_ar.get(code) or info.get("name") or ""
    sector = SECTOR_AR.get(info.get("sector", ""), info.get("sector", ""))
    return name, sector, info.get("industry", "")

def fmt_bar(ts, interval):
    t = pd.Timestamp(ts)
    fmt = "%Y-%m-%d %H:%M" if interval.endswith("min") else "%Y-%m-%d"
    return f"{DAYS_AR[t.weekday()]} {t.strftime(fmt)}"

def build_caption(code, events, label, px, chg, now, purify=None):
    name, sector, industry = label
    head = [f"📈 <b>{telegram_bot.esc(name)}</b> — <code>{code}</code>" if name else f"📈 سهم <code>{code}</code>"]
    if sector:
        head.append(f"🏷️ القطاع: {telegram_bot.esc(sector)}" + (f" ({telegram_bot.esc(industry)})" if industry else ""))
    if px:
        head.append(f"💰 {px:.2f} ({chg:+.1f}%)")
    if purify is not None:
        head.append(f"🕌 نقية (المقاصد 10/2026) — التطهير: {purify:.2f} ريال/سهم")
    tail = f"\n⏱️ رُصدت: {now:%Y-%m-%d %H:%M} (الرياض)"
    body, cap = ["\n🔔 <b>الأحداث:</b>"], None
    for ev in events:
        stat = ev.get("stat")
        stat_line = (f"\n   📊 تاريخياً: نجاح {stat['win']:.0f}% | متوسط {stat['avg']:+.1f}% بعد {stat['h']} {stat['unit']}"
                     f" | {stat['n']} إشارة [{stat['grade']}]") if stat else ""
        body.append(f"• <b>{telegram_bot.esc(ev['cond'])}</b> — {telegram_bot.esc(ev['names'])} [{ev['ivs']}]\n   🕒 {ev['when']}{stat_line}")
        cap = "\n".join(head + body) + tail
        if len(cap) > 1000:
            body.pop(); body.append("• …"); cap = "\n".join(head + body) + tail; break
    return cap or "\n".join(head) + tail

def term_supported(term, strategies):
    return term["id"] in strategies and term["op"] in OPS

def combine(results, ops):
    """and أقوى من or: نجمع الشروط المتتالية بـ and داخل مجموعات تربطها or."""
    groups, cur = [], [results[0]]
    for op, r in zip(ops, results[1:]):
        if op.lower() == "or":
            groups.append(cur); cur = [r]
        else:
            cur.append(r)
    groups.append(cur)
    return any(all(g) for g in groups)

def scan_symbol(code, needed, strategies, fetch_fn, allow_partial):
    """يرجع {strategy_id: (القيمة، وقت الشمعة)} لكل الاستراتيجيات المطلوبة لهذا السهم."""
    out, last, frames = {}, {}, {}
    by_interval = {}
    for sid in needed:
        by_interval.setdefault(strategies[sid]["interval"], []).append(sid)
    for interval, sids in by_interval.items():
        try:
            df = fetch_fn(code, interval, allow_partial)
        except Exception as e:
            print(f"  ! {code} {interval}: فشل جلب البيانات ({e})", file=sys.stderr)
            continue
        if df is None or len(df) < 60:
            continue
        ctx = engine.Context(df)
        asts = {sid: engine.parse_equation(strategies[sid]["equation"]) for sid in sids}
        for ast in asts.values():
            ctx.prepare(engine.referenced_names(ast))
        for sid in sids:
            try:
                res = engine.evaluate(strategies[sid]["equation"], df, ctx)
                out[sid] = (float(res[-1]) if not np.isnan(res[-1]) else 0.0, str(df.index[-1]))
            except Exception as e:
                print(f"  ! {code} {strategies[sid]['name']}: {e}", file=sys.stderr)
        frames[interval] = df.tail(300)
        last[interval] = float(df["close"].iloc[-1]), (float(df["close"].iloc[-1] / df["close"].iloc[-2] - 1) * 100)
    return out, last, frames

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watchlist", default="جميع الاسهم")
    ap.add_argument("--symbols", help="رموز مفصولة بفاصلة (تتجاوز القائمة)")
    ap.add_argument("--conditions", help="أسماء شروط مفصولة بفاصلة (الافتراضي: كل المدعومة)")
    ap.add_argument("--intervals", help="حصر الأطر الزمنية، مثل 1day,1week")
    ap.add_argument("--allow-partial", action="store_true", help="احسب على الشمعة الجارية غير المكتملة")
    ap.add_argument("--dry-run", action="store_true", help="اطبع بدل ما ترسل لتليجرام")
    ap.add_argument("--demo", action="store_true", help="بيانات وهمية بدون إنترنت")
    ap.add_argument("--list-conditions", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-charts", type=int, default=int(os.environ.get("MAX_CHARTS", 10)),
                    help="أقصى عدد أسهم يرسل لها شارت في التشغيل الواحد")
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--all-stocks", action="store_true", help="عطّل فلتر الأسهم النقية وامسح القوائم العادية")
    ap.add_argument("--include-nomu", action="store_true", help="أضف شركات السوق الموازية نمو (رموزها تبدأ بـ 9)")
    ap.add_argument("--db", default=os.path.join(DATA, "sent.sqlite"))
    a = ap.parse_args()

    try:  # تحميل .env إن وجد
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass

    if a.test_telegram:
        telegram_bot.send("✅ اختبار: السكانر متصل بتليجرام"); print("أُرسلت رسالة الاختبار"); return

    strategies, conditions, watchlists = load("strategies"), load("conditions"), load("watchlists")
    custom = load_optional("custom_strategies")  # استراتيجيات إضافية: كل واحدة تصير شرط مستقل
    strategies.update(custom)
    for sid, st in custom.items():
        conditions.append({"id": f"cc_{sid}", "name": st["name"], "ops": [],
                           "terms": [{"id": sid, "op": "gt", "value": "0"}]})
    stocks, names_ar = load_optional("stocks_ar"), load_optional("names_ar")
    stats_db = load_optional("strategy_stats")  # نتائج الاختبار التاريخي (إن وجدت)
    pure = load_optional("shariah_pure")  # {الرمز: مبلغ التطهير لكل سهم}
    allowed_intervals = set(a.intervals.split(",")) if a.intervals else None

    usable = []
    for c in conditions:
        why = None
        if not all(term_supported(t, strategies) for t in c["terms"]):
            why = "يعتمد على عمود غير موجود في الاستراتيجيات (مثل moneyflow)"
        elif allowed_intervals:
            keep = [t for t in c["terms"] if strategies[t["id"]]["interval"] in allowed_intervals]
            if len(keep) == len(c["terms"]):
                pass
            elif keep and all(o.lower() == "or" for o in c["ops"]):
                # شرط مربوط بـ OR: نكتفي بالاستراتيجيات اللي إطارها ضمن المحدد
                c["terms"], c["ops"] = keep, ["or"] * (len(keep) - 1)
            else:
                why = "خارج الأطر المحددة"
        c["_why"] = why
        if not why:
            usable.append(c)

    if a.list_conditions:
        for c in conditions:
            ivs = sorted({strategies[t["id"]]["interval"] for t in c["terms"] if t["id"] in strategies})
            print(f"{'✓' if not c['_why'] else '✗'} {c['name']:28s} الأطر: {','.join(ivs):22s} {c['_why'] or ''}")
        return
    if a.conditions:
        wanted = {x.strip() for x in a.conditions.split(",")}
        usable = [c for c in usable if c["name"] in wanted]
    if not usable:
        sys.exit("ما فيه شروط قابلة للتشغيل بهذي الإعدادات")

    if a.symbols:
        symbols = [x.strip() for x in a.symbols.split(",")]
    elif pure and not a.all_stocks:  # الأسهم النقية في السوق الرئيسي فقط (قائمة المقاصد)
        symbols = sorted(pure)
        print(f"الأسهم النقية (السوق الرئيسي): {len(symbols)} سهم")
    elif a.watchlist == "السوق الحالي":  # كل الأسهم المدرجة حالياً (رئيسية + نمو) من ملف الأسماء
        symbols = sorted(stocks)
    else:
        symbols = watchlists.get(a.watchlist)
    if not symbols:
        sys.exit(f"القائمة غير موجودة أو فاضية: {a.watchlist}")
    if not a.include_nomu:  # السوق الرئيسي فقط: رموز نمو تبدأ بـ 9
        before = len(symbols)
        symbols = [c for c in symbols if not c.startswith("9")]
        print(f"استثناء شركات نمو: {before - len(symbols)} سهم")
    if stocks and not a.symbols:  # تجاوز رموز لم تعد مدرجة (ما لها بيانات)
        before = len(symbols)
        symbols = [c for c in symbols if c in stocks or c.startswith("9")]
        if before != len(symbols):
            print(f"استثناء رموز غير مدرجة حالياً: {before - len(symbols)} سهم")

    needed = sorted({t["id"] for c in usable for t in c["terms"]})
    fetch_fn = data_feed.synthetic_fetch if a.demo else data_feed.fetch
    print(f"{len(symbols)} سهم × {len(usable)} شرط × {len(needed)} استراتيجية")

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        scans = list(ex.map(lambda s: scan_symbol(s, needed, strategies, fetch_fn, a.allow_partial), symbols))

    db = sqlite3.connect(a.db)
    db.execute("CREATE TABLE IF NOT EXISTS sent (key TEXT PRIMARY KEY, ts TEXT)")
    by_stock, new_keys = {}, []
    for code, (vals, last, frames) in zip(symbols, scans):
        for c in usable:
            if not all(t["id"] in vals for t in c["terms"]):
                continue  # بيانات ناقصة لهذا السهم
            res = [OPS[t["op"]](vals[t["id"]][0], float(t["value"])) for t in c["terms"]]
            if not combine(res, c["ops"]):
                continue
            fired = [t["id"] for t, r in zip(c["terms"], res) if r]
            key = f"{code}|{c['id']}|" + "|".join(sorted(vals[sid][1] for sid in fired))
            if db.execute("SELECT 1 FROM sent WHERE key=?", (key,)).fetchone():
                continue
            ivs = {strategies[sid]["interval"] for sid in fired}
            main_iv = next(i for i in INTERVAL_PRIORITY if i in ivs)
            latest = max(fired, key=lambda sid: vals[sid][1])
            entry = by_stock.setdefault(code, {"events": [], "last": last, "frames": frames})
            entry["events"].append({
                "cond": c["name"], "names": "، ".join(sorted({strategies[s]["name"] for s in fired})),
                "ivs": "، ".join(INTERVAL_AR[i] for i in INTERVAL_PRIORITY if i in ivs),
                "when": fmt_bar(vals[latest][1], strategies[latest]["interval"]), "iv": main_iv,
                "stat": max((stats_db[s] for s in fired if s in stats_db), key=lambda x: x["t"], default=None)})
            new_keys.append(key)

    if not by_stock:
        print(f"ما فيه إشارات جديدة ({time.time() - t0:.0f}ث)"); return

    now = pd.Timestamp.now(tz=data_feed.TZ)
    total = sum(len(e["events"]) for e in by_stock.values())

    # ملخص نصي: كل شرط والأسهم اللي حققته
    per_cond = {}
    for code, e in by_stock.items():
        for ev in e["events"]:
            per_cond.setdefault(ev["cond"], []).append(code)
    lines = [f"🔔 <b>{total} إشارة جديدة في {len(by_stock)} سهم</b>",
             f"📅 {DAYS_AR[now.weekday()]} {now:%Y-%m-%d %H:%M} (الرياض)"]
    for cond, codes in per_cond.items():
        shown = " ".join(f"<code>{c}</code>" for c in codes[:30]) + (f" +{len(codes) - 30}" if len(codes) > 30 else "")
        lines.append(f"\n<b>📊 {telegram_bot.esc(cond)}</b> ({len(codes)})\n{shown}")
    summary = "\n".join(lines)

    # الأسهم اللي تجيها شارت: الأكثر أحداثاً أولاً
    ranked = sorted(by_stock.items(), key=lambda kv: -len(kv[1]["events"]))
    chart_list = [] if a.no_charts else ranked[:a.max_charts]
    if chart_list and len(ranked) > len(chart_list):
        summary += f"\n\n📎 الشارت لأقوى {len(chart_list)} أسهم (الأكثر أحداثاً)"

    cards = []
    for code, e in chart_list:
        main_iv = e["events"][0]["iv"]
        px, chg = e["last"].get(main_iv, next(iter(e["last"].values()), (None, None)))
        label = stock_label(code, stocks, names_ar)
        caption = build_caption(code, e["events"], label, px, chg, now, pure.get(code))
        png = None
        if main_iv in e["frames"]:
            try:
                png = charts.make_chart(e["frames"][main_iv], code, main_iv, en_name="")
            except Exception as ex:
                print(f"  ! فشل رسم شارت {code}: {ex}", file=sys.stderr)
        cards.append((code, caption, png))

    if a.dry_run or a.demo:
        import re
        strip = lambda t: re.sub(r"<[^>]+>", "", t)
        print(strip(summary))
        os.makedirs("out_charts", exist_ok=True)
        for code, caption, png in cards:
            print("\n" + "-" * 40 + "\n" + strip(caption))
            if png:
                with open(f"out_charts/{code}.png", "wb") as f:
                    f.write(png)
        print(f"\n(تجربة: لم يُرسل شي، الشارتات في out_charts/)")
        return

    telegram_bot.send(summary)
    for code, caption, png in cards:
        time.sleep(1.5)  # حد تليجرام للرسائل المتتالية
        try:
            if png:
                telegram_bot.send_photo(png, caption)
            else:
                telegram_bot.send(caption)
        except Exception as ex:
            print(f"  ! فشل إرسال {code}: {ex}", file=sys.stderr)
    db.executemany("INSERT OR IGNORE INTO sent VALUES (?, datetime('now'))", [(k,) for k in new_keys])
    db.commit()
    print(f"أُرسلت {total} إشارة في {len(by_stock)} سهم ({len(cards)} شارت)")

if __name__ == "__main__":
    main()
