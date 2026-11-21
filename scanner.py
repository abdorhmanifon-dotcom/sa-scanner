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

import data_feed, engine, telegram_bot

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OPS = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b,
       "le": lambda a, b: a <= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}

def load(name):
    with open(os.path.join(DATA, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)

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
    out, last = {}, {}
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
        last[interval] = float(df["close"].iloc[-1]), (float(df["close"].iloc[-1] / df["close"].iloc[-2] - 1) * 100)
    return out, last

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
    ap.add_argument("--db", default=os.path.join(DATA, "sent.sqlite"))
    a = ap.parse_args()

    try:  # تحميل .env إن وجد
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass

    if a.test_telegram:
        telegram_bot.send("✅ اختبار: السكانر متصل بتليجرام"); print("أُرسلت رسالة الاختبار"); return

    strategies, conditions, watchlists = load("strategies"), load("conditions"), load("watchlists")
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

    symbols = [s.strip() for s in a.symbols.split(",")] if a.symbols else watchlists.get(a.watchlist)
    if not symbols:
        sys.exit(f"القائمة غير موجودة أو فاضية: {a.watchlist}")

    needed = sorted({t["id"] for c in usable for t in c["terms"]})
    fetch_fn = data_feed.synthetic_fetch if a.demo else data_feed.fetch
    print(f"{len(symbols)} سهم × {len(usable)} شرط × {len(needed)} استراتيجية")

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        scans = list(ex.map(lambda s: scan_symbol(s, needed, strategies, fetch_fn, a.allow_partial), symbols))

    db = sqlite3.connect(a.db)
    db.execute("CREATE TABLE IF NOT EXISTS sent (key TEXT PRIMARY KEY, ts TEXT)")
    hits = {}
    for code, (vals, last) in zip(symbols, scans):
        for c in usable:
            if not all(t["id"] in vals for t in c["terms"]):
                continue  # بيانات ناقصة لهذا السهم
            res = [OPS[t["op"]](vals[t["id"]][0], float(t["value"])) for t in c["terms"]]
            if not combine(res, c["ops"]):
                continue
            fired = [t["id"] for t, r in zip(c["terms"], res) if r]
            bars = "|".join(sorted(vals[sid][1] for sid in fired))
            key = f"{code}|{c['id']}|{bars}"
            if db.execute("SELECT 1 FROM sent WHERE key=?", (key,)).fetchone():
                continue
            price = next(iter(last.values()), (None, None))
            hits.setdefault(c["name"], []).append((code, fired, price, key))

    if not hits:
        print(f"ما فيه إشارات جديدة ({time.time() - t0:.0f}ث)"); return

    lines = []
    for name, items in hits.items():
        lines.append(f"\n<b>📊 {telegram_bot.esc(name)}</b> ({len(items)})")
        for code, fired, (px, chg), _ in items:
            names = "، ".join(sorted({strategies[s]["name"] for s in fired}))
            tail = f" — {px:.2f} ({chg:+.1f}%)" if px else ""
            lines.append(f"• <code>{code}</code>{tail}\n   <i>{telegram_bot.esc(names)}</i>")
    msg = "🔔 <b>إشارات جديدة</b>" + "\n".join(lines)

    if a.dry_run or a.demo:
        import re; print(re.sub(r"<[^>]+>", "", msg))
    else:
        telegram_bot.send(msg)
        for items in hits.values():
            db.executemany("INSERT OR IGNORE INTO sent VALUES (?, datetime('now'))", [(k[3],) for k in items])
        db.commit()
        print(f"أُرسلت {sum(len(v) for v in hits.values())} إشارة")

if __name__ == "__main__":
    main()
