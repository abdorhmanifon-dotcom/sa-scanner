"""
اختبار تاريخي للاستراتيجيات (اليومية والأسبوعية) على الأسهم النقية.

الفكرة: كل استراتيجية تعطي قيمة لكل شمعة في التاريخ. نجمع الشموع اللي طلعت فيها إشارة، وندخل
بسعر افتتاح الشمعة التالية، ونقيس العائد بعد عدة فترات، ونقارنه بمتوسط السهم في أي يوم عادي.

  python backtest.py                 # الأسهم النقية، كل الاستراتيجيات
  python backtest.py --demo          # بيانات وهمية للتجربة بدون إنترنت
  python backtest.py --cost 0.3 --cooldown 5
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import data_feed, engine

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OPS = {"gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "ge": lambda a, b: a >= b,
       "le": lambda a, b: a <= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}
HORIZONS = {"1day": [1, 3, 5, 10, 20], "1week": [1, 2, 4, 8]}
PRIMARY = {"1day": 5, "1week": 4}
UNIT = {"1day": "أيام", "1week": "أسابيع"}
WARMUP = 60


def load(name):
    with open(os.path.join(DATA, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def load_optional(name):
    p = os.path.join(DATA, f"{name}.json")
    return load(name) if os.path.exists(p) else {}


def to_weekly(df):
    return df.resample("W-THU").agg({"open": "first", "high": "max", "low": "min",
                                     "close": "last", "volume": "sum"}).dropna(subset=["close"])


def load_history(code, demo=False):
    if demo:
        sys.path.insert(0, os.path.join(os.path.dirname(DATA), "tests"))
        from smoke_test import synthetic
        df = synthetic(1800, seed=int(code) % 10_000)
        df.index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(df))
        return df
    df = data_feed._download(code, "1d", "max")
    if df is None or len(df) < 300:
        return None
    df.index = df.index.normalize()
    return df[~df.index.duplicated()]


def testable_strategies(strategies, conditions):
    """الاستراتيجيات اللي تعطي إشارات فعلاً: اللي داخل الشروط + الإضافية. تُرجع {id: (op, value)}."""
    out = {}
    for c in conditions:
        for t in c["terms"]:
            if t["id"] in strategies and t["op"] in OPS and strategies[t["id"]]["interval"] in HORIZONS:
                out.setdefault(t["id"], (t["op"], float(t["value"])))
    return out


def forward_returns(df, horizons):
    """ret[H][i] = close[i+H] / open[i+1] - 1  (دخول افتتاح الشمعة التالية، خروج إغلاق i+H).
    نتجاهل النوافذ اللي فيها قفزة يومية > 12% (حد تداول ±10%، فغالباً خطأ بيانات من تجزئة/أسهم منحة)."""
    o, c, n = df["open"].to_numpy(float), df["close"].to_numpy(float), len(df)
    glitch = np.zeros(n, bool)
    glitch[1:] = np.abs(c[1:] / c[:-1] - 1) > 0.12
    cum = np.cumsum(glitch)
    res = {}
    for H in horizons:
        r = np.full(n, np.nan)
        if n > H + 1:
            r[:n - H - 1] = c[H:n - 1] / o[1:n - H] - 1
            r[:n - H - 1][(cum[H:n - 1] - cum[:n - H - 1]) > 0] = np.nan
        res[H] = r
    return res


def process_stock(code, daily, tests, strategies, cost, cooldown_cfg):
    recs = []
    for interval in ("1day", "1week"):
        df = daily if interval == "1day" else to_weekly(daily)
        if len(df) < WARMUP + 40:
            continue
        ids = [s for s in tests if strategies[s]["interval"] == interval]
        if not ids:
            continue
        ctx = engine.Context(df)
        for s in ids:
            ctx.prepare(engine.referenced_names(engine.parse_equation(strategies[s]["equation"])))
        fr = forward_returns(df, HORIZONS[interval])
        base = {H: np.nanmean(r[WARMUP:]) for H, r in fr.items()}
        dates = df.index
        for s in ids:
            try:
                vals = engine.evaluate(strategies[s]["equation"], df, ctx)
            except Exception:
                continue
            op, thr = tests[s]
            sig = np.where(np.isnan(vals), False, OPS[op](vals, thr))
            sig[:WARMUP] = False
            last = -10**9
            for i in np.flatnonzero(sig):
                if i - last < cooldown_cfg[interval]:
                    continue
                last = i
                for H in HORIZONS[interval]:
                    r = fr[H][i]
                    if np.isnan(r):
                        continue
                    recs.append((s, code, dates[i], H, r - cost, r - base[H]))
    return recs


def grade(n, t, exc, h1, h2):
    """معايير متشددة: نختبر عشرات الاستراتيجيات، فبعضها يطلع جيد بالصدفة (t>=2 يحصل بالصدفة ~5%)."""
    if n < 100:
        return "عينة قليلة"
    if t >= 3 and exc > 0 and h1 > 0 and h2 > 0:
        return "قوية"
    if t >= 2 and exc > 0 and h1 > 0 and h2 > 0:
        return "واعدة"
    return "ضعيفة"


def aggregate(recs, strategies, cost=0.0):
    """cost (كنسبة عشرية): تُخصم من الزيادة قبل حساب المتوسط وt والنصفين، فالتقييم بعد الرسوم."""
    df = pd.DataFrame(recs, columns=["sid", "code", "date", "H", "ret", "exc"])
    df["exc"] = df["exc"] - cost
    rows = []
    for (sid, H), g in df.groupby(["sid", "H"]):
        n = len(g)
        win, avg, med = (g.ret > 0).mean() * 100, g.ret.mean() * 100, g.ret.median() * 100
        gains, losses = g.ret[g.ret > 0].sum(), -g.ret[g.ret < 0].sum()
        pf = gains / losses if losses > 0 else np.nan
        exc = g.exc.mean() * 100
        by_date = g.groupby("date").exc.mean()
        sd = by_date.std(ddof=1)
        t = by_date.mean() / (sd / np.sqrt(len(by_date))) if len(by_date) > 2 and sd > 0 else 0.0
        mid = g.date.sort_values().iloc[n // 2]
        h1, h2 = g[g.date < mid].exc.mean() * 100, g[g.date >= mid].exc.mean() * 100
        iv = strategies[sid]["interval"]
        rows.append({"sid": sid, "strategy": strategies[sid]["name"], "interval": iv, "H": H,
                     "n": n, "stocks": g.code.nunique(), "win": round(win, 1), "avg": round(avg, 2),
                     "median": round(med, 2), "pf": round(pf, 2) if pf == pf else None,
                     "excess": round(exc, 2), "t": round(t, 2), "first_half": round(h1, 2),
                     "second_half": round(h2, 2), "grade": grade(n, t, exc, h1, h2),
                     "primary": H == PRIMARY[iv]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, default=0.3, help="تكلفة التداول ذهاباً وإياباً بالنسبة المئوية (افتراض)")
    ap.add_argument("--cooldown", type=int, default=5, help="أيام التهدئة بين إشارتين لنفس السهم (يومي)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--limit", type=int, help="حد أقصى لعدد الأسهم (للتجربة)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    strategies, conditions = load("strategies"), load("conditions")
    for sid, st in load_optional("custom_strategies").items():
        strategies[sid] = st
        conditions.append({"id": f"cc_{sid}", "name": st["name"], "ops": [],
                           "terms": [{"id": sid, "op": "gt", "value": "0"}]})
    tests = testable_strategies(strategies, conditions)
    pure = load_optional("shariah_pure")
    codes = sorted(pure) if pure else sorted(load("watchlists")["جميع الاسهم"])
    if a.demo:
        codes = codes[:40]
    if a.limit:
        codes = codes[:a.limit]
    cost = a.cost / 100
    cd = {"1day": a.cooldown, "1week": max(2, a.cooldown // 3)}
    print(f"{len(codes)} سهم | {len(tests)} استراتيجية يومية/أسبوعية | تكلفة {a.cost}% | تهدئة {a.cooldown}")

    t0 = time.time()
    def work(code):
        try:
            df = load_history(code, a.demo)
            return process_stock(code, df, tests, strategies, cost, cd) if df is not None else None
        except Exception as e:
            print(f"  ! {code}: {e}", file=sys.stderr)
            return None
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(work, codes))
    ok = [r for r in results if r]
    recs = [x for r in ok for x in r]
    print(f"أسهم فيها بيانات كافية: {len(ok)}/{len(codes)} | إشارات مسجلة: {len(recs):,} | {time.time() - t0:.0f}ث")
    if not recs:
        sys.exit("ما فيه إشارات")

    res = aggregate(recs, strategies, cost)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "by_horizon.csv"), index=False, encoding="utf-8-sig")
    prim = res[res.primary].copy()
    prim.to_csv(os.path.join(a.out, "summary.csv"), index=False, encoding="utf-8-sig")

    stats = {}
    for r in prim.itertuples():
        stats[r.sid] = {"name": r.strategy, "interval": r.interval, "h": int(r.H), "unit": UNIT[r.interval],
                        "n": int(r.n), "win": float(r.win), "avg": float(r.avg), "excess": float(r.excess),
                        "t": float(r.t), "grade": r.grade}
    stats_path = os.path.join(a.out if a.demo else DATA, "strategy_stats.json")  # التجريبي لا يلوث بيانات المشروع
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    order = {"قوية": 0, "واعدة": 1, "ضعيفة": 2, "عينة قليلة": 3}
    prim = prim.assign(_o=prim.grade.map(order)).sort_values(["_o", "excess"], ascending=[True, False])
    print(f"\n{'الاستراتيجية':34s}{'إطار':6s}{'n':>7s}{'نجاح%':>7s}{'متوسط%':>8s}{'زيادة%':>8s}{'t':>6s}{'نصف1':>7s}{'نصف2':>7s}  التقييم")
    for r in prim.itertuples():
        print(f"{r.strategy[:32]:34s}{'ي' if r.interval == '1day' else 'أ':6s}{r.n:7d}{r.win:7.1f}{r.avg:8.2f}{r.excess:8.2f}{r.t:6.1f}{r.first_half:7.2f}{r.second_half:7.2f}  {r.grade}")
    print("\nالتقييم: قوية = n>=100 و t>=3 | واعدة = t>=2 (تحتاج تأكيد) | كلاهما بزيادة موجبة في نصفي الفترة | ضعيفة = غير ذلك")
    print(f"عدد الاستراتيجيات القوية: {(prim.grade == 'قوية').sum()} من {len(prim)}")


if __name__ == "__main__":
    main()
