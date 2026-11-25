"""
اختبار تاريخي للنماذج الفنية الصاعدة (كسر خط العنق) على الأسهم النقية.

محدد مسبقاً قبل رؤية أي نتيجة:
  - 7 نماذج × نسختين (بدون/مع فوليوم) = 14 اختباراً
  - الأفق الأساسي للتقييم: 10 أيام (باقي الآفاق للاطلاع فقط)
  - دخول بافتتاح الشمعة التالية للكسر، وتكلفة التداول بعد الرسوم
  - فترة تهدئة 10 شموع بين إشارتين لنفس النموذج والسهم

  python pattern_lab.py                # بيانات حقيقية
  python pattern_lab.py --demo         # بيانات عشوائية (المفروض ما يلقط شي)
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import backtest, patterns

HORIZONS = backtest.HORIZONS["1day"]
PRIMARY_H = 10
WARMUP = 60


def process(code, df, cost, cooldown):
    sigs = patterns.detect_all(*(df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")))
    fr = backtest.forward_returns(df, HORIZONS)
    base = {H: np.nanmean(r[WARMUP:]) for H, r in fr.items()}
    dates, recs = df.index, []
    for sid, arr in sigs.items():
        last = -10**9
        for i in np.flatnonzero(arr):
            if i < WARMUP or i - last < cooldown:
                continue
            last = i
            for H in HORIZONS:
                r = fr[H][i]
                if not np.isnan(r):
                    recs.append((sid, code, dates[i], H, r - cost, r - base[H]))
    return recs, {k: int(v.sum()) for k, v in sigs.items()}, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, default=0.11, help="تكلفة التداول ذهاباً وإياباً % (رسوم سهم كابيتال ≈ 0.11)")
    ap.add_argument("--cooldown", type=int, default=10)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    pure = backtest.load_optional("shariah_pure")
    codes = sorted(pure) if pure else sorted(backtest.load("watchlists")["جميع الاسهم"])
    if a.demo:
        codes = codes[:60]
    if a.limit:
        codes = codes[:a.limit]

    t0 = time.time()
    def work(c):
        try:
            df = backtest.load_history(c, a.demo)
            return process(c, df, a.cost / 100, a.cooldown) if df is not None and len(df) > 300 else None
        except Exception as e:
            print(f"  ! {c}: {e}", file=sys.stderr)
            return None
    with ThreadPoolExecutor(a.workers) as ex:
        results = [r for r in ex.map(work, codes) if r]
    recs = [x for r in results for x in r[0]]
    years = sum(r[2] for r in results) / 250.0
    print(f"{len(results)}/{len(codes)} سهم | {len(recs):,} قياس | تكلفة {a.cost}% | تهدئة {a.cooldown} | {time.time() - t0:.0f}ث")
    if not recs:
        sys.exit("ما فيه إشارات")

    strategies = {}
    for k, nm in patterns.NAMES.items():
        strategies[k] = {"name": nm, "interval": "1day"}
        strategies[k + "_v"] = {"name": nm + " + فوليوم", "interval": "1day"}
    backtest.PRIMARY["1day"] = PRIMARY_H
    res = backtest.aggregate(recs, strategies, a.cost / 100)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "patterns_by_horizon.csv"), index=False, encoding="utf-8-sig")

    freq = {k: sum(r[1].get(k, 0) for r in results) for k in strategies}
    prim = res[res.primary].copy()
    order = {"قوية": 0, "واعدة": 1, "ضعيفة": 2, "عينة قليلة": 3}
    prim = prim.assign(_o=prim.grade.map(order)).sort_values(["_o", "t"], ascending=[True, False])
    print(f"\nالأفق الأساسي: {PRIMARY_H} أيام (محدد مسبقاً)")
    print(f"{'النموذج':34s}{'إشارات خام':>11s}{'n':>7s}{'أسهم':>6s}{'نجاح%':>7s}{'متوسط%':>8s}{'زيادة%':>8s}{'t':>6s}{'نصف1':>7s}{'نصف2':>7s}  التقييم")
    for r in prim.itertuples():
        print(f"{r.strategy[:32]:34s}{freq[r.sid]:11d}{r.n:7d}{r.stocks:6d}{r.win:7.1f}{r.avg:8.2f}{r.excess:8.2f}{r.t:6.1f}{r.first_half:7.2f}{r.second_half:7.2f}  {r.grade}")
    others = res[(res.primary.astype(bool) == False) & res.H.isin([5, 20])].pivot_table(index="strategy", columns="H", values="excess")
    print("\nللاطلاع فقط (زيادة % على أفق 5 و20 يوم):")
    for nm, row in others.iterrows():
        print(f"  {nm[:32]:34s} 5ي: {row.get(5, float('nan')):6.2f}   20ي: {row.get(20, float('nan')):6.2f}")
    print(f"\nقوية: {(prim.grade == 'قوية').sum()} | واعدة: {(prim.grade == 'واعدة').sum()} من {len(prim)} اختبار "
          f"(بالصدفة نتوقع ~{len(prim) * 0.05:.1f} بـ t>=2) | سنوات-أسهم: {years:,.0f}")
    print("التقييم: قوية = n>=100 و t>=3 | واعدة = t>=2 | كلاهما بزيادة موجبة بعد التكلفة في نصفي الفترة")


if __name__ == "__main__":
    main()
