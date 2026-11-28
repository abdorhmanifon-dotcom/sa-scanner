"""
يفحص أمثلة نموذج 5-0 (الصاعد) اللي ترسمها بنفسك على بياناتها الحقيقية:
  1) أي مقياس زقزاق (نسبة %) يطلع نقاطك O X A B C كقمم وقيعان متتالية؟
  2) ماذا كان يصير لو دخلت بعد تأكيد C: هل لمس الهدف D (50% من BC) أو وقف الخسارة، ومتى؟

الأمثلة في data/harmonic_examples.json (تُضاف بنفس الشكل).
  python check_examples.py            # بيانات حقيقية
  python check_examples.py --demo     # بيانات مصنوعة من نقاط المثال (لفحص الأداة فقط)
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import backtest

PCTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 25]
TYPES = {"O": "L", "X": "H", "A": "L", "B": "H", "C": "L"}  # 5-0 صاعد
STOP_BELOW_C = 0.01
TIME_STOPS = [20, 60, 120]


def pivots_online(h, l, pct):
    """قمم/قيعان الزقزاق: (موضع، سعر، نوع، موضع التأكيد). التأكيد = شمعة الانعكاس (بدون إعادة رسم)."""
    p, piv = pct / 100.0, []
    direction, ext, ext_i = 0, np.nan, 0
    hi, lo, hi_i, lo_i = h[0], l[0], 0, 0
    for t in range(len(h)):
        ht, lt = h[t], l[t]
        if direction == 0:
            if ht > hi: hi, hi_i = ht, t
            if lt < lo: lo, lo_i = lt, t
            if ht >= lo * (1 + p) and lo_i <= t:
                piv.append((lo_i, lo, "L", t)); direction, ext, ext_i = 1, ht, t
            elif lt <= hi * (1 - p):
                piv.append((hi_i, hi, "H", t)); direction, ext, ext_i = -1, lt, t
        elif direction == 1:
            if ht > ext: ext, ext_i = ht, t
            elif lt <= ext * (1 - p):
                piv.append((ext_i, ext, "H", t)); direction, ext, ext_i = -1, lt, t
        else:
            if lt < ext: ext, ext_i = lt, t
            elif ht >= ext * (1 + p):
                piv.append((ext_i, ext, "L", t)); direction, ext, ext_i = 1, ht, t
    return piv


def match_point(piv, kind, price, date, dates, day_tol=7, px_tol=0.015):
    best, best_gap = None, None
    for j, (i, pr, ty, _) in enumerate(piv):
        if ty != kind or abs(pr / price - 1) > px_tol:
            continue
        gap = abs((dates[i] - date).days)
        if gap <= day_tol and (best is None or gap < best_gap):
            best, best_gap = j, gap
    return best


def simulate(df, c_pivot, b_price, bars_after):
    """دخول بافتتاح الشمعة بعد تأكيد C. هدف D=50% من BC، وقف: إغلاق أقل من C×(1-1%)."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    ci, cprice, _, conf = c_pivot
    e = conf + 1
    if e >= len(df):
        return None
    entry, D, stop = o[e], cprice + 0.5 * (b_price - cprice), cprice * (1 - STOP_BELOW_C)
    out = {"entry_date": dates[e].date(), "entry": round(entry, 2), "D50": round(D, 2),
           "D618": round(cprice + 0.618 * (b_price - cprice), 2), "stop": round(stop, 2)}
    t_hit = next((k for k in range(e, len(df)) if h[k] >= D), None)
    s_hit = next((k for k in range(e, len(df)) if c[k] < stop), None)
    out["hit_D"] = None if t_hit is None else (dates[t_hit].date(), t_hit - e)
    out["hit_stop"] = None if s_hit is None else (dates[s_hit].date(), s_hit - e)
    rows = []
    for T in TIME_STOPS:
        end = min(e + T, len(df) - 1)
        t_ok = t_hit is not None and t_hit <= end
        s_ok = s_hit is not None and s_hit <= end
        if t_ok and (not s_ok or t_hit < s_hit):
            ex, why = max(D, o[t_hit]) if o[t_hit] > D else D, "الهدف"
        elif s_ok:
            ex, why = c[s_hit], "الوقف"
        else:
            ex, why = c[end], "الوقت"
        rows.append((T, why, ex / entry - 1))
    out["results"] = rows
    return out


def demo_df(points):
    """بيانات مصنوعة من نقاط المثال: لفحص الأداة فقط (مو بيانات السوق)."""
    rng = np.random.default_rng(1)
    pts = sorted(((pd.Timestamp(d), p) for p, d in points.values()))
    pts = [(pts[0][0] - pd.Timedelta(days=60), pts[0][1] * 1.15)] + pts  # المسار ينزل إلى O ليكون قاعاً فعلياً
    pts += [(pts[-1][0] + pd.Timedelta(days=45), 44.0), (pts[-1][0] + pd.Timedelta(days=60), 40.5),
            (pts[-1][0] + pd.Timedelta(days=110), 49.0)]
    idx = pd.bdate_range(pts[0][0] - pd.Timedelta(days=60), pts[-1][0] + pd.Timedelta(days=20))
    x = np.array([d.value for d in idx], float)
    c = np.interp(x, [d.value for d, _ in pts], [p for _, p in pts])
    # ارتدادات صغيرة داخل الموجات الكبيرة كما في الواقع
    c = c * (1 + 0.008 * np.sin(np.arange(len(c)) / 2.2) + rng.normal(0, 0.004, len(c)))
    for d, p in pts[1:6]:  # ثبّت النقاط الخمس بدقة
        k = idx.get_indexer([d], method="nearest")[0]
        c[k] = p
    h, l = c * 1.004, c * 0.996
    for d, p, up in [(d, p, TYPES[k] == "H") for k, (p, d) in points.items() for d in [pd.Timestamp(d)]]:
        k = idx.get_indexer([d], method="nearest")[0]
        h[k] = max(h[k], p) if up else h[k]; l[k] = min(l[k], p) if not up else l[k]
        c[k] = p
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e6}, index=idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--file", default=os.path.join(backtest.DATA, "harmonic_examples.json"))
    a = ap.parse_args()
    for ex in json.load(open(a.file, encoding="utf-8")):
        print("=" * 78)
        print(ex["name"], "|", ex["code"])
        pts = {k: (float(v[0]), pd.Timestamp(v[1])) for k, v in ex["points"].items()}
        df = demo_df({k: (p, d.strftime("%Y-%m-%d")) for k, (p, d) in pts.items()}) if a.demo \
            else backtest.load_history(ex["code"])
        if df is None:
            print("ما فيه بيانات كافية"); continue
        df = df.copy(); df.index = pd.DatetimeIndex(df.index).tz_localize(None) if df.index.tz is not None else df.index
        h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
        dates = df.index
        O, X, A, B, C = (pts[k][0] for k in "OXABC")
        r1, r2 = (B - A) / (X - A), (B - C) / (B - A)
        print(f"النسب من أسعارك: AB/XA = {r1:.3f} (المطلوب 1.13-1.618) | BC/AB = {r2:.3f} (المطلوب >= 1.618) | "
              f"D50 = {C + 0.5 * (B - C):.2f} | D61.8 = {C + 0.618 * (B - C):.2f}")
        print(f"\n{'زقزاق%':>7s}{'مطابقة':>8s}{'متتالية':>9s}{'قمم/قيعان بين O وC':>20s}   تأكيد C (وقت التعرف الفعلي)")
        clean = []
        for pct in PCTS:
            piv = pivots_online(h, l, pct)
            m = {k: match_point(piv, TYPES[k], pts[k][0], pts[k][1], dates) for k in "OXABC"}
            n_ok = sum(v is not None for v in m.values())
            consec = n_ok == 5 and all(m[k2] - m[k1] == 1 for k1, k2 in zip("OXAB", "XABC"))
            extra = (m["C"] - m["O"] - 4) if n_ok == 5 and m["C"] > m["O"] else None
            conf = dates[piv[m["C"]][3]].date() if m["C"] is not None else None
            print(f"{pct:7d}{n_ok:>6d}/5{'  نعم' if consec else '   لا':>9s}{(extra if extra is not None else '-'):>20}   {conf or '-'}")
            if consec:
                clean.append((pct, piv, m))
        # --- تشخيص 1: أسعارك مقابل أعلى/أدنى فعلي في نافذة ±5 أيام ---
        print("\nتشخيص: أسعارك مقابل أعلى/أدنى سعر فعلي حول كل تاريخ (±5 أيام)")
        for k in "OXABC":
            d, price = pts[k][1], pts[k][0]
            msk = (dates >= d - pd.Timedelta(days=5)) & (dates <= d + pd.Timedelta(days=5))
            seg = (h if TYPES[k] == "H" else l)[msk]
            if len(seg) == 0:
                print(f"  {k}: لا بيانات حول {d.date()}"); continue
            j = int(seg.argmax() if TYPES[k] == "H" else seg.argmin())
            real = seg[j]
            print(f"  {k}: سعرك {price:.2f} | الفعلي {real:.2f} بتاريخ {dates[msk][j].date()} | فرق {(price / real - 1) * 100:+.1f}%")
        # --- تشخيص 2: أي نقطة ناقصة عند كل مقياس وأقرب قمة/قاع لها ---
        for pct in (6, 8, 10):
            piv = pivots_online(h, l, pct)
            miss = [k for k in "OXABC" if match_point(piv, TYPES[k], pts[k][0], pts[k][1], dates) is None]
            if not miss:
                continue
            print(f"\n  عند {pct}%: ناقص {', '.join(miss)}")
            for k in miss:
                cands = [(abs((dates[i] - pts[k][1]).days), dates[i].date(), pr) for i, pr, ty, _ in piv if ty == TYPES[k]]
                cands.sort()
                if cands:
                    g, dt, pr = cands[0]
                    print(f"     {k}: أقرب {'قمة' if TYPES[k] == 'H' else 'قاع'} بالزقزاق = {pr:.2f} بتاريخ {dt} (فرق {g} يوم، سعرك {pts[k][0]:.2f})")
        # --- تشخيص 3: تسلسل القمم والقيعان اللي يشوفها الزقزاق بين O وC ---
        for pct in (8, 10):
            piv = pivots_online(h, l, pct)
            seq = [(dates[i].date(), pr, ty) for i, pr, ty, _ in piv
                   if pts["O"][1] - pd.Timedelta(days=15) <= dates[i] <= pts["C"][1] + pd.Timedelta(days=15)]
            print(f"\n  تسلسل الزقزاق {pct}% من قبل O إلى بعد C:")
            print("    " + " ← ".join(f"{('ق' if ty == 'H' else 'ع')}{pr:.2f} ({dt.strftime('%y-%m-%d')})" for dt, pr, ty in seq))
        if not clean:
            print("\nما فيه مقياس زقزاق من الجدول يطلع نقاطك الخمس كقمم وقيعان متتالية (أو التواريخ/الأسعار تحتاج مراجعة).")
            continue
        lo, hi = clean[0][0], clean[-1][0]
        print(f"\nالمقاييس اللي تطلع نموذجك نظيفاً: من {lo}% إلى {hi}%")
        pct, piv, m = clean[0]
        res = simulate(df, piv[m["C"]], pts["B"][0], 0)
        print(f"\nمحاكاة عند زقزاق {pct}% (أصغر مقياس نظيف): دخول بعد تأكيد C")
        if res is None:
            print("  C لسه ما تأكد"); continue
        print(f"  دخول {res['entry_date']} بسعر {res['entry']} | الهدف D50 = {res['D50']} (D61.8 = {res['D618']}) | الوقف = {res['stop']} (إغلاق تحت)")
        print(f"  لمس الهدف: {res['hit_D'] and (str(res['hit_D'][0]) + f' بعد {res['hit_D'][1]} شمعة') or 'لا'}"
              f" | كسر الوقف: {res['hit_stop'] and (str(res['hit_stop'][0]) + f' بعد {res['hit_stop'][1]} شمعة') or 'لا'}")
        for T, why, r in res["results"]:
            print(f"  حد زمني {T:3d} شمعة: خرج بـ{why}: {r * 100:+.1f}%")


if __name__ == "__main__":
    main()
