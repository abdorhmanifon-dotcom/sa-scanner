"""
اختبار نموذج 5-0 الصاعد (X قمة ← A قاع ← B قمة فوق X ← C قاع ← ارتداد نحو D = 50% من BC).

القواعد محددة قبل رؤية أي نتيجة:
  النموذج: A < X < B ، AB/XA بين 1.13 و1.618 ، منطقة C: BC بين 1.618 و2.24 من AB (O غير مطلوبة)
  الزقزاق (بدون إعادة رسم): الأساسي 10% ؛ 8% و12% للاطلاع فقط
  الدخول (4 قواعد، كلها بافتتاح الشمعة التالية للإشارة):
    E1 أول لمس لمنطقة C | E2 داخل المنطقة: شمعة صاعدة تغلق فوق أعلى الشمعة السابقة
    E3 تأكيد الزقزاق للقاع C | E4 مثل E2 مع RSI(14) <= 35 خلال آخر 5 شموع
  الخروج: هدف D = C + 0.5(B - C) (C = أدنى سعر وقت الدخول) | وقف: إغلاق أقل من (القاع × 0.99)
          (E1: أقل من نهاية المنطقة × 0.99) | خروج زمني: 60 شمعة (أساسي) ، 20 و120 للاطلاع
  إذا لمس الهدف والوقف في نفس الشمعة: نعتبر الوقف (متحفظ). صفقة واحدة مفتوحة لكل سهم وقاعدة.
  python harmonic_lab.py [--demo] [--cost 0.11]
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import backtest, engine

SCALES = [8, 10, 12]
TIME_STOPS = [20, 60, 120]
PRIMARY = (10, 60)
VARIANTS = {"E1": "لمس منطقة C", "E2": "شمعة تأكيد داخل المنطقة", "E3": "تأكيد الزقزاق للقاع", "E4": "شمعة تأكيد + RSI"}
AB_LO, AB_HI, BC_LO, BC_HI = 1.13, 1.618, 1.618, 2.24


def find_signals(h, l, o, c, rsi, pct):
    """يرجع قائمة إشارات: (نوع، موضع الإشارة t، B، C_now، حد الوقف). الدخول عند افتتاح t+1."""
    n, p = len(c), pct / 100.0
    piv = []
    direction, ext, ext_i = 0, np.nan, 0
    hi, lo, hi_i, lo_i = h[0], l[0], 0, 0
    armed, out = None, []
    for t in range(n):
        ht, lt, before = h[t], l[t], len(piv)
        if direction == 0:
            if ht > hi: hi, hi_i = ht, t
            if lt < lo: lo, lo_i = lt, t
            if ht >= lo * (1 + p) and lo_i <= t:
                piv.append((lo_i, lo, "L")); direction, ext, ext_i = 1, ht, t
            elif lt <= hi * (1 - p):
                piv.append((hi_i, hi, "H")); direction, ext, ext_i = -1, lt, t
        elif direction == 1:
            if ht > ext: ext, ext_i = ht, t
            elif lt <= ext * (1 - p):
                piv.append((ext_i, ext, "H")); direction, ext, ext_i = -1, lt, t
        else:
            if lt < ext: ext, ext_i = lt, t
            elif ht >= ext * (1 + p):
                piv.append((ext_i, ext, "L")); direction, ext, ext_i = 1, ht, t

        if len(piv) > before:  # ظهر قمة/قاع جديد
            if armed is not None and piv[-1][2] == "L":  # تأكّد C
                C, B, AB = piv[-1][1], armed["B"], armed["AB"]
                if BC_LO * AB <= B - C <= BC_HI * AB:
                    out.append(("E3", t, B, C, C * 0.99))
            armed = None
            if len(piv) >= 3 and [x[2] for x in piv[-3:]] == ["H", "L", "H"]:
                X, A, B = piv[-3][1], piv[-2][1], piv[-1][1]
                if A < X < B and AB_LO <= (B - A) / (X - A) <= AB_HI:
                    armed = {"B": B, "AB": B - A, "lowest": lt, "touch": None, "dead": False,
                             "e1": False, "e2": False, "e4": False, "c1": B - BC_LO * (B - A), "c2": B - BC_HI * (B - A)}
            continue

        if armed is not None and direction == -1 and t >= 1:
            a = armed
            a["lowest"] = min(a["lowest"], lt)
            if a["lowest"] < a["c2"]:
                a["dead"] = True
            if a["touch"] is None and lt <= a["c1"]:
                a["touch"] = t
                if not a["dead"] and not a["e1"]:
                    a["e1"] = True
                    out.append(("E1", t, a["B"], a["lowest"], a["c2"] * 0.99))
            if a["touch"] is not None and not a["dead"] and t > a["touch"] and c[t] > o[t] and c[t] > h[t - 1]:
                if not a["e2"]:
                    a["e2"] = True
                    out.append(("E2", t, a["B"], a["lowest"], a["lowest"] * 0.99))
                if not a["e4"] and np.nanmin(rsi[max(0, t - 4):t + 1]) <= 35:
                    a["e4"] = True
                    out.append(("E4", t, a["B"], a["lowest"], a["lowest"] * 0.99))
    return out


def sim(o, h, l, c, e, entry, D, stop, T, cost):
    """محاكاة صفقة دخلت بسعر entry عند الشمعة e: (عائد صافٍ، سبب، شموع، موضع الخروج)."""
    end = min(e + T, len(c) - 1)
    for k in range(e, end + 1):
        if c[k] < stop:
            return c[k] / entry - 1 - cost, "وقف", k - e + 1, k
        if h[k] >= D:
            return max(D, o[k]) / entry - 1 - cost, "هدف", k - e + 1, k
    return c[end] / entry - 1 - cost, "وقت", end - e + 1, end


def trade(o, h, l, c, t, B, c_now, stop, T, cost):
    """الصفقة الحقيقية: دخول بافتتاح t+1. يرجع (عائد، سبب، شموع، خروج، سعر الدخول، الهدف) أو None."""
    e = t + 1
    if e >= len(c):
        return None
    entry = o[e]
    D = c_now + 0.5 * (B - c_now)
    if not (stop < entry < D):  # دخول فوق الهدف أو تحت الوقف: لا نتداول
        return None
    return sim(o, h, l, c, e, entry, D, stop, T, cost) + (entry, D)


NULL_K = 30
WARMUP = 60


def null_mean(o, h, l, c, rel_stop, rel_tgt, T, cost, rng):
    """متوسط عائد NULL_K صفقات عشوائية في نفس السهم بنفس نسبة الوقف والهدف والمدة."""
    n = len(c)
    hi = n - T - 2
    if hi <= WARMUP:
        return None
    rs = []
    for e in rng.integers(WARMUP, hi, NULL_K):
        entry = o[e]
        rs.append(sim(o, h, l, c, int(e), entry, entry * rel_tgt, entry * rel_stop, T, cost)[0])
    return float(np.mean(rs))


def process(code, df, cost):
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    rsi = engine._rsi(c, 14)
    rng = np.random.default_rng(int(code))
    dates, recs = df.index, []
    for pct in SCALES:
        sigs = find_signals(h, l, o, c, rsi, pct)
        for var in VARIANTS:
            for T in TIME_STOPS:
                busy = -1
                for v, t, B, c_now, stop in sigs:
                    if v != var or t + 1 <= busy:
                        continue
                    r = trade(o, h, l, c, t, B, c_now, stop, T, cost)
                    if r is None:
                        continue
                    ret, why, bars, k, entry, D = r
                    busy = k
                    nm = null_mean(o, h, l, c, stop / entry, D / entry, T, cost, rng)
                    if nm is None:
                        continue
                    recs.append((var, pct, T, code, dates[t + 1], ret, why, bars, ret - nm))
    return recs


def summarize(df):
    rows = []
    for (var, pct, T), g in df.groupby(["var", "pct", "T"]):
        n = len(g)
        if n < 5:
            continue
        by_d = g.groupby("date").exc.mean()
        sd = by_d.std(ddof=1)
        t = by_d.mean() / (sd / np.sqrt(len(by_d))) if len(by_d) > 2 and sd > 0 else 0.0
        mid = g.date.sort_values().iloc[n // 2]
        h1, h2 = g[g.date < mid].exc.mean() * 100, g[g.date >= mid].exc.mean() * 100
        wins, losses = g.ret[g.ret > 0], g.ret[g.ret <= 0]
        rows.append({"var": var, "pct": pct, "T": T, "n": n, "stocks": g.code.nunique(),
                     "win": (g.ret > 0).mean() * 100, "avg": g.ret.mean() * 100,
                     "avg_win": wins.mean() * 100 if len(wins) else 0.0,
                     "avg_loss": losses.mean() * 100 if len(losses) else 0.0,
                     "tgt": (g.why == "هدف").mean() * 100, "stp": (g.why == "وقف").mean() * 100,
                     "tim": (g.why == "وقت").mean() * 100, "bars": g.bars.mean(),
                     "exc": g.exc.mean() * 100, "t": t, "h1": h1, "h2": h2,
                     "grade": backtest.grade(n, t, g.exc.mean() * 100, h1, h2)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, default=0.11)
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

    def work(code):
        try:
            df = backtest.load_history(code, a.demo)
            return process(code, df, a.cost / 100) if df is not None and len(df) > 300 else None
        except Exception as e:
            print(f"  ! {code}: {e}", file=sys.stderr)
            return None
    with ThreadPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(work, codes) if r is not None]
    recs = [x for r in res for x in r]
    print(f"{len(res)}/{len(codes)} سهم | {len(recs):,} صفقة محاكاة | تكلفة {a.cost}% | {time.time() - t0:.0f}ث")
    if not recs:
        sys.exit("ما فيه صفقات")
    df = pd.DataFrame(recs, columns=["var", "pct", "T", "code", "date", "ret", "why", "bars", "exc"])
    s = summarize(df)
    os.makedirs(a.out, exist_ok=True)
    s.to_csv(os.path.join(a.out, "harmonic.csv"), index=False, encoding="utf-8-sig")
    hdr = f"{'القاعدة':26s}{'زقزاق':>6s}{'مدة':>5s}{'n':>6s}{'أسهم':>6s}{'نجاح%':>7s}{'متوسط%':>8s}{'ربح/خسارة%':>13s}{'هدف/وقف/وقت %':>17s}{'زيادة%':>8s}{'t':>6s}{'نصف1':>7s}{'نصف2':>7s}  التقييم"

    def show(r):
        print(f"{VARIANTS[r.var][:24]:26s}{r.pct:5d}%{r.T:5d}{r.n:6d}{r.stocks:6d}{r.win:7.1f}{r.avg:8.2f}"
              f"{r.avg_win:7.1f}/{r.avg_loss:5.1f}{r.tgt:6.0f}/{r.stp:3.0f}/{r.tim:3.0f}{r.exc:8.2f}{r.t:6.1f}{r.h1:7.2f}{r.h2:7.2f}  {r.grade}")
    print(f"\nالاختبارات الأساسية (زقزاق {PRIMARY[0]}% ومدة {PRIMARY[1]} شمعة، محددة مسبقاً):")
    print(hdr)
    prim = s[(s.pct == PRIMARY[0]) & (s["T"] == PRIMARY[1])]
    for r in prim.itertuples():
        show(r)
    print("\nللاطلاع فقط (مقاييس ومدد أخرى: لا نختار منها الأفضل):")
    print(hdr)
    for r in s[~((s.pct == PRIMARY[0]) & (s["T"] == PRIMARY[1]))].sort_values(["var", "pct", "T"]).itertuples():
        show(r)
    print(f"\nأساسي: قوية {int((prim.grade == 'قوية').sum())} | واعدة {int((prim.grade == 'واعدة').sum())} من {len(prim)} "
          f"(بالصدفة نتوقع ~{len(prim) * 0.05:.1f} بـ t>=2)")
    print("زيادة% = عائد الصفقة بعد التكلفة ناقص متوسط 30 صفقة عشوائية في نفس السهم بنفس الهدف والوقف والمدة | التقييم: قوية t>=3 ، واعدة t>=2 ، ونصفا الفترة موجبان")


if __name__ == "__main__":
    main()
