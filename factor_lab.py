"""
مختبر العوامل: يرتّب الأسهم كل يوم حسب عوامل (زخم، قرب قمة 52 أسبوع، تذبذب منخفض، تجميع فوليوم ...)
ويقيس: هل الأسهم الأعلى ترتيباً تتفوق فعلاً على باقي السوق بعد التكلفة؟

  python factor_lab.py                 # الأسهم النقية، بيانات حقيقية
  python factor_lab.py --demo          # بيانات عشوائية (الفحص: المفروض ما يلقط شي)
  python factor_lab.py --demo-momentum # بيانات فيها زخم مزروع (الفحص: المفروض يلقطه)
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import backtest

DATA = backtest.DATA
HORIZONS = [5, 10, 20]
MIN_STOCKS = 40


# ------------------------------------------------------------------ العوامل
def factors(P):
    c, h, v = P["close"], P["high"], P["volume"]
    ret = c.pct_change()
    return {
        "زخم 6 أشهر (بدون آخر شهر)": c.shift(21) / c.shift(126) - 1,
        "زخم 3 أشهر":               c.shift(5) / c.shift(63) - 1,
        "قرب قمة 52 أسبوع":         c / h.rolling(250, min_periods=200).max(),
        "تذبذب منخفض (60 يوم)":     -ret.rolling(60, min_periods=50).std(),
        "تجميع فوليوم":              v.rolling(20).mean() / v.rolling(100, min_periods=80).mean(),
        "فوق متوسط 100":             c / c.rolling(100, min_periods=80).mean() - 1,
        "ارتداد قصير (5 أيام)":      -(c / c.shift(5) - 1),
    }


# مركّبات محددة مسبقاً (قبل رؤية أي نتيجة) لتجنب التفصيل على البيانات
COMPOSITES = {
    "مركّب: زخم + قرب القمة": ["زخم 6 أشهر (بدون آخر شهر)", "قرب قمة 52 أسبوع"],
    "مركّب: زخم + قمة + تجميع": ["زخم 6 أشهر (بدون آخر شهر)", "قرب قمة 52 أسبوع", "تجميع فوليوم"],
    "مركّب: هادئ صاعد": ["تذبذب منخفض (60 يوم)", "قرب قمة 52 أسبوع", "زخم 3 أشهر"],
}


def cs_rank(F):
    return F.rank(axis=1, pct=True)


def build_panel(hist):
    fields = ["open", "high", "low", "close", "volume"]
    return {f: pd.DataFrame({k: d[f] for k, d in hist.items()}).sort_index() for f in fields}


def forward(P, H):
    c, o = P["close"], P["open"]
    g = (c.pct_change().abs() > 0.12)  # حد تداول ±10%: قفزة أكبر غالباً خطأ بيانات
    cumg = g.cumsum()
    fwd = c.shift(-H) / o.shift(-1) - 1
    return fwd.mask((cumg.shift(-H) - cumg) > 0), g


# ------------------------------------------------------------------ القياس
def evaluate(F, fwd, H, cost):
    """يقيس عاملاً/مركباً: IC وخمسيات، بعينات غير متداخلة (كل H يوم)."""
    rows = []
    dates = F.index[250::H]
    for d in dates:
        f, r = F.loc[d], fwd.loc[d]
        m = f.notna() & r.notna()
        if m.sum() < MIN_STOCKS:
            continue
        f, r = f[m], r[m]
        rk = f.rank(pct=True)
        q = np.ceil(rk * 5).clip(1, 5)
        qm = r.groupby(q).mean()
        if 1 not in qm.index or 5 not in qm.index:
            continue
        rows.append((d, rk.corr(r.rank()), qm[5] - r.mean(), qm[5] - qm[1], r.mean()))
    if len(rows) < 30:
        return None
    x = pd.DataFrame(rows, columns=["d", "ic", "q5x", "spread", "mkt"]).set_index("d")
    x["q5x_net"] = x.q5x - cost
    def tstat(s):
        sd = s.std(ddof=1)
        return s.mean() / (sd / np.sqrt(len(s))) if sd > 0 else 0.0
    half = len(x) // 2
    h1, h2 = x.q5x_net.iloc[:half].mean() * 100, x.q5x_net.iloc[half:].mean() * 100
    t = tstat(x.q5x_net)
    return {"n": len(x), "ic": x.ic.mean(), "ic_t": tstat(x.ic), "q5x": x.q5x.mean() * 100,
            "q5x_net": x.q5x_net.mean() * 100, "spread": x.spread.mean() * 100, "t": t,
            "h1": h1, "h2": h2, "mkt": x.mkt.mean() * 100}


def grade(r):
    if r is None or r["n"] < 40:
        return "عينة قليلة"
    if r["t"] >= 3 and r["h1"] > 0 and r["h2"] > 0:
        return "قوية"
    if r["t"] >= 2 and r["h1"] > 0 and r["h2"] > 0:
        return "واعدة"
    return "ضعيفة"


# ------------------------------------------------------------------ بيانات تجريبية
def synthetic_hist(codes, momentum=False, n=1800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    hist = {}
    for k, code in enumerate(codes):
        drift = 0.0
        rets = np.empty(n)
        for i in range(n):
            if momentum:  # انجراف خاص بالسهم يتغير ببطء => زخم حقيقي مزروع
                drift = 0.995 * drift + rng.normal(0, 0.0004)
            rets[i] = drift + rng.normal(0, 0.018)
        close = 20 * np.exp(np.cumsum(rets))
        op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
        hi = np.maximum(op, close) * (1 + abs(rng.normal(0, 0.005, n)))
        lo = np.minimum(op, close) * (1 - abs(rng.normal(0, 0.005, n)))
        vol = rng.integers(2e5, 4e6, n).astype(float)
        hist[code] = pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", type=float, default=0.3, help="تكلفة التداول ذهاباً وإياباً % (افتراض)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-momentum", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    pure = backtest.load_optional("shariah_pure")
    codes = sorted(pure) if pure else sorted(backtest.load("watchlists")["جميع الاسهم"])
    if a.limit:
        codes = codes[:a.limit]
    t0 = time.time()
    if a.demo or a.demo_momentum:
        codes = [f"{1000 + i}" for i in range(70)]
        hist = synthetic_hist(codes, momentum=a.demo_momentum)
    else:
        def work(c):
            try:
                return c, backtest.load_history(c)
            except Exception as e:
                print(f"  ! {c}: {e}", file=sys.stderr)
                return c, None
        with ThreadPoolExecutor(a.workers) as ex:
            hist = {c: d for c, d in ex.map(work, codes) if d is not None and len(d) >= 400}
    print(f"{len(hist)}/{len(codes)} سهم فيها بيانات كافية | {time.time() - t0:.0f}ث | تكلفة {a.cost}%")
    P = build_panel(hist)
    c = P["close"]
    glitch = (c.pct_change().abs() > 0.12)
    recent_bad = glitch.rolling(250, min_periods=1).sum() > 0  # قفزة في آخر 250 يوم: نستبعد السهم من الترتيب
    F = {k: v.mask(recent_bad) for k, v in factors(P).items()}
    ranks = {k: cs_rank(v) for k, v in F.items()}
    for name, parts in COMPOSITES.items():
        stack = sum(ranks[p] for p in parts) / len(parts)
        F[name] = stack

    cost = a.cost / 100
    out, nrows = [], 0
    for H in HORIZONS:
        fwd, _ = forward(P, H)
        for name, Fx in F.items():
            r = evaluate(Fx, fwd, H, cost)
            if r:
                out.append({"factor": name, "H": H, "grade": grade(r), **r})
    res = pd.DataFrame(out)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "factors.csv"), index=False, encoding="utf-8-sig")

    order = {"قوية": 0, "واعدة": 1, "ضعيفة": 2, "عينة قليلة": 3}
    res = res.assign(_o=res.grade.map(order)).sort_values(["_o", "t"], ascending=[True, False])
    print(f"\n{'العامل':30s}{'أفق':>4s}{'n':>5s}{'IC':>7s}{'t(IC)':>7s}{'أعلى20%':>9s}{'صافي%':>7s}{'أعلى-أدنى%':>11s}{'t':>6s}{'نصف1':>7s}{'نصف2':>7s}  التقييم")
    for r in res.itertuples():
        print(f"{r.factor[:28]:30s}{r.H:4d}{r.n:5d}{r.ic:7.3f}{r.ic_t:7.1f}{r.q5x:9.2f}{r.q5x_net:7.2f}{r.spread:11.2f}{r.t:6.1f}{r.h1:7.2f}{r.h2:7.2f}  {r.grade}")
    strong = res[res.grade.isin(["قوية", "واعدة"])]
    print(f"\nالتقييم: قوية = t>=3 | واعدة = t>=2 | كلاهما بصافي زيادة موجب في نصفي الفترة (بعد التكلفة) | الأفق بالأيام")
    print(f"قوية: {(res.grade == 'قوية').sum()} | واعدة: {(res.grade == 'واعدة').sum()} من {len(res)} اختبار"
          f" (بالصدفة المحضة نتوقع نحو {len(res) * 0.05:.0f} بتقييم t>=2)")

    # ترتيب اليوم (أحدث تاريخ) بالمركب الأول: للعرض فقط، مو توصية
    key = list(COMPOSITES)[0]
    last = F[key].iloc[-1].dropna().sort_values(ascending=False)
    stocks = backtest.load_optional("stocks_ar")
    top = [{"code": k, "name": stocks.get(k, {}).get("name", ""), "score": round(float(v), 3)}
           for k, v in last.head(a.top).items()]
    snap = {"date": str(F[key].index[-1].date()), "model": key, "top": top}
    with open(os.path.join(a.out, "latest_rank.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=1)
    print(f"\nأعلى {a.top} حسب «{key}» بتاريخ {snap['date']} (ترتيب للعرض، ليس توصية):")
    for i, t in enumerate(top, 1):
        print(f"  {i:2d}. {t['code']} {t['name']}  ({t['score']})")


if __name__ == "__main__":
    main()
