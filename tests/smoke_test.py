"""اختبار سريع: كل معادلات الملف تنقرأ وتنحسب على بيانات تجريبية."""
import json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import engine

def synthetic(n=1200, seed=1):
    rng = np.random.default_rng(seed)
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.004, n))
    hi = np.maximum(op, close) * (1 + abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(op, close) * (1 - abs(rng.normal(0, 0.006, n)))
    vol = rng.integers(1e5, 5e6, n).astype(float)
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": vol})

if __name__ == "__main__":
    strategies = json.load(open("data/strategies.json"))
    df, bad = synthetic(), []
    for st in strategies.values():
        try:
            engine.evaluate(st["equation"], df)
        except Exception as e:
            bad.append((st["name"], repr(e)))
    print(f"{len(strategies) - len(bad)}/{len(strategies)} معادلة اشتغلت")
    for b in bad:
        print("خطأ:", b)
    sys.exit(1 if bad else 0)
