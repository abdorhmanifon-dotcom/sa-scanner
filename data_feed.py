"""جلب بيانات أسهم تداول من Yahoo Finance (الرمز 2222 -> 2222.SR) وتجهيز الأطر الزمنية."""
from datetime import datetime, timedelta
import pandas as pd

TZ = "Asia/Riyadh"
MARKET_CLOSE = (15, 10)  # إغلاق تداول 15:00 + مزاد الإغلاق

_INTRADAY = {"5min": ("5m", "60d", 5), "15min": ("15m", "60d", 15),
             "30min": ("30m", "60d", 30), "60min": ("60m", "730d", 60)}

def _now():
    return pd.Timestamp.now(tz=TZ)

def _clean(df):
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    return df.dropna(subset=["close"])

def _download(code, interval, period, tries=4):
    import time
    import yfinance as yf
    for attempt in range(tries):
        try:
            df = yf.Ticker(f"{code}.SR").history(period=period, interval=interval, auto_adjust=False)
            break
        except Exception:  # مثل: database is locked عند الجلب المتوازي
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    if df is None or df.empty:
        return None
    df.index = df.index.tz_convert(TZ) if df.index.tz is not None else df.index.tz_localize(TZ)
    return _clean(df)

def fetch(code, interval, allow_partial=False):
    """يرجع DataFrame مرتب بالوقت وآخر شمعة فيه مكتملة (إلا لو allow_partial)."""
    now = _now()
    if interval in _INTRADAY:
        yf_int, period, minutes = _INTRADAY[interval]
        df = _download(code, yf_int, period)
        if df is None:
            return None
        if not allow_partial:
            df = df[df.index + timedelta(minutes=minutes) <= now]
        return df

    df = _download(code, "1d", "5y")
    if df is None:
        return None
    df.index = df.index.normalize()
    closed_today = now.hour * 60 + now.minute >= MARKET_CLOSE[0] * 60 + MARKET_CLOSE[1]
    if not allow_partial and not closed_today:
        df = df[df.index < now.normalize()]
    if interval == "1day":
        return df
    if interval == "1week":  # أسبوع تداول: الأحد إلى الخميس
        w = df.resample("W-THU").agg({"open": "first", "high": "max", "low": "min",
                                      "close": "last", "volume": "sum"}).dropna(subset=["close"])
        if not allow_partial and len(w) and (w.index[-1].normalize() > now.normalize() or
                                             (w.index[-1].normalize() == now.normalize() and not closed_today)):
            w = w.iloc[:-1]
        return w
    raise ValueError(f"إطار غير مدعوم: {interval}")

def synthetic_fetch(code, interval, allow_partial=False):
    """بيانات وهمية للتجربة بدون إنترنت (--demo)."""
    import sys
    sys.path.insert(0, "tests")
    from smoke_test import synthetic
    df = synthetic(900, seed=int(code) % 10_000)
    freq = {"5min": "5min", "15min": "15min", "30min": "30min", "60min": "60min", "1day": "D", "1week": "W-THU"}[interval]
    df.index = pd.date_range(end=_now().normalize(), periods=len(df), freq=freq, tz=TZ)
    return df
