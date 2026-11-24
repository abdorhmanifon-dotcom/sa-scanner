"""رسم شارت الشموع للسهم (صورة PNG) مع المتوسطات والزقزاق وتحديد شمعة الإشارة."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import engine
from matplotlib.ticker import FuncFormatter

INTERVAL_EN = {"5min": "5m", "15min": "15m", "30min": "30m", "60min": "1H", "1day": "Daily", "1week": "Weekly"}
BG, FG, GRID = "#ffffff", "#1f2933", "#e4e7eb"
UP, DOWN = "#089981", "#f23645"

def zigzag_points(high, low, pct):
    """القمم والقيعان المؤكدة + آخر نقطة جارية، كقائمة (موضع، قيمة)."""
    p, direction, ext, ext_i = pct / 100.0, 0, None, 0
    hi, lo, hi_i, lo_i = high[0], low[0], 0, 0
    pts = []
    for i in range(len(high)):
        h, l = high[i], low[i]
        if direction == 0:
            if h > hi: hi, hi_i = h, i
            if l < lo: lo, lo_i = l, i
            if h >= lo * (1 + p) and lo_i <= i:
                pts.append((lo_i, lo)); direction, ext, ext_i = 1, h, i
            elif l <= hi * (1 - p):
                pts.append((hi_i, hi)); direction, ext, ext_i = -1, l, i
        elif direction == 1:
            if h > ext: ext, ext_i = h, i
            elif l <= ext * (1 - p):
                pts.append((ext_i, ext)); direction, ext, ext_i = -1, l, i
        else:
            if l < ext: ext, ext_i = l, i
            elif h >= ext * (1 + p):
                pts.append((ext_i, ext)); direction, ext, ext_i = 1, h, i
    if ext is not None:
        pts.append((ext_i, ext))
    return pts

def make_chart(df, code, interval, en_name="", bars=90, zz_pct=5.0):
    """يرجع bytes لصورة PNG. النصوص على الشارت لاتينية فقط (الأسماء العربية تروح في الكابشن)."""
    full = df.tail(300)
    close = full["close"]
    d = full.tail(bars)
    n, off = len(d), len(full) - len(d)
    x = np.arange(n)
    o, h, l, c, v = (d[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    colors = np.where(c >= o, UP, DOWN)

    fig, (ax, axv, axr) = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True, facecolor=BG,
                                       gridspec_kw={"height_ratios": [4, 1, 1.4], "hspace": 0.06})
    for a in (ax, axv, axr):
        a.set_facecolor(BG); a.tick_params(colors=FG, labelsize=8)
        a.grid(False)  # بدون خطوط شبكة (أفقية ولا رأسية)
        for sp in a.spines.values(): sp.set_color(GRID)
        a.yaxis.tick_right()  # الأسعار على اليمين
        a.yaxis.set_label_position("right")
    ax.vlines(x, l, h, colors=colors, linewidth=1)
    ax.bar(x, np.maximum(abs(c - o), (h - l) * 0.01), bottom=np.minimum(o, c), width=0.6, color=colors)
    axv.bar(x, v, width=0.6, color=colors, alpha=0.8)

    ax.axvspan(n - 1.5, n - 0.5, color="#ffc107", alpha=0.22)
    ax.annotate("▲", (n - 1, l[-1]), xytext=(0, -14), textcoords="offset points",
                ha="center", color="#e69500", fontsize=13)

    def _vol(v_):
        return f"{v_ / 1e6:.2f}M" if v_ >= 1e6 else (f"{v_ / 1e3:.0f}K" if v_ >= 1e3 else f"{v_:.0f}")
    def _tag(a_, y_, text, col):  # ملصق على المحور الأيمن نفسه
        a_.annotate(text, xy=(1.0, y_), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", va="center", ha="left", color="white", fontsize=8,
                    fontweight="bold", annotation_clip=False, zorder=10,
                    bbox=dict(boxstyle="square,pad=0.25", fc=col, ec="none"))
    _tag(ax, c[-1], f"{c[-1]:.2f}", colors[-1])
    _tag(axv, v[-1], _vol(v[-1]), colors[-1])

    rsi = engine._rsi(close.to_numpy(dtype=float), 14)[off:]
    axr.axhspan(30, 70, color="#f3f4f6", zorder=0)
    axr.axhline(70, color=DOWN, linewidth=0.8, linestyle="--")
    axr.axhline(30, color=UP, linewidth=0.8, linestyle="--")
    axr.axhline(50, color=GRID, linewidth=0.8)
    axr.plot(x, rsi, color="#7e57c2", linewidth=1.3)
    axr.set_ylim(0, 100); axr.set_yticks([30, 50, 70])
    if np.isfinite(rsi[-1]):
        axr.annotate(f"{rsi[-1]:.1f}", (n - 1, rsi[-1]), xytext=(4, 0), textcoords="offset points",
                     color="#7e57c2", fontsize=8, fontweight="bold", va="center")
    axr.text(0.005, 0.88, "RSI 14", transform=axr.transAxes, color=FG, fontsize=8, va="top")
    axv.text(0.005, 0.88, "Volume", transform=axv.transAxes, color=FG, fontsize=8, va="top")

    chg = (c[-1] / c[-2] - 1) * 100 if n > 1 else 0
    ax.set_title(f"{code}  {en_name}   |   {INTERVAL_EN.get(interval, interval)}   |   "
                 f"Close {c[-1]:.2f} ({chg:+.1f}%)", color=FG, fontsize=11, loc="left")
    fmt = "%d %b %H:%M" if interval.endswith("min") else "%d %b %y"
    ticks = np.linspace(0, n - 1, 6).astype(int)
    axr.set_xticks(ticks)
    axr.set_xticklabels([d.index[i].strftime(fmt) for i in ticks])
    axr.set_xlim(-1, n + 2.5)
    axv.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:g}K" if v >= 1e3 else f"{v:g}")))
    axv.tick_params(labelbottom=False)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
