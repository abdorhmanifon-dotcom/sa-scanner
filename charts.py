"""رسم شارت الشموع للسهم (صورة PNG) مع المتوسطات والزقزاق وتحديد شمعة الإشارة."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INTERVAL_EN = {"5min": "5m", "15min": "15m", "30min": "30m", "60min": "1H", "1day": "Daily", "1week": "Weekly"}
BG, FG, GRID = "#0f1720", "#d7dde5", "#1e2a38"
UP, DOWN = "#26a69a", "#ef5350"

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
    mas = {n: close.rolling(n).mean() for n in (20, 50, 200)}
    d = full.tail(bars)
    n, off = len(d), len(full) - len(d)
    x = np.arange(n)
    o, h, l, c, v = (d[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    colors = np.where(c >= o, UP, DOWN)

    fig, (ax, axv) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, facecolor=BG,
                                  gridspec_kw={"height_ratios": [4, 1], "hspace": 0.05})
    for a in (ax, axv):
        a.set_facecolor(BG); a.tick_params(colors=FG, labelsize=8)
        a.grid(color=GRID, linewidth=0.6)
        for s in a.spines.values(): s.set_color(GRID)
    ax.vlines(x, l, h, colors=colors, linewidth=1)
    ax.bar(x, np.maximum(abs(c - o), (h - l) * 0.01), bottom=np.minimum(o, c), width=0.6, color=colors)
    axv.bar(x, v, width=0.6, color=colors, alpha=0.8)

    for (nm, s), col in zip(mas.items(), ("#f2c94c", "#56ccf2", "#bb6bd9")):
        y = s.iloc[off:].to_numpy()
        if np.isfinite(y).sum() > 5:
            ax.plot(x, y, color=col, linewidth=1.1, label=f"MA{nm}")

    pts = [(i - off, val) for i, val in zigzag_points(full["high"].to_numpy(), full["low"].to_numpy(), zz_pct) if i >= off]
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#ffffff", linewidth=1, linestyle="--",
                alpha=0.7, label=f"ZigZag {zz_pct:g}%")

    ax.axvspan(n - 1.5, n - 0.5, color="#f2c94c", alpha=0.15)
    ax.annotate("▲", (n - 1, l[-1]), xytext=(0, -14), textcoords="offset points",
                ha="center", color="#f2c94c", fontsize=13)
    ax.legend(loc="upper left", fontsize=7, facecolor=BG, edgecolor=GRID, labelcolor=FG, ncol=4)

    chg = (c[-1] / c[-2] - 1) * 100 if n > 1 else 0
    ax.set_title(f"{code}  {en_name}   |   {INTERVAL_EN.get(interval, interval)}   |   "
                 f"Close {c[-1]:.2f} ({chg:+.1f}%)", color=FG, fontsize=11, loc="left")
    fmt = "%d %b %H:%M" if interval.endswith("min") else "%d %b %y"
    ticks = np.linspace(0, n - 1, 6).astype(int)
    axv.set_xticks(ticks)
    axv.set_xticklabels([d.index[i].strftime(fmt) for i in ticks])
    axv.set_xlim(-1, n + 1)
    axv.yaxis.get_offset_text().set_color(FG)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
