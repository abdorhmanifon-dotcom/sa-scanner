"""
كاشف النماذج الفنية الصاعدة. الإشارة = كسر خط العنق/المقاومة بإغلاق، وليس مجرد اكتمال الشكل.

القمم والقيعان من زقزاق نسبي بدون إعادة رسم: القمة/القاع ما يُعتمد إلا بعد انعكاس بنسبة pct%،
فكل ما نستخدمه عند الشمعة t كان معروفاً عند الشمعة t (لا استخدام لبيانات المستقبل).
الحدود (النسب والأيام) ثابتة ومحددة مسبقاً، ولا تُعدَّل بناءً على نتائج الاختبار.
"""
import numpy as np
import pandas as pd

NAMES = {
    "pt_db": "قاع مزدوج",
    "pt_ihs": "رأس وكتفين مقلوب",
    "pt_asc": "مثلث صاعد",
    "pt_rect": "نطاق (مستطيل) صاعد",
    "pt_sym": "مثلث متقارب",
    "pt_wedge": "وتد هابط",
    "pt_flag": "علم صاعد",
}
MAX_AGE = 40  # أقصى عدد شموع بين آخر قاع/قمة معتمدة وشمعة الكسر


def _near(a, b, tol):
    return abs(a - b) / b <= tol


def detect_all(o, h, l, c, v, pct=5.0, vol_mult=1.5):
    """يرجع {id: مصفوفة منطقية} لكل نموذج، ونسخة _v بشرط فوليوم الكسر >= vol_mult × متوسط 20 يوم."""
    n, p = len(c), pct / 100.0
    sig = {k: np.zeros(n, bool) for k in NAMES}
    mav = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    piv = []  # (idx, price, 'H'|'L')
    direction, ext, ext_i = 0, np.nan, 0
    hi, lo, hi_i, lo_i = h[0], l[0], 0, 0

    for t in range(n):
        ht, lt = h[t], l[t]
        # --- زقزاق نسبي (نفس المنطق المستخدم في الرسم والمحرك) ---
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

        if t < 60 or t == 0:
            continue

        def brk(level):  # أول إغلاق فوق المستوى
            return c[t] > level and c[t - 1] <= level

        if len(piv) >= 5 and piv[-1][2] == "L" and t - piv[-1][0] <= MAX_AGE:
            # --- رأس وكتفين مقلوب: L H L(رأس) H L ---
            (i1, L1, _), (_, H1, _), (_, Lh, _), (_, H2, _), (i3, L3, _) = piv[-5:]
            if (piv[-2][2] == "H" and Lh < L1 * 0.97 and Lh < L3 * 0.97 and _near(L3, L1, 0.06)
                    and _near(H2, H1, 0.05) and i3 - i1 <= 150 and brk(max(H1, H2))):
                sig["pt_ihs"][t] = True
        if not sig['pt_ihs'][t] and len(piv) >= 3 and piv[-1][2] == "L" and t - piv[-1][0] <= MAX_AGE:
            # --- قاع مزدوج: L H L ---
            (i1, L1, _), (_, H, _), (i2, L2, _) = piv[-3:]
            if (piv[-2][2] == "H" and _near(L2, L1, 0.03) and 10 <= i2 - i1 <= 80
                    and (H - min(L1, L2)) / min(L1, L2) >= 0.08 and brk(H)):
                sig["pt_db"][t] = True
        if not (sig['pt_ihs'][t] or sig['pt_db'][t]) and len(piv) >= 4 and piv[-1][2] == "L" and piv[-2][2] == "H" and t - piv[-1][0] <= MAX_AGE:
            # --- نماذج بقمتين وقاعين: H1 L1 H2 L2 ---
            (i0, H1, _), (_, L1, _), (_, H2, _), (i2, L2, _) = piv[-4:]
            if i2 - i0 <= 120:
                if _near(H2, H1, 0.015) and L2 >= L1 * 1.02 and brk(max(H1, H2)):
                    sig["pt_asc"][t] = True
                elif (_near(H2, H1, 0.03) and abs(L2 - L1) / L1 < 0.02
                      and (min(H1, H2) - max(L1, L2)) / max(L1, L2) >= 0.06 and brk(max(H1, H2))):
                    sig["pt_rect"][t] = True
                elif H2 <= H1 * 0.985 and L2 >= L1 * 1.015 and brk(H2):
                    sig["pt_sym"][t] = True
                elif H2 <= H1 * 0.985 and L2 <= L1 * 0.985 and (H2 - L2) <= 0.85 * (H1 - L1) and brk(H2):
                    sig["pt_wedge"][t] = True
        # --- علم صاعد: سارية >= 15% ثم تماسك 3-12 شمعة بتراجع <= 38% من السارية ---
        if t >= 30 and c[t] > c[t - 1]:
            w0 = t - 13
            pole_hi_i = w0 + int(np.argmax(h[w0:t - 3]))  # القمة بين t-13 و t-4
            k = t - pole_hi_i - 1
            if 3 <= k <= 12:
                pole_lo = l[max(0, pole_hi_i - 15):pole_hi_i + 1].min()
                top = h[pole_hi_i]
                if pole_lo > 0 and top / pole_lo - 1 >= 0.15:
                    seg_h, seg_l = h[pole_hi_i + 1:t].max(), l[pole_hi_i + 1:t].min()
                    if (seg_h <= top * 1.005 and (top - seg_l) / (top - pole_lo) <= 0.38
                            and (seg_h - seg_l) / top <= 0.12 and brk(seg_h)):
                        sig["pt_flag"][t] = True

    out = dict(sig)
    volok = np.where(np.isnan(mav), False, v >= vol_mult * mav)
    for k in NAMES:
        out[k + "_v"] = sig[k] & volok
    return out
