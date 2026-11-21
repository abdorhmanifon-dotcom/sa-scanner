# سكانر أسهم تداول → تليجرام

يقرأ معادلات ملف مساحة العمل (123 استراتيجية + 22 شرط) ويطبقها على أسهم تداول، ويرسل لتليجرام الأسهم اللي تحقق الشروط.

## التشغيل
```bash
pip install -r requirements.txt
cp .env.example .env        # عبّي التوكن ورقم المحادثة
python scanner.py --test-telegram
python scanner.py --list-conditions
python scanner.py --demo --dry-run                                  # تجربة بدون إنترنت
python scanner.py --watchlist "جميع الاسهم" --intervals 1day,1week --dry-run
python scanner.py --watchlist "جميع الاسهم" --intervals 1day,1week   # إرسال فعلي
```
- **توكن البوت**: من @BotFather. **رقم المحادثة**: أرسل رسالة للبوت ثم افتح `https://api.telegram.org/bot<TOKEN>/getUpdates`.
- التكرار ممنوع: كل (سهم + شرط + شمعة) يُرسل مرة وحدة فقط (ملف `data/sent.sqlite`).

## الجدولة (cron، توقيت السيرفر UTC؛ الرياض = UTC+3)
```
# بعد إغلاق السوق 15:15 الرياض، الأحد-الخميس: يومي + أسبوعي
15 12 * * 0-4  cd /path/tadawul_scanner && python scanner.py --intervals 1day,1week
# كل ساعة أثناء الجلسة: الأطر الساعية والأقل
5 8-11 * * 0-4 cd /path/tadawul_scanner && python scanner.py --intervals 60min,30min,15min,5min
```

## الملفات
| ملف | وظيفته |
|---|---|
| `extract_workspace.py` | يستخرج الاستراتيجيات والشروط والقوائم من `.utws` إلى `data/*.json` |
| `engine.py` | يقرأ ويحسب المعادلات (زقزاق، RSI، بولينجر، إيشيموكو ...) |
| `data_feed.py` | بيانات Yahoo (`1120.SR`) والأطر الزمنية |
| `scanner.py` | يطبق الشروط ويرسل ويمنع التكرار |
| `tests/smoke_test.py` | يتأكد إن كل المعادلات تشتغل |

## افتراضات لازم تتأكد منها (مقارنة مع برنامجك القديم)
1. **الزقزاق**: `ZIGZAG_3_prv2` = القمة/القاع رقم 2 للخلف (وليس قبل شمعتين)، والنسبة %. تغييرها: `ZIGZAG_MODE` في `engine.py`.
2. **كيلتنر** (`فرصه`): EMA(10) ± 1.6×ATR(10). **MACD**: (بطيء 26، سريع 12، إشارة 9). **إيشيموكو**: سحابة مزاحة 26. **MA**: بسيط.
3. **VALUE** (قيمة التداول، في الترمومتر): تقريب = متوسط السعر × الفوليوم لأن Yahoo ما يعطي القيمة.
4. بيانات Yahoo لتداول قد تتأخر وتنقص أحياناً، وبيانات الساعة والدقائق محدودة (60 دقيقة ≈ سنتين، و5/15/30 ≈ شهرين).
5. شرط "ارتداد 60" معطل لأنه يعتمد على عمود `moneyflow` اللي ما هو موجود في الملف.
