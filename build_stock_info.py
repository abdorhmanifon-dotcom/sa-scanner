"""يجلب اسم الشركة والقطاع لكل أسهم القوائم من Yahoo ويحفظها في data/stocks.json (مرة وحدة)."""
import json, os, time
import yfinance as yf

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def main():
    with open(os.path.join(DATA, "watchlists.json"), encoding="utf-8") as f:
        codes = sorted({c for v in json.load(f).values() for c in v if c.isdigit()})
    path = os.path.join(DATA, "stocks.json")
    out = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for i, code in enumerate(codes, 1):
        if out.get(code, {}).get("name"):
            continue
        try:
            info = yf.Ticker(f"{code}.SR").info or {}
            out[code] = {"name": info.get("shortName") or info.get("longName") or "",
                         "sector": info.get("sector") or "", "industry": info.get("industry") or ""}
            print(f"[{i}/{len(codes)}] {code}: {out[code]['name']} | {out[code]['sector']}")
        except Exception as e:
            print(f"[{i}/{len(codes)}] {code}: فشل ({e})")
        time.sleep(0.7)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"تم: {sum(1 for v in out.values() if v.get('name'))}/{len(codes)} سهم فيه اسم")

if __name__ == "__main__":
    main()
