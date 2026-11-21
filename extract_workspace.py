"""يستخرج الاستراتيجيات والشروط وقوائم الأسهم من ملف مساحة العمل (.utws) إلى JSON."""
import json, re, sys, tarfile
import xml.etree.ElementTree as ET

def _xml(raw: bytes):
    txt = raw.decode("utf-8-sig").replace('encoding="utf-16"', 'encoding="utf-8"')
    return ET.fromstring(txt)

def main(path="data/workspace.utws", out="data"):
    with tarfile.open(path) as tar:
        files = {m.name.replace("\\\\", "/").replace("\\", "/"): tar.extractfile(m).read()
                 for m in tar.getmembers() if m.isfile()}

    # --- الاستراتيجيات ---
    root = _xml(files["Defaults/TechnicalStrategy/TechnicalStrategy.tcts"])
    strategies = {}
    for st in root.findall("strategy"):
        key = st.findtext("key")
        strategies[key] = {
            "name": (st.findtext("strategyName") or "").strip(),
            "interval": st.findtext("interval"),
            "equation": st.findtext("strategyEquation") or "",
        }

    # --- الشروط (الفلاتر اللي تستخدمها) ---
    conditions = []
    text = files["Defaults/Conditions/conditions.cmw"].decode("utf-8-sig")
    for line in text.splitlines():
        parts = line.split("@@@@@")
        if len(parts) < 4:
            continue
        toks = parts[3].split("|")
        terms, ops = [], []
        # الصيغة: ts_x|gt|0|or|ts_y|eq|1 ...
        i = 0
        while i < len(toks):
            terms.append({"id": toks[i], "op": toks[i + 1], "value": toks[i + 2]})
            if i + 3 < len(toks):
                ops.append(toks[i + 3])
            i += 4
        conditions.append({"id": parts[0], "name": parts[1], "terms": terms, "ops": ops})

    # --- قوائم الأسهم ---
    root = _xml(files["Defaults/Watchlists/watchlists.wch"])
    watchlists = {}
    for wl in root.findall("Watchlist"):
        codes = [c.split(".")[0] for c in (wl.findtext("companies") or "").split(",") if c]
        watchlists[wl.findtext("name")] = codes

    for name, obj in (("strategies", strategies), ("conditions", conditions), ("watchlists", watchlists)):
        with open(f"{out}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"strategies={len(strategies)} conditions={len(conditions)} watchlists={ {k: len(v) for k, v in watchlists.items()} }")

if __name__ == "__main__":
    main(*sys.argv[1:])
