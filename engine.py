"""
محرك المعادلات: يقرأ صيغة الاستراتيجيات كما هي في ملف .utws ويحسبها على بيانات OHLCV.

صيغة المتغيرات في الملف:
    CLOSE, HIGH_prv1, VOLUME_prv4        -> قيمة الشمعة (prv = قبل k شمعة)
    HIGHEST_$HIGH$_5_prv1                -> أعلى high في 5 شموع، قبل شمعة
    MA_$CLOSE$_50, RSI_14, BBU_$CLOSE$_20_2, MACDH_26_12_9 ...
    ZIGZAG_3, ZIGZAG_3_prv2              -> زقزاق 3%: الحالي، وقبل k قمة/قاع (انظر ZIGZAG_MODE)
"""
import re
import numpy as np
import pandas as pd

# "pivot": prv_k = القمة/القاع رقم k للخلف (مناسب لمعادلات الأهداف مثل (prv2-prv1)*1.27+prv1)
# "bar":   prv_k = قيمة الزقزاق قبل k شمعة
ZIGZAG_MODE = "pivot"
CLOUD_SHIFT = 26  # إزاحة سحابة إيشيموكو

# ------------------------------------------------------------------ المحلل
_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+\.?\d*|\.\d+)|(?P<id>[A-Za-z_][A-Za-z_0-9\$\.]*)|(?P<op><=|>=|<>|!=|==|[-+*/()<>=,]))"
)

def _tokenize(text):
    text = re.sub(r"\{[^}]*\}", " ", text).strip()  # تعليقات { ... }
    pos, out = 0, []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise SyntaxError(f"رمز غير مفهوم عند: {text[pos:pos+25]!r}")
        pos = m.end()
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
    return out

class _Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def accept_word(self, word):
        k, v = self.peek()
        if k == "id" and v.lower() == word:
            self.i += 1
            return True
        return False

    def accept_op(self, *ops):
        k, v = self.peek()
        if k == "op" and v in ops:
            self.i += 1
            return v
        return None

    def parse(self):
        node = self.or_()
        if self.i != len(self.t):
            raise SyntaxError(f"بقي نص غير مقروء: {self.t[self.i:self.i+4]}")
        return node

    def or_(self):
        node = self.and_()
        while self.accept_word("or"):
            node = ("or", node, self.and_())
        return node

    def and_(self):
        node = self.cmp()
        while self.accept_word("and"):
            node = ("and", node, self.cmp())
        return node

    def cmp(self):
        node = self.add()
        while True:
            op = self.accept_op("<=", ">=", "<>", "!=", "==", "<", ">", "=")
            if not op:
                return node
            node = ("cmp", op, node, self.add())

    def add(self):
        node = self.mul()
        while True:
            op = self.accept_op("+", "-")
            if not op:
                return node
            node = ("bin", op, node, self.mul())

    def mul(self):
        node = self.unary()
        while True:
            op = self.accept_op("*", "/")
            if not op:
                return node
            node = ("bin", op, node, self.unary())

    def unary(self):
        if self.accept_op("-"):
            return ("neg", self.unary())
        if self.accept_op("+"):
            return self.unary()
        return self.atom()

    def atom(self):
        kind, val = self.next()
        if kind == "num":
            return ("num", float(val))
        if kind == "op" and val == "(":
            node = self.or_()
            if not self.accept_op(")"):
                raise SyntaxError("قوس ناقص")
            return node
        if kind == "id":
            if self.peek() == ("op", "(") and val.lower() in ("if", "min", "max"):
                self.next()
                args = [self.or_()]
                while self.accept_op(","):
                    args.append(self.or_())
                if not self.accept_op(")"):
                    raise SyntaxError("قوس ناقص في الدالة")
                return ("call", val.lower(), args)
            return ("var", val)
        raise SyntaxError(f"توقعت قيمة لكن وجدت {val!r}")

_AST_CACHE = {}

def parse_equation(text):
    if text not in _AST_CACHE:
        _AST_CACHE[text] = _Parser(_tokenize(text)).parse()
    return _AST_CACHE[text]

def referenced_names(node, acc=None):
    acc = set() if acc is None else acc
    if node[0] == "var":
        acc.add(node[1])
    elif node[0] in ("and", "or"):
        referenced_names(node[1], acc); referenced_names(node[2], acc)
    elif node[0] in ("cmp", "bin"):
        referenced_names(node[2], acc); referenced_names(node[3], acc)
    elif node[0] == "neg":
        referenced_names(node[1], acc)
    elif node[0] == "call":
        for a in node[2]:
            referenced_names(a, acc)
    return acc

# ------------------------------------------------------------------ المؤشرات
def _shift(a, k):
    if k == 0:
        return a
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[:-k]
    return out

def _truthy(a):
    return np.nan_to_num(np.asarray(a, dtype=float), nan=0.0) != 0

def zigzag_pivots(high, low, pct, max_prv):
    """
    زقزاق نسبي على High/Low بدون إعادة رسم (يعتمد على البيانات حتى الشمعة الحالية فقط).
    الصف 0: الحد الأقصى/الأدنى الحالي للموجة الجارية.
    الصف k: القمة/القاع المؤكد رقم k للخلف.
    """
    n, p = len(high), pct / 100.0
    out = np.full((max_prv + 1, n), np.nan)
    pivots, direction, ext = [], 0, np.nan
    hi, lo = high[0], low[0]
    for i in range(n):
        h, l = high[i], low[i]
        if np.isnan(h) or np.isnan(l):
            continue
        if direction == 0:
            hi, lo = max(hi, h), min(lo, l)
            if h >= lo * (1 + p):
                direction, ext = 1, h; pivots.append(lo)
            elif l <= hi * (1 - p):
                direction, ext = -1, l; pivots.append(hi)
            else:
                continue
        elif direction == 1:
            if h > ext:
                ext = h
            elif l <= ext * (1 - p):
                pivots.append(ext); direction, ext = -1, l
        else:
            if l < ext:
                ext = l
            elif h >= ext * (1 + p):
                pivots.append(ext); direction, ext = 1, h
        out[0, i] = ext
        for k in range(1, max_prv + 1):
            if len(pivots) >= k:
                out[k, i] = pivots[-k]
    return out

def _rsi(close, n):
    s = pd.Series(close)
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    return (100 - 100 / (1 + rs)).where(dn != 0, 100.0).to_numpy()

def _ema(a, n):
    return pd.Series(a).ewm(span=n, adjust=False).mean().to_numpy()

def _linreg_last(a, n):
    out = np.full(len(a), np.nan)
    x = np.arange(n)
    for i in range(n - 1, len(a)):
        y = a[i - n + 1:i + 1]
        if np.isnan(y).any():
            continue
        slope, icpt = np.polyfit(x, y, 1)
        out[i] = slope * (n - 1) + icpt
    return out

class Context:
    """يحسب ويخزن كل المتغيرات لإطار بيانات واحد."""

    def __init__(self, df):
        self.df = df
        self.n = len(df)
        self.cols = {c: df[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close", "volume")}
        self._base, self._zz = {}, {}
        self._zz_need = {}  # pct -> أقصى prv مطلوب

    def prepare(self, names):
        for nm in names:
            m = re.match(r"^ZIGZAG_([\d\.]+?)(?:_prv(\d+))?$", nm, re.I)
            if m:
                pct, k = float(m.group(1)), int(m.group(2) or 0)
                self._zz_need[pct] = max(self._zz_need.get(pct, 0), k)

    def zigzag(self, pct):
        need = max(self._zz_need.get(pct, 0), 1)
        if pct not in self._zz or self._zz[pct].shape[0] < need + 1:
            self._zz[pct] = zigzag_pivots(self.cols["high"], self.cols["low"], pct, need)
        return self._zz[pct]

    def base(self, name):
        key = name.upper()
        if key in self._base:
            return self._base[key]
        self._base[key] = val = self._compute(key)
        return val

    def _compute(self, k):
        c = self.cols
        if k in ("OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"):
            return c[k.lower()]
        if k == "VALUE":  # قيمة التداول: تقريب (يحتاج بيانات تداول حقيقية لدقة أعلى)
            return (c["high"] + c["low"] + c["close"]) / 3 * c["volume"]
        if k == "OBV":
            return np.cumsum(np.sign(np.nan_to_num(np.diff(c["close"], prepend=c["close"][0]))) * c["volume"])
        m = re.match(r"^(HIGHEST|LOWEST|MA)_\$(\w+)\$_(\d+)$", k)
        if m:
            fn, src, n = m.group(1), self.base(m.group(2)), int(m.group(3))
            r = pd.Series(src).rolling(n)
            return {"HIGHEST": r.max, "LOWEST": r.min, "MA": r.mean}[fn]().to_numpy()
        m = re.match(r"^RSI_(?:\$CLOSE\$_)?(\d+)$", k)
        if m:
            return _rsi(c["close"], int(m.group(1)))
        m = re.match(r"^BB([UL])_\$CLOSE\$_(\d+)_([\d\.]+)$", k)
        if m:
            s = pd.Series(c["close"]).rolling(int(m.group(2)))
            sign = 1 if m.group(1) == "U" else -1
            return (s.mean() + sign * float(m.group(3)) * s.std(ddof=0)).to_numpy()
        m = re.match(r"^MACDH_(\d+)_(\d+)_(\d+)$", k)  # (بطيء، سريع، إشارة)
        if m:
            slow, fast, sig = map(int, m.groups())
            macd = _ema(c["close"], fast) - _ema(c["close"], slow)
            return macd - _ema(macd, sig)
        m = re.match(r"^KELTNER([UL])_(\d+)_([\d\.]+)$", k)  # EMA(n) ± mult*ATR(n)
        if m:
            n, mult = int(m.group(2)), float(m.group(3))
            pc = np.concatenate([[c["close"][0]], c["close"][:-1]])
            tr = np.maximum.reduce([c["high"] - c["low"], abs(c["high"] - pc), abs(c["low"] - pc)])
            atr = pd.Series(tr).rolling(n).mean().to_numpy()
            sign = 1 if m.group(1) == "U" else -1
            return _ema(c["close"], n) + sign * mult * atr
        if k in ("TENKANSEN", "KIJUNSEN", "SENKOUSPANA", "SENKOUSPANB"):
            def mid(n):
                return ((pd.Series(c["high"]).rolling(n).max() + pd.Series(c["low"]).rolling(n).min()) / 2).to_numpy()
            ten, kij = mid(9), mid(26)
            if k == "TENKANSEN":
                return ten
            if k == "KIJUNSEN":
                return kij
            raw = (ten + kij) / 2 if k == "SENKOUSPANA" else mid(52)
            return _shift(raw, CLOUD_SHIFT)
        m = re.match(r"^REGRESSIONCLOSE_(\d+)$", k)
        if m:
            return _linreg_last(c["close"], int(m.group(1)))
        raise KeyError(f"متغير غير معروف: {k}")

    def resolve(self, name):
        m = re.match(r"^(.*?)(?:_prv(\d+))?$", name, re.I)
        base, k = m.group(1), int(m.group(2) or 0)
        z = re.match(r"^ZIGZAG_([\d\.]+)$", base, re.I)
        if z:
            pct = float(z.group(1))
            if ZIGZAG_MODE == "pivot":
                return self.zigzag(pct)[k]
            return _shift(self.zigzag(pct)[0], k)
        return _shift(self.base(base), k)

def _eval(node, ctx):
    t = node[0]
    if t == "num":
        return node[1]
    if t == "var":
        return ctx.resolve(node[1])
    if t == "neg":
        return -_eval(node[1], ctx)
    if t == "bin":
        a, b = _eval(node[2], ctx), _eval(node[3], ctx)
        with np.errstate(all="ignore"):
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[node[1]]
    if t == "cmp":
        a, b = _eval(node[2], ctx), _eval(node[3], ctx)
        with np.errstate(invalid="ignore"):
            return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b,
                    "=": a == b, "==": a == b, "<>": a != b, "!=": a != b}[node[1]]
    if t == "and":
        return _truthy(_eval(node[1], ctx)) & _truthy(_eval(node[2], ctx))
    if t == "or":
        return _truthy(_eval(node[1], ctx)) | _truthy(_eval(node[2], ctx))
    if t == "call":
        fn, args = node[1], [_eval(a, ctx) for a in node[2]]
        if fn == "if":
            return np.where(_truthy(args[0]), args[1], args[2])
        return (np.fmin if fn == "min" else np.fmax)(args[0], args[1])
    raise ValueError(t)

def evaluate(equation, df, ctx=None):
    """يرجع مصفوفة بقيمة المعادلة لكل شمعة (منطقية أو رقمية حسب المعادلة)."""
    ast = parse_equation(equation)
    ctx = ctx or Context(df)
    ctx.prepare(referenced_names(ast))
    res = _eval(ast, ctx)
    res = np.broadcast_to(res, (ctx.n,)) if np.ndim(res) == 0 else res
    return res.astype(float) if res.dtype == bool else res
