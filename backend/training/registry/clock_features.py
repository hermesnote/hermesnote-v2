"""盤內時鐘特徵（規格 TX-V2-20261230 v1.0，A6）：視窗按「分鐘」計，只用本盤、同契約、截至該分鐘的價格。

  clock_return             落後對數報酬與平方（bp、bp²）：params.lags（分鐘，0＝剛收完這一分鐘）、output
  clock_variance           過去 W 分鐘實現變異數（bp²）：params.windows；W 分鐘需要 W＋1 個分鐘價
  clock_session_variance   開盤至今累積變異數（bp²）：從本盤第一個有效收盤價起算，不帶入上一盤收盤價
  clock_session_minutes    距開盤分鐘數
  raw_trades               這一根的成交筆數（成交量沿用既有的 raw_volume）

共同參數
  gap              raw（預設）：視窗內有空分鐘就沒有值；carry：空分鐘沿用前價、當分鐘報酬為零。
                   已知資料遺失一律沒有值。空格狀態與假設同 training/clock.py（settings.clock）
  on_insufficient  exclude（預設）：沒有值的列是 NaN，窗格碰到就不產生樣本，原因分成
                   session_history_insufficient／feature_gap；flag：補 0 並多一欄 0／1 標示「這個值不可用」
尺度與 A4 標籤相同（10000×ln、平方和）。
"""

import numpy as np

from training.registry.features import register

GAPS = ("raw", "carry")
ON_INSUFFICIENT = ("exclude", "flag")
SESSION_BARS = 842  # 一盤最多的分鐘數（夜盤 840）＋收盤撮合；載入起點落在盤中時，那一盤的累積值不可用


def _windows(p):
    return [int(w) for w in p.get("windows") or []]


def _lags(p):
    return [int(x) for x in p.get("lags", [0])]


def _outputs(p):
    return list(p.get("output", ["return"]))


SPECS = {
    "clock_return": {"params": {"lags", "output", "gap", "on_insufficient"}, "bars": lambda p: max(_lags(p)) + 2},
    "clock_variance": {"params": {"windows", "gap", "on_insufficient"}, "bars": lambda p: max(_windows(p)) + 1},
    "clock_session_variance": {"params": {"gap", "on_insufficient"}, "bars": lambda p: SESSION_BARS},
    "clock_session_minutes": {"params": set(), "bars": lambda p: 0},
    "raw_trades": {"params": set(), "bars": lambda p: 0},
}
KEYS = tuple(SPECS)


def _only_v2(df, params=None):
    raise ValueError("這個特徵只能用在 mode=v2 的一分 K 圖（需要契約、盤別與時段表）")


for _k, _doc in {
    "clock_return": "盤內時鐘 > 落後對數報酬（bp）與平方（bp²），按分鐘取落後期，不跨盤、不跨約。"
                    "params: lags（分鐘清單，0＝剛收完這一分鐘）、output（return／square）、gap、on_insufficient。",
    "clock_variance": "盤內時鐘 > 過去 W 分鐘實現變異數（bp²），W 分鐘需要 W＋1 個分鐘價，不跨盤、不跨約。"
                      "params: windows（分鐘清單）、gap、on_insufficient。",
    "clock_session_variance": "盤內時鐘 > 開盤至今累積變異數（bp²），從本盤第一個有效收盤價起算。params: gap、on_insufficient。",
    "clock_session_minutes": "盤內時鐘 > 距開盤分鐘數，不需要參數。",
    "raw_trades": "Custom > 成交筆數：這一根的成交筆數，不需要參數（只有含 trades 欄位的行情表可用）。",
}.items():
    def _fn(df, params=None):
        return _only_v2(df, params)
    _fn.__doc__ = _doc
    register(_k)(_fn)


def issues(nid: str, node: dict) -> list[str]:
    """參數驗證（v2_inputs.feature_issues 呼叫）。"""
    key, p = node["key"], node.get("params") or {}
    tag = f"Feature 節點 {nid}"
    out = []
    if not str(node.get("timeframe", "")).endswith("_1m"):
        out.append(f"{tag}：{key} 只能用一分 K（tx_1m）")
    extra = set(p) - SPECS[key]["params"]
    if extra:
        out.append(f"{tag}：{key} 不認得這些參數 {sorted(extra)}")

    def ints(name, lo, hi):
        v = p.get(name)
        if not isinstance(v, list) or not v or any(isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= hi for x in v):
            out.append(f"{tag}：params.{name} 必須是 {lo}～{hi} 的整數非空陣列（分鐘），收到 {v!r}")
        elif len(set(v)) != len(v):
            out.append(f"{tag}：params.{name} 有重複值")

    if key == "clock_variance":
        ints("windows", 1, 839)
    if key == "clock_return":
        if "lags" in p:
            ints("lags", 0, 838)
        o = p.get("output", ["return"])
        if not isinstance(o, list) or not o or set(o) - {"return", "square"}:
            out.append(f"{tag}：params.output 只能是 return／square 的非空陣列")
    if "gap" in p and p["gap"] not in GAPS:
        out.append(f"{tag}：params.gap 必須是 {list(GAPS)} 之一")
    if "on_insufficient" in p and p["on_insufficient"] not in ON_INSUFFICIENT:
        out.append(f"{tag}：params.on_insufficient 必須是 {list(ON_INSUFFICIENT)} 之一")
    return out


def _span(g, k0, a, gap: str):
    """每列所屬那一盤第 a～k0 分鐘的價格能不能用：(歷史不足, 有不允許的空格)。"""
    s = g.s
    short = (a < 1) | (g.first_k[s] > a)
    ac = np.clip(a, 0, None)
    change = (g.cum_change[s, k0] - g.cum_change[s, ac]) > 0
    short = short | change
    # 視窗起點那一格本身也要有價：raw 要真的有成交，carry 沿用到它之前的最後成交
    lo = np.clip(ac - 1, 0, None)
    gaps = g.cum_gap[s, k0] - g.cum_gap[s, lo]
    base = g.last_k[s, ac]
    loss = g.cum_loss[s, k0] - g.cum_loss[s, base]
    if gap == "raw":
        bad = gaps > 0
    else:
        bad = loss > 0
        if g.unknown_gap == "exclude":
            bad = bad | ((g.cum_unknown[s, k0] - g.cum_unknown[s, base]) > 0)
    return short, bad & ~short


def raw_values(key: str, T, params: dict | None):
    """(值 (n, c), 歷史不足 (n, c), 空格 (n, c))；不可用的格子是 NaN。"""
    from training.clock import grid_of

    p = params or {}
    if key == "raw_trades":
        if getattr(T, "trades", None) is None:
            raise ValueError(f"{T.tf}：資料沒有 trades 欄位，不能用 raw_trades")
        v = np.asarray(T.trades, dtype=float).reshape(-1, 1)
        z = np.zeros_like(v, dtype=bool)
        return v, z, z
    g = grid_of(T)
    k0, s, gap = g.k, g.s, p.get("gap", "raw")
    if key == "clock_session_minutes":
        v = k0.astype(float).reshape(-1, 1)
        z = np.zeros_like(v, dtype=bool)
        return v, z, z
    cols = []
    if key == "clock_return":
        for lag in _lags(p):
            b = k0 - lag
            bc = np.clip(b, 1, None)
            short, bad = _span(g, bc, bc - 1, gap)
            short = short | (b < 2)
            r = g.ret[s, bc]
            for o in _outputs(p):
                cols.append((r if o == "return" else r ** 2, short, bad & ~short))
    elif key == "clock_variance":
        for w in _windows(p):
            a = k0 - w
            short, bad = _span(g, k0, a, gap)
            cols.append((g.cum_sq[s, k0] - g.cum_sq[s, np.clip(a, 0, None)], short, bad))
    elif key == "clock_session_variance":
        a = np.minimum(g.first_k[s], k0)
        short, bad = _span(g, k0, a, gap)
        short = short | (g.first_k[s] >= k0)
        cols.append((g.cum_sq[s, k0], short, bad & ~short))
    else:
        raise ValueError(f"未登記的盤內特徵 {key!r}")
    v = np.stack([c[0] for c in cols], axis=1).astype(float)
    short = np.stack([c[1] for c in cols], axis=1)
    bad = np.stack([c[2] for c in cols], axis=1)
    v[short | bad] = np.nan
    return v, short, bad


def compute(key: str, T, params: dict | None) -> np.ndarray:
    v, short, bad = raw_values(key, T, params)
    if (params or {}).get("on_insufficient") == "flag":
        flag = (short | bad).astype(float)
        return np.concatenate([np.where(np.isnan(v), 0.0, v), flag], axis=1)
    return v


def status(key: str, T, params: dict | None):
    """每列的 (本盤歷史不足, 空格)：讓不產生樣本的原因看得出來；flag 模式沒有 NaN，不適用。"""
    if key in ("clock_session_minutes", "raw_trades") or (params or {}).get("on_insufficient") == "flag":
        return None
    _v, short, bad = raw_values(key, T, params)
    return short.any(axis=1), bad.any(axis=1)
