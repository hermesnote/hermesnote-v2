"""時鐘期距（規格 TX-V2-20261230 v1.0，A1～A4）：起點 t＝一分 K 的結束時刻、終點 T＝t＋H 分鐘。

跟舊的「往後數 H 根」並存：Label 的 params.horizon_unit＝"minutes" 才走這裡，沒寫（或 "rows"）完全照舊。
只讀原始 K 棒，不補棒、不增加起點；空分鐘只在「每盤一列、每分鐘一格」的對照表（Grid）上留白，表只用於計算。

  起點（發報前就知道的條件，不成立就不發報）
    該分鐘有成交、收盤價為正；t 與 T 都落在同一盤的連續交易時段內；符合起報範圍（params.origin）
    時段表依契約與交易日決定：日盤 08:45～13:45、到期契約的到期日 08:45～13:30、夜盤 15:00～次日 05:00。
    05:00／13:30 收盤瞬間的單一撮合在資料裡是結束於 05:01／13:31 的一根，超出時段表，不當成額外一分鐘。
  答案（事後才知道，只供結算，不影響發不發報）
    price_mode="raw"（預設）   方向：t、T 都有成交價；變異數：t～T 共 H＋1 個分鐘價都有
    price_mode="carry"         沒成交的分鐘沿用同盤同約最後成交價，當分鐘報酬為零，下一次成交的變動只計一次
  空格狀態  traded／no_trade（量或筆數為 0 的列、或設定列出的確認無成交時段）／known_loss（設定列出的已知遺失）／
            unknown（只有缺列這個證據）。carry 預設把 unknown 當成無成交（unknown_gap="no_trade"），影響筆數另外回報；
            known_loss 永遠不沿用、不補零。
  待結算    T 晚於資料涵蓋終點（最後一根的結束時刻）或晚於 as_of＝label_unmatured，不提前認定無成交。

設定放在 graph 的 settings.clock（全部選用）：
  {"schedule": {...覆寫 SCHEDULE...}, "known_loss": [[起, 迄], …], "confirmed_no_trade": [[起, 迄], …],
   "unknown_gap": "no_trade"|"exclude", "issue_delay_sec": 0}
時段用「分鐘結束時刻」判斷，起 < 結束時刻 ≤ 迄。
"""

import calendar
import re
from datetime import date

import numpy as np
import pandas as pd

RULES_VERSION = "clock-1"
SPEC_REF = "TX-V2-20261230 v1.0"
SCHEDULE = {
    "timezone": "Asia/Taipei",
    "day": {"open": "08:45", "close": "13:45"},
    "night": {"open": "15:00", "close": "05:00"},
    "expiry_day_close": "13:30",
    # 到期日＝契約月第三個星期三，遇休市順延。2011～2025 共 180 次換約逐一核對行情表，只有這三次不同；
    # 之後若再順延，用 settings.clock.schedule.expiry_exceptions 補（日期在事前公告，不是未來資訊）
    "expiry_exceptions": {"201308": "2013-08-22", "201502": "2015-02-24", "202301": "2023-01-30"},
}
HORIZON_UNITS = ("rows", "minutes")
PRICE_MODES = ("raw", "carry")
UNKNOWN_GAP = ("no_trade", "exclude")
OUTCOMES = ("log_return", "simple_return", "future_price", "realized_variance")
VARIANCE = "realized_variance"
BP = 10000.0

UNKNOWN, TRADED, NO_TRADE, KNOWN_LOSS = 0, 1, 2, 3

# 發報前就知道、所以不發報的原因
INELIGIBLE = {
    "origin_no_trade": "起點那一分鐘沒有成交或沒有有效正價，不發報",
    "origin_outside_session": "起點不在時段表內（例如收盤瞬間的單一撮合），不發報",
    "origin_out_of_range": "起點不在設定的起報範圍，不發報",
    "target_out_of_session": "終點超出本段（跨段），不接下一盤，不發報",
}
# 已發報、事後才知道不能評分的原因
UNSCORABLE = {
    "label_contract_changed": "起點到終點之間換了契約，兩項答案都無效",
    "endpoint_no_trade": "終點確認無成交（原始成交模式不沿用前價）",
    "endpoint_unknown": "終點缺列、原因未明",
    "endpoint_known_loss": "終點價受已知資料遺失影響",
    "path_gap_no_trade": "區間內有確認無成交的分鐘，原始成交模式的變異數無效",
    "path_gap_unknown": "區間內缺分鐘、原因未明",
    "path_known_loss": "區間內有已知資料遺失，不補零",
}
PENDING = "label_unmatured"
FEATURE_REASONS = {
    "session_history_insufficient": "本盤歷史不足（新特徵不借用前一盤或換月前的價格）",
    "feature_gap": "特徵視窗內有不允許的空分鐘（取價方式 raw、或遇到已知資料遺失）",
}
REASONS = {**INELIGIBLE, **UNSCORABLE, **FEATURE_REASONS}


def is_clock(label_node: dict | None) -> bool:
    return ((label_node or {}).get("params") or {}).get("horizon_unit") == "minutes"


def needs_market_columns(graph_spec: dict) -> bool:
    """這張圖要不要向行情表多讀 contract_month、trades（只有新功能才多讀，舊圖的讀取不變）。"""
    from training.registry.clock_features import KEYS

    return any((n.get("type") == "label" and is_clock(n)) or (n.get("type") == "feature" and n.get("key") in KEYS)
               for n in graph_spec.get("nodes", []))


# ── 設定與驗證 ───────────────────────────────────────────────────────────
def resolve_schedule(cfg: dict | None) -> dict:
    s = (cfg or {}).get("schedule") or {}
    out = {**SCHEDULE, **s}
    for k in ("day", "night", "expiry_exceptions"):
        out[k] = {**SCHEDULE[k], **(s.get(k) or {})}
    return out


_HM = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


def _hm(v) -> int:
    if not isinstance(v, str) or not _HM.fullmatch(v):
        raise ValueError(f"時刻必須是 HH:MM，收到 {v!r}")
    return int(v[:2]) * 60 + int(v[3:])


def settings_issues(cfg) -> list[str]:
    if cfg is None:
        return []
    if not isinstance(cfg, dict):
        return ["settings.clock 必須是物件"]
    out = []
    extra = set(cfg) - {"schedule", "known_loss", "confirmed_no_trade", "unknown_gap", "issue_delay_sec"}
    if extra:
        out.append(f"settings.clock 不認得這些欄位：{sorted(extra)}")
    if cfg.get("unknown_gap", "no_trade") not in UNKNOWN_GAP:
        out.append(f"settings.clock.unknown_gap 必須是 {list(UNKNOWN_GAP)} 之一")
    d = cfg.get("issue_delay_sec", 0)
    if isinstance(d, bool) or not isinstance(d, (int, float)) or d < 0:
        out.append("settings.clock.issue_delay_sec 必須是 ≥ 0 的秒數")
    for k in ("known_loss", "confirmed_no_trade"):
        for r in cfg.get(k) or []:
            try:
                a, b = r
                ok = pd.Timestamp(a) < pd.Timestamp(b)
            except Exception:  # noqa: BLE001
                ok = False
            if not ok:
                out.append(f"settings.clock.{k} 的每一項必須是 [起, 迄]（時間字串，起 < 迄），收到 {r!r}")
    if cfg.get("schedule") is not None and not isinstance(cfg["schedule"], dict):
        return out + ["settings.clock.schedule 必須是物件"]
    try:
        s = resolve_schedule(cfg)
        for v in (s["day"]["open"], s["day"]["close"], s["night"]["open"], s["night"]["close"], s["expiry_day_close"]):
            _hm(v)
        for k, v in s["expiry_exceptions"].items():
            if not re.fullmatch(r"\d{6}", str(k)):
                raise ValueError(f"expiry_exceptions 的鍵必須是 YYYYMM，收到 {k!r}")
            date.fromisoformat(str(v))
    except Exception as e:  # noqa: BLE001
        out.append(f"settings.clock.schedule：{e}")
    return out


def label_issues(nid: str, node: dict, is_v2: bool) -> list[str]:
    """Label 節點的時鐘期距設定（graph_refs 呼叫）。"""
    p = node.get("params") or {}
    unit = p.get("horizon_unit", "rows")
    tag = f"Label 節點 {nid}"
    if unit not in HORIZON_UNITS:
        return [f"{tag}：params.horizon_unit 必須是 {list(HORIZON_UNITS)} 之一，收到 {unit!r}"]
    if unit == "rows":
        out = [f"{tag}：params.{k} 只在 horizon_unit=\"minutes\" 時有效" for k in ("price_mode", "origin") if k in p]
        if node.get("outcome") == VARIANCE:
            out.append(f"{tag}：{VARIANCE} 需要 horizon_unit=\"minutes\"")
        return out
    out = []
    if not is_v2:
        out.append(f"{tag}：horizon_unit=\"minutes\" 只能用在 mode=v2 的圖")
    if not str(node.get("timeframe", "")).endswith("_1m"):
        out.append(f"{tag}：horizon_unit=\"minutes\" 只能用一分 K（tx_1m），收到 {node.get('timeframe')!r}")
    if node.get("outcome") not in OUTCOMES:
        out.append(f"{tag}：horizon_unit=\"minutes\" 支援的 outcome 是 {list(OUTCOMES)}，收到 {node.get('outcome')!r}")
    if p.get("price_mode", "raw") not in PRICE_MODES:
        out.append(f"{tag}：params.price_mode 必須是 {list(PRICE_MODES)} 之一，收到 {p.get('price_mode')!r}")
    if "horizon" not in p:
        out.append(f"{tag}：horizon_unit=\"minutes\" 必須明確給 params.horizon（分鐘）")
    out += [f"{tag}：params.{k} 不適用 horizon_unit=\"minutes\"（空格與跨段由 price_mode 與時段表決定）"
            for k in ("gaps", "cross_session") if k in p]
    o = p.get("origin")
    if o is not None:
        if not isinstance(o, dict) or set(o) - {"sessions", "start", "end", "step_min"}:
            out.append(f"{tag}：params.origin 只接受 {{sessions, start, end, step_min}}")
        else:
            if "sessions" in o and (not o["sessions"] or set(o["sessions"]) - {"day", "night"}):
                out.append(f"{tag}：params.origin.sessions 只能是 day／night 的非空陣列")
            if ("start" in o) != ("end" in o):
                out.append(f"{tag}：params.origin 的 start、end 必須一起給")
            for k in ("start", "end"):
                if k in o:
                    try:
                        _hm(o[k])
                    except ValueError as e:
                        out.append(f"{tag}：params.origin.{k} {e}")
            st = o.get("step_min", 1)
            if isinstance(st, bool) or not isinstance(st, int) or st < 1:
                out.append(f"{tag}：params.origin.step_min 必須是 ≥ 1 的整數")
    return out


def expiry_date(contract: str, schedule: dict) -> np.datetime64:
    ex = schedule["expiry_exceptions"].get(str(contract))
    if ex:
        return np.datetime64(ex, "D")
    y, m = int(str(contract)[:4]), int(str(contract)[4:6])
    first = calendar.weekday(y, m, 1)
    return np.datetime64(date(y, m, 1 + (2 - first) % 7 + 14), "D")


# ── 每盤一列、每分鐘一格的對照表 ───────────────────────────────────────────
class Grid:
    """只供計算的對照表；第 k 格＝開盤後第 k 分鐘結束的那一分鐘（k=0 是開盤時刻，沒有收盤價）。"""

    def __init__(self, T, cfg: dict | None = None):
        for a in ("contract", "session", "trading_day"):
            if getattr(T, a, None) is None:
                raise ValueError(f"{T.tf}：資料缺少 contract_month／session／trading_day，不能用時鐘期距或盤內特徵")
        self.cfg = dict(cfg or {})
        self.schedule = resolve_schedule(self.cfg)
        self.unknown_gap = self.cfg.get("unknown_gap", "no_trade")
        n = len(T)
        minute = np.timedelta64(1, "m")
        start, end = T.index.values.astype("datetime64[ns]"), np.asarray(T.end, dtype="datetime64[ns]")
        if n and (np.any(end - start != minute) or np.any(end.astype("datetime64[m]") != end)):
            raise ValueError(f"{T.tf}：時鐘期距只支援對齊整分的一分 K")
        sess = np.asarray(T.session).astype(str)
        bad = set(np.unique(sess)) - {"day", "night"}
        if bad:
            raise ValueError(f"{T.tf}：不認得的盤別 {sorted(bad)}（只支援 day／night）")
        is_day = sess == "day"
        td = np.asarray(T.trading_day, dtype="datetime64[D]")
        day0, day1 = _hm(self.schedule["day"]["open"]), _hm(self.schedule["day"]["close"])
        ngt0, ngt1 = _hm(self.schedule["night"]["open"]), _hm(self.schedule["night"]["close"])
        cal = start.astype("datetime64[D]")
        tod = (start - cal) // minute
        night_day = np.where(tod >= ngt0, cal, cal - np.timedelta64(1, "D"))
        open_ts = np.where(is_day, td.astype("datetime64[m]") + np.timedelta64(day0, "m"),
                           night_day.astype("datetime64[m]") + np.timedelta64(ngt0, "m")).astype("datetime64[ns]")
        len_day, len_night = day1 - day0, (ngt1 - ngt0) % 1440
        len_exp = _hm(self.schedule["expiry_day_close"]) - day0
        self.contract_codes, self.contracts = pd.factorize(np.asarray(T.contract).astype(str))
        exp = np.array([expiry_date(c, self.schedule) for c in self.contracts], dtype="datetime64[D]")
        self.is_expiry = is_day & (td == exp[self.contract_codes]) if n else np.zeros(0, dtype=bool)
        self.session_len = np.where(is_day, np.where(self.is_expiry, len_exp, len_day), len_night).astype(np.int64)
        self.n = n
        self.s = np.asarray(T.session_ord, dtype=np.int64)
        self.k = ((end - open_ts) // minute).astype(np.int64)
        self.open_ts, self.end = open_ts, end
        self.width = int(max(len_day, len_night, self.k.max() if n else 0)) + 1
        if n and self.k.min() < 1:
            raise ValueError(f"{T.tf}：有 K 棒早於時段表的開盤時刻，請檢查 settings.clock.schedule")
        ns = int(self.s.max()) + 1 if n else 0
        o = pd.Series(open_ts).groupby(self.s)
        if n and (o.min() != o.max()).any():
            raise ValueError(f"{T.tf}：同一盤推得兩個開盤時刻，請檢查 trading_day／session")
        self.sess_open = o.min().to_numpy() if n else np.zeros(0, dtype="datetime64[ns]")

        close = T.ohlcv["close"].to_numpy(dtype=float)
        ok = np.isfinite(close) & (close > 0)
        zero = np.zeros(n, dtype=bool)
        if "volume" in T.ohlcv.columns:
            zero |= T.ohlcv["volume"].to_numpy(dtype=float) == 0
        if getattr(T, "trades", None) is not None:
            zero |= np.asarray(T.trades, dtype=float) == 0
        self.row_traded = ok & ~zero
        shape = (ns, self.width)
        state = np.full(shape, UNKNOWN, dtype=np.int8)
        state[self.s[zero], self.k[zero]] = NO_TRADE
        for rng, code in ((self.cfg.get("confirmed_no_trade"), NO_TRADE), (self.cfg.get("known_loss"), KNOWN_LOSS)):
            for a, b in rng or []:
                self._mark(state, pd.Timestamp(a), pd.Timestamp(b), code)
        tr = self.row_traded
        state[self.s[tr], self.k[tr]] = TRADED
        self.state = state
        traded = state == TRADED
        price = np.full(shape, np.nan)
        price[self.s[tr], self.k[tr]] = close[tr]
        cc = np.full(shape, -1, dtype=np.int32)
        cc[self.s[tr], self.k[tr]] = self.contract_codes[tr]
        pos = np.where(traded, np.arange(self.width)[None, :], 0)
        self.last_k = np.maximum.accumulate(pos, axis=1)  # 截至該分鐘最後一次成交的格子；0＝本盤還沒成交
        r_idx = np.arange(ns)[:, None]
        self.price = price
        self.carry = price[r_idx, self.last_k]
        cf = cc[r_idx, self.last_k]
        change = np.zeros(shape, dtype=bool)
        change[:, 1:] = traded[:, 1:] & (cf[:, :-1] >= 0) & (cc[:, 1:] != cf[:, :-1])
        ret = np.zeros(shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = BP * np.log(self.carry[:, 1:] / self.carry[:, :-1])
        ret[:, 1:] = np.where(np.isfinite(r), r, 0.0)
        self.ret = ret
        # 累加都從每盤開頭重新起算：零報酬的區間相減剛好是 0，也不會累積跨盤的浮點誤差
        self.cum_sq = np.cumsum(ret ** 2, axis=1)
        self.cum_gap = np.cumsum(~traded, axis=1, dtype=np.int32)
        self.cum_unknown = np.cumsum(state == UNKNOWN, axis=1, dtype=np.int32)
        self.cum_loss = np.cumsum(state == KNOWN_LOSS, axis=1, dtype=np.int32)
        self.cum_change = np.cumsum(change, axis=1, dtype=np.int32)
        self.first_k = np.where(traded.any(axis=1), traded.argmax(axis=1), self.width) if ns else np.zeros(0, int)
        self.coverage_end = end.max() if n else np.datetime64("NaT", "ns")

    def _mark(self, state, a, b, code):
        t = self.sess_open[:, None] + np.arange(self.width)[None, :] * np.timedelta64(60, "s")
        state[(t > np.datetime64(a)) & (t <= np.datetime64(b))] = code

    def between(self, cum, k0, k1):
        """第 (k0, k1] 分鐘的累計差。"""
        return cum[self.s, k1] - cum[self.s, k0]

    def report(self) -> dict:
        return {"rules_version": RULES_VERSION, "schedule": self.schedule, "unknown_gap": self.unknown_gap,
                "known_loss": self.cfg.get("known_loss") or [], "confirmed_no_trade": self.cfg.get("confirmed_no_trade") or [],
                "n_sessions": int(len(self.sess_open)), "n_expiry_days": int(len(np.unique(self.s[self.is_expiry]))),
                "n_rows_outside_schedule": int((self.k > self.session_len).sum()),
                "coverage_end": str(self.coverage_end)[:19]}


def grid_of(T) -> Grid:
    """TfData 的對照表（第一次用到才建，標籤與特徵共用）。"""
    g = getattr(T, "_clock_grid", None)
    if g is None:
        g = T._clock_grid = Grid(T, getattr(T, "clock_cfg", None))
    return g


# ── 標籤 ─────────────────────────────────────────────────────────────────
class ClockLabel:
    """每一列（資料中的每根一分 K）的時鐘答案；方向與變異數各有自己的有效旗標與原因。"""

    def __init__(self, T, H: int, price_mode: str = "raw", origin: dict | None = None, as_of=None):
        g = self.grid = grid_of(T)
        n, H = g.n, int(H)
        self.H, self.price_mode = H, price_mode
        minute = np.timedelta64(60, "s")
        k0, kT = g.k, g.k + H
        self.origin_end = g.end
        self.target_end = g.end + H * minute
        self.target_ts = self.target_end - minute  # 目標那一分鐘的 bar_start（與舊欄位 target_ts 的語意一致）
        self.target_avail = self.target_end + np.timedelta64(int(T.delay), "s")
        self.issue_ts = np.asarray(T.available) + np.timedelta64(int(float(g.cfg.get("issue_delay_sec", 0)) * 1000), "ms")

        reason0 = np.full(n, None, dtype=object)
        reason0[~self._in_range(T, origin)] = "origin_out_of_range"
        reason0[kT > g.session_len] = "target_out_of_session"
        reason0[k0 > g.session_len] = "origin_outside_session"
        reason0[~g.row_traded] = "origin_no_trade"
        self.eligible = reason0 == None  # noqa: E711

        e = np.where(self.eligible, kT, k0)  # 不發報的列不看未來格子
        cov = g.coverage_end if as_of is None else np.datetime64(pd.Timestamp(as_of), "ns")
        self.pending = self.eligible & ((self.target_end > g.coverage_end) | (self.target_avail > cov if as_of is not None
                                                                               else np.zeros(n, dtype=bool)))
        s = g.s
        last = g.last_k[s, e]
        st_end = g.state[s, e]
        self.end_traded = st_end == TRADED
        self.age_min = e - last
        self.n_gaps = g.between(g.cum_gap, k0, e)
        self.n_unknown = g.between(g.cum_unknown, k0, e)
        n_loss = g.between(g.cum_loss, k0, e)
        tail_loss = (g.cum_loss[s, e] - g.cum_loss[s, last]) > 0
        tail_unknown = (g.cum_unknown[s, e] - g.cum_unknown[s, last]) > 0
        changed = g.between(g.cum_change, k0, e) > 0
        self.p0 = g.price[s, k0]
        self.pT = g.carry[s, e] if price_mode == "carry" else g.price[s, e]

        dr = np.full(n, None, dtype=object)
        vr = np.full(n, None, dtype=object)
        if price_mode == "raw":
            miss = ~self.end_traded
            dr[miss] = np.where(st_end[miss] == KNOWN_LOSS, "endpoint_known_loss",
                                np.where(st_end[miss] == NO_TRADE, "endpoint_no_trade", "endpoint_unknown"))
            vr[self.n_gaps > 0] = "path_gap_no_trade"
            vr[self.n_unknown > 0] = "path_gap_unknown"
        else:
            if g.unknown_gap == "exclude":
                dr[~self.end_traded & tail_unknown] = "endpoint_unknown"
                vr[self.n_unknown > 0] = "path_gap_unknown"
            dr[~self.end_traded & tail_loss] = "endpoint_known_loss"
        vr[n_loss > 0] = "path_known_loss"
        for r in (dr, vr):
            r[changed] = "label_contract_changed"
            r[self.pending] = PENDING
            r[~self.eligible] = reason0[~self.eligible]
        self.direction_reason, self.variance_reason = dr, vr
        self.direction_ok, self.variance_ok = dr == None, vr == None  # noqa: E711
        self.variance = np.where(self.variance_ok, g.between(g.cum_sq, k0, e), np.nan)
        # 沿用前價時，把「原因未明」的空格當成無成交的假設實際影響了幾筆
        self.assumed = (self.n_unknown > 0) & self.eligible & ~self.pending if (
            price_mode == "carry" and g.unknown_gap == "no_trade") else np.zeros(n, dtype=bool)
        self.contract = g.contracts[g.contract_codes] if n else np.zeros(0, dtype=object)
        self.trading_day = np.asarray(T.trading_day, dtype="datetime64[D]")
        self.session = np.asarray(T.session).astype(str)

    @staticmethod
    def _in_range(T, origin):
        n = len(T)
        o = origin or {}
        ok = np.ones(n, dtype=bool)
        g = grid_of(T)
        if o.get("sessions"):
            ok &= np.isin(np.asarray(T.session).astype(str), list(o["sessions"]))
        if "start" in o:
            a, b = _hm(o["start"]), _hm(o["end"])
            m = ((g.end - g.end.astype("datetime64[D]")) // np.timedelta64(60, "s")).astype(np.int64)
            ok &= ((m >= a) & (m <= b)) if a <= b else ((m >= a) | (m <= b))
        if int(o.get("step_min", 1)) > 1:
            ok &= g.k % int(o["step_min"]) == 0
        return ok

    def raw(self, outcome: str) -> tuple[np.ndarray, np.ndarray]:
        """(原始目標值, 該目標的排除原因)；無效的列是 NaN。"""
        if outcome == VARIANCE:
            return self.variance.copy(), self.variance_reason
        ok = self.direction_ok
        out = np.full(len(ok), np.nan)
        a, b = self.p0[ok], self.pT[ok]
        if outcome == "log_return":
            out[ok] = np.log(b / a)
        elif outcome == "simple_return":
            out[ok] = (b - a) / a * 100.0
        elif outcome == "future_price":
            out[ok] = b
        else:
            raise ValueError(f"outcome {outcome!r} 不支援 horizon_unit=\"minutes\"（可用 {list(OUTCOMES)}）")
        return out, self.direction_reason

    def trace(self, r: int) -> dict:
        """逐筆追溯欄位（寫進 model_prediction_records.branches 的 _clock；期距、取價方式等整份任務相同的
        欄位放在任務結果的 forecast_spec）。"""
        def ts(v):
            return None if np.isnat(v) else str(v)[:19]

        out = {"contract": str(self.contract[r]), "trading_day": str(self.trading_day[r]), "session": str(self.session[r]),
               "origin_ts": ts(self.origin_end[r]), "target_end_ts": ts(self.target_end[r]), "issue_ts": ts(self.issue_ts[r]),
               "price_origin": _num(self.p0[r]), "price_end": _num(self.pT[r]) if not self.pending[r] else None}
        if not self.pending[r]:
            out.update(end_traded=bool(self.end_traded[r]), end_price_age_min=int(self.age_min[r]), n_gaps=int(self.n_gaps[r]))
        out["direction"] = {"valid": bool(self.direction_ok[r]), "reason": self.direction_reason[r]}
        out["variance"] = {"valid": bool(self.variance_ok[r]), "reason": self.variance_reason[r]}
        return out

    def accounting(self, rows) -> dict:
        """已發＝可評＋待結算＋確定無法評分；方向與變異數分開核對。rows＝已發報的列。"""
        rows = np.asarray(rows, dtype=np.int64)
        out = {"issued": int(len(rows))}
        for name, ok, reason in (("direction", self.direction_ok, self.direction_reason),
                                 ("variance", self.variance_ok, self.variance_reason)):
            good, pend = ok[rows], self.pending[rows]
            bad = ~good & ~pend
            why = pd.Series(reason[rows][bad]).value_counts()
            d = {"scorable": int(good.sum()), "pending": int(pend.sum()), "unscorable": int(bad.sum()),
                 "unscorable_reasons": {str(k): int(v) for k, v in why.items()}}
            d["balanced"] = d["scorable"] + d["pending"] + d["unscorable"] == out["issued"]
            out[name] = d
        out["assumed_no_trade"] = int(self.assumed[rows].sum())
        return out


def _num(v):
    return None if not np.isfinite(v) else float(v)


def label_for(T, label_node: dict, as_of=None) -> ClockLabel:
    p = label_node.get("params") or {}
    return ClockLabel(T, int(p["horizon"]), p.get("price_mode", "raw"), p.get("origin"), as_of=as_of)
