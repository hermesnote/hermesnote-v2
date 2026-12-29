"""資料內容雜湊（規格 TX-V2-20261230 v1.0，A7）：時間完全相同、但價格或成交資料改變時，雜湊也會不同。

跟樣本框架的雜湊（frame_hash：定義＋時間點＋狀態）分開記：框架雜湊用來拒絕跨框架比較，規則不變；
這裡只涵蓋「這次任務實際載入的行情列」，存在 data_report.content_hash 與任務結果的 forecast_spec。
"""

import hashlib

import numpy as np
import pandas as pd

COLUMNS = ("bar_start_ts", "bar_end_ts", "datetime", "trading_day", "session", "contract_month",
           "open", "high", "low", "close", "volume", "trades")
_NUMERIC = {"open", "high", "low", "close", "volume", "trades"}
_TIMES = {"bar_start_ts", "bar_end_ts", "datetime"}


def frame_content_hash(df: "pd.DataFrame") -> dict:
    """單一時間框架：{sha256, n_rows, columns}。欄位有哪些也算進雜湊（多讀欄位＝不同的內容範圍）。"""
    h = hashlib.sha256()
    cols = [c for c in COLUMNS if c in df.columns]
    h.update(("|".join(cols) + f"#{len(df)}").encode())
    for c in cols:
        if c in _NUMERIC:
            h.update(np.asarray(df[c], dtype=np.float64).tobytes())
        elif c in _TIMES:
            h.update(np.asarray(pd.to_datetime(df[c]), dtype="datetime64[ns]").astype(np.int64).tobytes())
        else:
            codes, uniq = pd.factorize(np.asarray(df[c]))
            h.update(codes.astype(np.int64).tobytes())
            h.update("\n".join(str(u) for u in uniq).encode())
    return {"sha256": h.hexdigest(), "n_rows": int(len(df)), "columns": cols}


def content_hash(dfs: dict, period_start=None) -> dict:
    """sha256＝全部載入的列；period_sha256＝只含期間起點以後的列（不同組別往前載入的暖機長度不同，跨組比對用這個）。"""
    parts = {tf: frame_content_hash(df) for tf, df in sorted(dfs.items())}
    for tf, df in dfs.items():
        col = next((c for c in ("bar_start_ts", "datetime") if c in df.columns), None)
        if period_start is not None and col is not None:
            inside = pd.to_datetime(df[col]) >= pd.Timestamp(period_start)
            parts[tf]["period_sha256"] = frame_content_hash(df[inside.to_numpy()])["sha256"]
    total = hashlib.sha256("\n".join(f"{tf}:{p['sha256']}" for tf, p in parts.items()).encode()).hexdigest()
    return {"sha256": total, "timeframes": parts}
