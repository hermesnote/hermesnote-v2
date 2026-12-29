"""離線重播（規格 TX-V2-20261230 v1.0，B1）：用已保存的原始正值預報與到期真值，依時間重播。

  none         完全不更新：修正值＝原始預報
  multiplier   只校正一個倍率：m＝歷史 Y_i／f_i 的算術平均（分母一律是原始預報），沒有歷史時 1，平均為 0 時用
               明列的正下界 multiplier_floor

一筆歷史何時可用：答案可用時間＋update_delay_sec＝更新完成時間；必須「早於」這次發報時間才納入（同一刻不算）。
依（目標、期距、單位、取價方式、來源預報版本）分組，組與組之間不共用歷史。同一事件重送只算第一次。
只重播、不改寫資料庫裡的任何預報。
"""

import numpy as np
import pandas as pd

VERSION = "replay-1"
MODES = ("none", "multiplier")
GROUP_FIELDS = ("target", "horizon", "horizon_unit", "price_mode", "forecast_version")


def _ts(v) -> np.datetime64:
    return np.datetime64("NaT", "ns") if v is None or v is pd.NaT else np.datetime64(pd.Timestamp(v), "ns")


def event_key(e: dict) -> tuple:
    return tuple(str(e.get(k)) for k in GROUP_FIELDS) + (str(e.get("contract")), str(pd.Timestamp(e["t"])))


def replay(events: list, mode: str = "none", *, update_delay_sec: float = 0, multiplier_floor: float = 1e-6) -> dict:
    """events：[{t, issue_ts, answer_available_ts, f, y（未結算或無法評分＝None）, contract, 以及 GROUP_FIELDS}]。
    回傳 {rows: [...依發報時間], summary: [...每組]}。"""
    if mode not in MODES:
        raise ValueError(f"mode 必須是 {list(MODES)} 之一，收到 {mode!r}")
    if not multiplier_floor > 0:
        raise ValueError("multiplier_floor 必須是正數")
    delay = np.timedelta64(int(round(float(update_delay_sec) * 1e9)), "ns")
    seen, groups, dup = set(), {}, 0
    for e in events:
        k = event_key(e)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        f = float(e["f"])
        if not (np.isfinite(f) and f > 0):
            raise ValueError(f"原始預報必須是有限正數（t={e['t']}，f={e['f']!r}）；重播只適用正值變異數預報")
        groups.setdefault(k[:len(GROUP_FIELDS)], []).append(e)
    rows, summary = [], []
    for g, ev in groups.items():
        ev = sorted(ev, key=lambda e: _ts(e["issue_ts"]))
        f = np.array([float(e["f"]) for e in ev])
        y = np.array([np.nan if e.get("y") is None else float(e["y"]) for e in ev])
        issue = np.array([_ts(e["issue_ts"]) for e in ev])
        done = np.array([_ts(e.get("answer_available_ts")) for e in ev]) + delay
        ok = np.isfinite(y) & ~np.isnat(done)
        order = np.argsort(done[ok], kind="stable")
        done_s, ratio = done[ok][order], (y[ok] / f[ok])[order]
        cum = np.r_[0.0, np.cumsum(ratio)]
        n_hist = np.searchsorted(done_s, issue, side="left")  # 更新完成 < 發報
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n_hist > 0, cum[n_hist] / np.maximum(n_hist, 1), 1.0)
        floored = (n_hist > 0) & ~(mean > 0)
        m = np.where(floored, multiplier_floor, mean) if mode == "multiplier" else np.ones(len(f))
        fc = f * m if mode == "multiplier" else f
        with np.errstate(invalid="ignore"):
            s0, s1 = np.log(f) + y / f, np.log(fc) + y / fc
        label = {k: ev[0].get(k) for k in GROUP_FIELDS}
        for i, e in enumerate(ev):
            n = int(n_hist[i]) if mode == "multiplier" else 0
            rows.append({**label, "contract": e.get("contract"), "t": str(pd.Timestamp(e["t"])), "issue_ts": str(issue[i])[:19],
                         "original": f[i], "multiplier": float(m[i]), "corrected": float(fc[i]), "n_history": n,
                         "last_update_ts": str(done_s[n - 1])[:19] if n else None,
                         "floored": bool(floored[i]) if mode == "multiplier" else False,
                         "update_version": f"{VERSION}:{mode}:{n}",
                         "y": None if np.isnan(y[i]) else float(y[i]),
                         "s_original": None if np.isnan(s0[i]) else float(s0[i]),
                         "s_corrected": None if np.isnan(s1[i]) else float(s1[i])})
        k = np.isfinite(y)
        summary.append({**label, "mode": mode, "n_forecasts": int(len(f)), "n_scored": int(k.sum()),
                        "s_original": float(s0[k].mean()) if k.any() else None,
                        "s_corrected": float(s1[k].mean()) if k.any() else None,
                        "n_floored": int(floored.sum()) if mode == "multiplier" else 0})
    rows.sort(key=lambda r: (r["issue_ts"], r["forecast_version"], r["t"]))
    return {"version": VERSION, "mode": mode, "update_delay_sec": float(update_delay_sec), "multiplier_floor": multiplier_floor,
            "rule": "更新完成時間（答案可用＋update_delay_sec）早於發報時間才納入；同刻不納入", "n_duplicates_ignored": dup,
            "summary": summary, "rows": rows}


def events_from_records(records: list, spec: dict) -> list:
    """任務的逐筆結果（experiment_store.list_records 格式，同一組權重）→ 重播事件。"""
    from training.forecast_spec import expand_record

    out = []
    for r in records:
        x = expand_record(r, spec)
        if x["status"] == "not_forecast":
            continue
        out.append({"t": x["t"], "issue_ts": x["issue_ts"], "answer_available_ts": x["answer_available_ts"], "contract": x["contract"],
                    "f": x["y_pred"], "y": x["y_true"] if x["status"] == "scored" else None,
                    "target": (spec.get("target") or {}).get("outcome"), "horizon": spec.get("horizon"),
                    "horizon_unit": spec.get("horizon_unit"), "price_mode": spec.get("price_mode"),
                    "forecast_version": x["forecast_version"]})
    return out
