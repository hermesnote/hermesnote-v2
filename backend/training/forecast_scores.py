"""以原始單位評分的共用介面（規格 TX-V2-20261230 v1.0，A3／A5）：所有模型家族共用，只看逐筆預報與真值。

  方向    事件＝答案屬於「漲」：y ∈ {0,1}；p＝漲的機率（三分類取「漲」那一類，雙頭取方向機率）
          Brier＝(p−y)²；log loss＝−ln(p 或 1−p)，機率先截到 [LOG_LOSS_CLIP, 1−LOG_LOSS_CLIP]
  變異數  S(Y,f)＝ln f ＋ Y／f，指標鍵 variance_s（不含 ln Y，不是標準化 QLIKE）；Y=0 時＝ln f，照樣計分
          f 必須有限且 > 0。沒設下界時遇到 f ≤ 0：整體分數不給值並列出筆數，不刪樣本、不改值；
          設了 settings.scoring.variance_floor 才用下界，逐筆保留原值、處理後值與是否觸發。
"""

import numpy as np

LOG_LOSS_CLIP = 1e-15
METRICS = {"direction": ("binary_brier", "binary_log_loss"), "variance": ("variance_s",)}


def brier(y, p) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def log_loss(y, p, clip: float = LOG_LOSS_CLIP) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), clip, 1.0 - clip)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(q) + (1.0 - y) * np.log1p(-q))


def variance_s(y, f) -> np.ndarray:
    """逐筆 S(Y,f)；f 不是有限正數的位置是 NaN（由呼叫端回報筆數）。"""
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    ok = np.isfinite(f) & (f > 0)
    out = np.full(np.broadcast(y, f).shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.log(f) + y / f
    out[ok] = s[ok]
    return out


def apply_floor(f, floor: float | None):
    """(處理後的 f, 是否觸發)；floor=None 不處理。非有限值不會被下界「救回」。"""
    f = np.asarray(f, dtype=float)
    if floor is None:
        return f.copy(), np.zeros(len(f), dtype=bool)
    hit = np.isfinite(f) & (f < floor)
    return np.where(hit, float(floor), f), hit


# ── 目標 → 事件／預報值 ─────────────────────────────────────────────────────
def kind_of(label_node: dict) -> str | None:
    """這個 Label 用哪一種評分：direction／variance；其他（例如價格回歸）是 None。"""
    if label_node.get("outcome") == "realized_variance":
        return "variance"
    if label_node.get("outcome") in ("log_return", "simple_return"):
        return "direction"
    return None


def up_event(label_node: dict, model_params: dict | None = None) -> dict | None:
    """方向事件的定義與「漲」在 proba 裡的位置；沒有機率可用（單頭報酬回歸）時回 None。"""
    p = label_node.get("params") or {}
    if label_node.get("labeling_rule", "fixed_threshold") == "fixed_threshold":
        k = int(p.get("n_classes", 2))
        classes = ["not_up", "up"] if k == 2 else ["down", "flat", "up"]
        thr = float(p.get("threshold_pct", 0.0))
        return {"source": "proba", "index": k - 1, "classes": classes, "op": ">", "threshold": thr,
                "strict_up": thr == 0.0, "event": "P(T) > P(t)" if thr == 0.0 else f"報酬 > {thr:g}"}
    mp = model_params or {}
    rule = mp.get("direction_rule") or {}
    if mp.get("heads") == "dual" and rule.get("op"):
        thr = float(rule.get("threshold", 0.0))
        strict = rule["op"] == ">" and thr == 0.0
        return {"source": "dual", "index": 1, "classes": ["not_event", "event"], "op": rule["op"], "threshold": thr,
                "strict_up": strict, "event": "P(T) > P(t)" if strict else f"報酬 {rule['op']} {thr:g}"}
    return None


_OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}


def event_truth(event: dict, y_true) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    if event["source"] == "dual":
        return _OPS[event["op"]](y, event["threshold"]).astype(float)
    return (y == event["index"]).astype(float)


def score_forecasts(kind: str, y_true, *, prob_up=None, f=None, floor: float | None = None) -> dict:
    """整體分數（只收可評分的列）。y_true：方向＝事件 0／1；變異數＝Y（bp²）。"""
    y = np.asarray(y_true, dtype=float)
    n = int(len(y))
    if kind == "direction":
        out = {"kind": kind, "n": n, "log_loss_clip": LOG_LOSS_CLIP}
        if n == 0:
            return {**out, "binary_brier": None, "binary_log_loss": None, "unavailable_reason": "沒有可評分的樣本"}
        p = np.asarray(prob_up, dtype=float)
        hard = (p > LOG_LOSS_CLIP) & (p < 1 - LOG_LOSS_CLIP)
        return {**out, "binary_brier": float(brier(y, p).mean()), "binary_log_loss": float(log_loss(y, p).mean()),
                "n_clipped": int((~hard).sum()), "up_rate": float(y.mean())}
    g, hit = apply_floor(f, floor)
    s = variance_s(y, g)
    bad = int(np.isnan(s).sum())
    out = {"kind": kind, "n": n, "unit": "bp2", "floor": floor, "n_floored": int(hit.sum()), "n_nonpositive": int((~(np.asarray(f, dtype=float) > 0)).sum()),
           "n_zero_truth": int((y == 0).sum())}
    if n == 0:
        return {**out, "variance_s": None, "unavailable_reason": "沒有可評分的樣本"}
    if bad:
        return {**out, "variance_s": None,
                "unavailable_reason": f"{bad} 筆預報不是有限正數，S 沒有定義；模型請用正值輸出，或明確設定 settings.scoring.variance_floor"}
    return {**out, "variance_s": float(s.mean()), "variance_mse": float(np.mean((np.asarray(f, dtype=float) - y) ** 2))}


def score_entry(entry: dict, label_node: dict, model_params: dict | None, floor: float | None = None) -> dict | None:
    """引擎的逐筆結果（v2_records 的 entry）→ {best: 分數, last: 分數}；不適用的目標回 None。"""
    kind = kind_of(label_node)
    if kind is None:
        return None
    event = up_event(label_node, model_params) if kind == "direction" else None
    if kind == "direction" and event is None:
        return None
    rows = entry["rows"]
    pts = np.asarray(entry["points"], dtype=np.int64)
    inc = np.array([rows.frame_reason[r] is None for r in pts], dtype=bool)
    y = rows.y[pts[inc]]
    out = {"kind": kind, **({"event": event} if event else {}), "by_weights": {}}
    for w, o in entry["by_weights"].items():
        if kind == "variance":
            out["by_weights"][w] = score_forecasts(kind, y, f=np.asarray(o["pred"], dtype=float)[inc], floor=floor)
            continue
        if event["source"] == "dual":
            p = np.asarray(o["dual"]["direction_probability"], dtype=float)
        elif o.get("proba") is not None:
            p = np.asarray(o["proba"], dtype=float)[:, event["index"]]
        else:
            out["by_weights"][w] = {"kind": kind, "n": int(inc.sum()), "binary_brier": None, "binary_log_loss": None,
                                    "unavailable_reason": "這個模型沒有機率輸出"}
            continue
        out["by_weights"][w] = score_forecasts(kind, event_truth(event, y), prob_up=p[inc])
    return out


def add_to_evaluations(evaluations: list | None, specs: dict | None, scores: dict | None) -> None:
    """把整體分數併進既有的 evaluations 指標清單（同一組權重、同一批樣本），門檻與前端就能直接使用。"""
    if not scores or not evaluations:
        return
    from training.registry import metrics as M

    keys = METRICS[scores["kind"]]
    head = "direction" if (scores.get("event") or {}).get("source") == "dual" else "default"
    for e in evaluations:
        s = scores["by_weights"].get((e.get("point") or {}).get("kind"))
        if s is None or e.get("head") != head:
            continue
        for k in keys:
            e["metrics"][k] = s.get(k)
            if s.get(k) is None:
                e["unavailable"][k] = s.get("unavailable_reason")
    if specs is not None:
        specs["definitions"] = {**specs.get("definitions", {}), **M.definitions(keys)}
        ev = specs.setdefault("evaluation", {})
        ev[head] = list(ev.get(head) or []) + [k for k in keys if k not in (ev.get(head) or [])]


def row_score(kind: str, event: dict | None, rec: dict, floor: float | None = None) -> dict:
    """單筆（介面輸出用）：rec 需有 y_true、y_pred、proba。"""
    y = rec.get("y_true")
    if kind == "variance":
        f = rec.get("y_pred")
        if f is None:
            return {}
        g, hit = apply_floor([f], floor)
        s = None if y is None else variance_s([y], g)[0]
        return {"forecast": f, "forecast_scored": float(g[0]), "floored": bool(hit[0]),
                "variance_s": None if s is None or np.isnan(s) else float(s)}
    p = rec.get("proba")
    if event is None or p is None:
        return {}
    pu = float(p[event["index"]])
    out = {"prob_up": pu, "probabilities": dict(zip(event["classes"], [float(x) for x in p]))}
    if y is not None:
        t = float(event_truth(event, [y])[0])
        out.update(up=int(t), brier=float(brier(t, pu)), log_loss=float(log_loss(t, pu)))
    return out
