"""逐筆結果（model_prediction_records）的列產生器與 Phase 3 評估組裝（M3）。

逐筆結果以產生器輸出，worker 用 COPY 串流寫入，不在記憶體裡累積成整份清單。
每個時間點：best、last 各一列（branches／upstream 只寫在 best 那列，避免重複）；輸入不足而沒有預測的時間點
寫一列 weights=NULL、included=false、exclusion_reason＝原因代碼。holdout 尾端答案未成熟的點照常預測、
included=false、exclusion_reason=label_unmatured。
"""

import json

import numpy as np
import pandas as pd

from training.engine_v2 import branch_meta_json, clock_trace, sample_set, upstream_json
from training.evaluation_records import SPLIT_LABEL, _report_to_metrics
from training.holdout_eval import evaluate_outputs

COLUMNS = ["job_id", "node_id", "experiment_id", "arm_id", "frame_hash", "phase", "dataset", "weights", "model_seed",
           "sample_ts", "decision_available_ts", "window_start_ts", "target_ts", "target_available_ts",
           "y_true", "y_pred", "proba", "included", "exclusion_reason", "branches", "upstream"]


def _dt(v):
    return None if v is None or np.isnat(v) else pd.Timestamp(v).to_pydatetime()


def _f(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def _pred_cols(out: dict, i: int):
    if out.get("dual") is not None:
        p = float(out["dual"]["direction_probability"][i])
        return float(out["dual"]["regression"][i]), json.dumps([1 - p, p])
    if out.get("proba") is not None:
        return float(out["pred"][i]), json.dumps([float(x) for x in out["proba"][i]])
    return float(out["pred"][i]), None


def last_trace(asm, r: int, rows):
    """last 權重那一列照舊不重複寫分支資訊；時鐘期距只補追溯欄位，單獨讀 last 也對得回來。"""
    return None if rows.clock is None else json.dumps({"_clock": clock_trace(asm, rows, r)}, ensure_ascii=False)


def prediction_rows(entry: dict, *, job_id, node_id: str, dataset: str, phase=None, model_seed=None,
                    experiment_id=None, arm_id=None):
    rows, asm = entry["rows"], entry["asm"]
    pts = np.asarray(entry["points"])
    common = (job_id, node_id, experiment_id, arm_id, entry.get("frame_hash"), phase, dataset)

    def base(r):
        return (_dt(rows.ts[r]), _dt(rows.tau[r]), _dt(asm.window_start[r]), _dt(rows.target_ts[r]), _dt(rows.le[r]))

    for w, out in entry["by_weights"].items():
        for i, r in enumerate(pts):
            fr_reason = rows.frame_reason[r]
            included = dataset != "holdout" or fr_reason is None
            if rows.clock is not None:  # 時鐘期距：驗證區間裡無法評分的起點也有預報，但不納入評估
                included = fr_reason is None
            y_pred, proba = _pred_cols(out, i)
            yield (*common, w, model_seed, *base(r), _f(rows.y[r]), y_pred, proba, bool(included),
                   None if included else fr_reason,
                   branch_meta_json(asm, r, rows) if w == "best" else last_trace(asm, r, rows),
                   upstream_json(asm, r) if w == "best" else None)
    for r in np.asarray(entry.get("skipped", [])):
        yield (*common, None, model_seed, *base(r), _f(rows.y[r]), None, None, False, asm.reason[r],
               branch_meta_json(asm, r, rows), upstream_json(asm, r))
    for r in np.asarray((entry.get("train_upstream") or {}).get("points", [])):
        yield (job_id, node_id, experiment_id, arm_id, entry.get("frame_hash"), phase, "train", None, model_seed,
               *base(r), _f(rows.y[r]), None, None, False, None, None, upstream_json(asm, r))


def evaluate_entry(entry: dict, *, task_type: str, model_config: dict, stats: dict | None) -> tuple[dict, dict]:
    """holdout 逐點預測 → ({best: 報告, last: 報告}, 統計)。只評估答案已成熟的點。"""
    rows = entry["rows"]
    pts = np.asarray(entry["points"])
    inc = np.array([rows.frame_reason[r] is None for r in pts], dtype=bool)
    y_true = rows.y[pts[inc]]
    raw = {}
    for w, out in entry["by_weights"].items():
        sub = {"pred": np.asarray(out["pred"])[inc],
               "proba": None if out.get("proba") is None else np.asarray(out["proba"])[inc],
               "dual": None if out.get("dual") is None else {k: np.asarray(v)[inc] for k, v in out["dual"].items()}}
        raw[w] = evaluate_outputs(task_type, model_config, y_true, sub, stats) if inc.any() else None
    skipped = np.asarray(entry.get("skipped", []))
    reasons = pd.Series([entry["asm"].reason[r] for r in skipped]).value_counts().to_dict() if len(skipped) else {}
    matured_le = rows.le[pts[inc]]
    # 有預測但不納入評估的點依原因分開計（2026-11-21：n_unmatured 只算 label_unmatured；缺格、跨時段、起點界外另列）
    excluded = pd.Series([str(rows.frame_reason[r]) for r in pts[~inc]]).value_counts().to_dict() if (~inc).any() else {}
    stats_out = {
        "n_points": int(len(pts) + len(skipped)), "n_predicted": int(len(pts)), "n_included": int(inc.sum()),
        "n_unmatured": int(excluded.get("label_unmatured", 0)), "n_excluded": int((~inc).sum()),
        "excluded_reasons": {str(k): int(v) for k, v in excluded.items()}, "n_skipped": int(len(skipped)),
        "skipped_reasons": {str(k): int(v) for k, v in reasons.items()},
        "cutoff_ts": str(matured_le.max())[:19] if len(matured_le) else None,
        "baseline_stats": "train_stats" if stats else "unavailable",
        "sample_set": sample_set(rows.ts[pts[inc]]),
    }
    return raw, stats_out


EXCLUSION_LABEL = {"label_contract_changed": "換約", "endpoint_no_trade": "終點無成交", "endpoint_unknown": "終點原因未明",
                   "endpoint_known_loss": "終點資料遺失", "path_gap_no_trade": "區間無成交", "path_gap_unknown": "區間缺分鐘",
                   "path_known_loss": "區間資料遺失",
                   "label_unmatured": "未成熟", "label_gap": "缺格", "label_cross_session": "跨時段",
                   "label_start_outside": "起點在界外", "prediction_not_finite": "預測非有限值"}


def holdout_counts(stats_out: dict) -> dict:
    n_unm = int(stats_out.get("n_unmatured", 0))
    return {"n_unmatured": n_unm, "n_excluded": int(stats_out.get("n_excluded", n_unm)),
            "excluded_reasons": dict(stats_out.get("excluded_reasons") or ({"label_unmatured": n_unm} if n_unm else {})),
            "n_skipped": int(stats_out.get("n_skipped", 0))}


def holdout_description(stats_out: dict, period: dict) -> str:
    c = holdout_counts(stats_out)
    parts = "、".join(f"{EXCLUSION_LABEL.get(k, k)} {v}" for k, v in c["excluded_reasons"].items()) or "無"
    return (f"測試期間 {period.get('start')}～{period.get('end')}：預測 {stats_out['n_predicted']} 筆，"
            f"其中 {stats_out['n_included']} 筆納入評估（成熟截止 {stats_out['cutoff_ts']}）；"
            f"不納入評估 {c['n_excluded']} 筆（{parts}）；輸入不足未預測 {c['n_skipped']} 筆")


def backfill_holdout_counts(r: dict, reasons: dict) -> bool:
    """舊 Phase 3 摘要（2026-11-21 以前：n_unmatured＝所有不納入評估的筆數）依逐筆原因唯讀補正（回應用，不寫回）。
    reasons＝逐筆結果中 included=false 的 exclusion_reason 計數；與舊 n_unmatured 總數不符時不動、標未知。"""
    h = r.get("holdout")
    if not isinstance(h, dict) or "excluded_reasons" in h:
        return False
    stored = int(h.get("n_unmatured") or 0)
    reasons = {str(k): int(v) for k, v in reasons.items()}
    src = "model_prediction_records（dataset=holdout、weights=best、included=false 的 exclusion_reason）"
    if sum(reasons.values()) != stored:
        h["backfilled"] = {"source": src, "status": "unknown", "n_unmatured_stored": stored,
                           "note": f"逐筆不納入筆數 {sum(reasons.values())} 與摘要 {stored} 不符，維持原值"}
        return False
    h.update(n_unmatured=reasons.get("label_unmatured", 0), n_excluded=stored, excluded_reasons=reasons)
    h["backfilled"] = {"source": src, "n_unmatured_stored": stored}
    for e in r.get("evaluations") or []:
        d = e.get("dataset") or {}
        if d.get("split") == "holdout":
            d.update(holdout_counts(h))
            d["description"] = holdout_description({**h, "n_included": d.get("n_samples", h.get("n_included"))},
                                                   d.get("task_data_range") or {})
            d["backfilled"] = h["backfilled"]
    return True


def holdout_evaluations(node_id: str, raw: dict, *, specs: dict | None, phase, period: dict, stats_out: dict) -> list:
    """與訓練時 evaluations 相同格式；dataset.split=holdout、point＝best／last 權重。"""
    heads = {h["key"]: h for h in (specs or {}).get("heads", [])}
    dataset = {"split": "holdout", "label": SPLIT_LABEL["holdout"], "selection": "holdout", "phase": phase,
               "n_samples": stats_out["n_included"], **holdout_counts(stats_out), "task_data_range": period,
               "description": holdout_description(stats_out, period)}
    out = []
    for kind in ("best", "last"):
        report = raw.get(kind)
        if not report:
            continue
        point = {"kind": kind, "weights": kind, "label": "最佳權重（best）" if kind == "best" else "最後權重（last）"}
        parts = [(h, report[h]) for h in heads if h != "default" and isinstance(report.get(h), dict)]
        for head, rep in parts or [("default", report)]:
            metrics, unavailable, baselines = _report_to_metrics(rep)
            out.append({"id": f"{node_id}/{head}/holdout/{kind}", "model_node": node_id, "head": head,
                        "head_label": heads.get(head, {}).get("label", head), "task": heads.get(head, {}).get("task"),
                        "dataset": dataset, "point": point, "metrics": metrics, "unavailable": unavailable,
                        "baselines": baselines})
    return out


def _fold_info(entry: dict, fold: int) -> dict:
    """該折模型的訓練截止：train_end＝最晚訓練樣本的決策時刻；train_max_label_end＝訓練樣本中最晚的答案可用時間。"""
    info = (entry.get("fold_info") or {}).get(fold) or {}
    return {k: (None if v is None or (isinstance(v, np.datetime64) and np.isnat(v)) else str(v)[:19])
            for k, v in info.items()}


def upstream_oof_rows(entry: dict, *, job_id, node_id: str, phase=None, model_seed=None, experiment_id=None,
                      arm_id=None, frame_hash=None):
    """上游樣本外預測（upstream_policy.save_oof=true，2026-11-21）：每個有折內預測的列一筆，dataset="upstream_oof"、
    weights="best"（各折模型的 best 權重）；proba＝default 輸出（分類機率，欄位順序即類別索引）；
    upstream 欄位記 {"fold": 折次}。"""
    from training.output_specs import DEFAULT_OUTPUT

    rows, asm, fold = entry["rows"], entry["asm"], entry["fold"]
    vals = entry["values"][DEFAULT_OUTPUT]
    cls = entry["task_type"] == "classification" and vals.shape[1] > 1
    common = (job_id, node_id, experiment_id, arm_id, frame_hash, phase, "upstream_oof")
    for r in np.nonzero(fold >= 0)[0]:
        v = vals[r]
        if not np.all(np.isfinite(v)):
            continue
        y_pred = float(np.argmax(v)) if cls else float(v[0])
        proba = json.dumps([float(x) for x in v]) if cls else None
        yield (*common, "best", model_seed, _dt(rows.ts[r]), _dt(rows.tau[r]), _dt(asm.window_start[r]),
               _dt(rows.target_ts[r]), _dt(rows.le[r]), _f(rows.y[r]), y_pred, proba, True, None, None,
               json.dumps({"fold": int(fold[r]), **_fold_info(entry, int(fold[r]))}))
