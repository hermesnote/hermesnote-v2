"""時鐘期距任務的「整份任務相同」追溯欄位與結算核對（規格 TX-V2-20261230 v1.0，A7）。

存在任務結果的 forecast_spec；逐筆不同的欄位（契約、交易日、t、T、旗標、原因…）在逐筆結果的 branches._clock。
兩者合起來就是一筆預報的完整來歷（見 expand_record），不必回查可能已重建的最新行情表。
"""

import hashlib

import numpy as np

from training import clock
from training import forecast_scores as fs


def _sha(b) -> str | None:
    return None if b is None else hashlib.sha256(bytes(b)).hexdigest()


def build(ctx, node_id: str, *, entry: dict, weights: dict, job_id: str, model_config: dict, data_report: dict,
          source: dict | None = None) -> dict | None:
    """ctx：engine_v2.Ctx；entry：逐筆結果；weights：{"best": bytes, "last": bytes}；source：推論時的來源任務。
    舊的按根數標籤回 None。"""
    node = ctx.nodes[node_id]
    ln = ctx.nodes[node["label"]]
    cl = ctx.clock_label(ln["id"])
    if cl is None:
        return None
    p = ln.get("params") or {}
    floor = (ctx.settings.get("scoring") or {}).get("variance_floor")
    kind = fs.kind_of(ln)
    scores = fs.score_entry(entry, ln, node.get("params"), floor)
    tf = ln["timeframe"]
    rr = ((data_report.get("timeframes") or {}).get(tf)) or {}
    pts = np.asarray(entry["points"], dtype=np.int64)
    rows = entry["rows"]
    not_issued = {}
    for r in cl_reasons(rows, cl):
        not_issued[r] = not_issued.get(r, 0) + 1
    out_cfg = (model_config or {}).get("output") or {"transform": "none"}
    cfg = (model_config or {}).get("config") or {}
    versions = {w: f"{job_id}:{node_id}:{w}:{(_sha(b) or '')[:12]}" for w, b in weights.items() if b is not None}
    alignment = (data_report.get("alignment") or {}).get("delays") or {}
    return {
        "spec": clock.SPEC_REF, "rules_version": clock.RULES_VERSION,
        "product": tf.split("_", 1)[0].upper(), "timeframe": tf, "timezone": "Asia/Taipei",
        "target": {"outcome": ln["outcome"], "labeling_rule": ln.get("labeling_rule", "fixed_threshold"), "kind": kind,
                   "unit": "bp2" if kind == "variance" else ("probability" if (scores or {}).get("event") else None)},
        "horizon": cl.H, "horizon_unit": "minutes", "price_mode": cl.price_mode, "origin": p.get("origin") or {},
        "event": (scores or {}).get("event"),
        "forecast_versions": versions, "weights_sha256": {w: _sha(b) for w, b in weights.items()},
        "source": source,
        "model_family": node["key"], "model_seed": (node.get("params") or {}).get("seed"),
        "split_seed": ctx.settings.get("split_seed", 42), "validation_start": ctx.settings.get("validation_start"),
        "preprocessing_version": 2, "pipeline_version": data_report.get("pipeline_version"),
        "output_transform": out_cfg, "training_loss": out_cfg.get("training_loss") or cfg.get("loss"),
        "selection_metric": (cfg.get("early_stopping") or {}).get("monitor"),
        "scoring": {"variance_floor": floor, "log_loss_clip": fs.LOG_LOSS_CLIP},
        "data": {"content_sha256": (data_report.get("content_hash") or {}).get("sha256"),
                 "period_sha256": (((data_report.get("content_hash") or {}).get("timeframes") or {}).get(tf) or {}).get("period_sha256"),
                 "table": rr.get("table"),
                 "rule_versions": rr.get("rule_versions"), "load_start": rr.get("load_start") or rr.get("start"), "end": rr.get("end")},
        "assumptions": {"publication_delay": alignment.get(tf), "issue_delay_sec": (ctx.settings.get("clock") or {}).get("issue_delay_sec", 0),
                        "issue_delay_status": "assumed", "unknown_gap": cl.grid.unknown_gap if cl.price_mode == "carry" else "invalid",
                        "note": "只有缺列證據的空格記為原因未明；沿用前價且 unknown_gap=no_trade 時當成無成交，影響筆數見 accounting.assumed_no_trade"},
        "calendar": cl.grid.report(),
        "accounting": {**cl.accounting(pts), "not_issued_in_period": not_issued, "input_skipped": int(len(entry.get("skipped", [])))},
        "scores": scores,
    }


def cl_reasons(rows, cl):
    """框架內、因發報前就知道的條件而不發報的起點原因。"""
    m = np.isin(rows.status, ("excluded", "holdout", "val", "train")) & ~cl.eligible
    return [str(r) for r in cl.direction_reason[m]]


def attach(result: dict, spec: dict | None) -> None:
    """寫進單一節點的任務結果，並把整體分數併進 evaluations。"""
    if spec is None:
        return
    result["forecast_spec"] = spec
    fs.add_to_evaluations(result.get("evaluations"), result.get("metric_specs"), spec.get("scores"))


RUN_FIELDS = ("product", "horizon", "horizon_unit", "price_mode")


def expand_record(rec: dict, spec: dict) -> dict:
    """逐筆結果＋forecast_spec → 一筆完整預報（介面輸出）。"""
    c = ((rec.get("branches") or {}) or {}).get("_clock") or {}
    kind = (spec.get("target") or {}).get("kind")
    flag = c.get("variance" if kind == "variance" else "direction") or {}
    w = rec.get("weights")
    has_forecast = w is not None and rec.get("y_pred") is not None
    status = ("not_forecast" if not has_forecast else "scored" if rec.get("included")
              else "pending" if rec.get("exclusion_reason") == clock.PENDING else "unscorable")
    return {
        "record_id": rec.get("id"), **{k: spec.get(k) for k in RUN_FIELDS}, "target": spec.get("target"),
        "contract": c.get("contract"), "trading_day": c.get("trading_day"), "session": c.get("session"),
        "t": c.get("origin_ts"), "T": c.get("target_end_ts"), "issue_ts": c.get("issue_ts"),
        "input_available_ts": rec.get("decision_available_ts"), "answer_available_ts": rec.get("target_available_ts"),
        "dataset": rec.get("dataset"), "weights": w, "forecast_version": (spec.get("forecast_versions") or {}).get(w),
        "data_sha256": (spec.get("data") or {}).get("content_sha256"), "status": status,
        "valid": flag.get("valid"), "exclusion_reason": rec.get("exclusion_reason"),
        "y_true": rec.get("y_true"), "y_pred": rec.get("y_pred"),
        "price_origin": c.get("price_origin"), "price_end": c.get("price_end"), "end_traded": c.get("end_traded"),
        "end_price_age_min": c.get("end_price_age_min"), "n_gaps": c.get("n_gaps"),
        "direction_flag": c.get("direction"), "variance_flag": c.get("variance"), "windows": c.get("windows"),
        "score": fs.row_score(kind, spec.get("event"), rec, (spec.get("scoring") or {}).get("variance_floor")) if has_forecast and kind else {},
    }
