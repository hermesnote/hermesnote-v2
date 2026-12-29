"""固定表徵與線性層（規格 TX-V2-20261230 v1.0，B2）：離線工具，需要 torch（在訓練容器執行）。

  extract_from_graph   載入同一來源的權重與原有前處理，eval 模式（關閉 dropout），取最後線性映射前的向量 z，
                       連同該層的 W、b 與輸出變換，並用 W·z＋b 重建原輸出、回報逐筆最大誤差
  refit_linear         編碼器固定，在較晚、且與驗證分離的區間重估線性層（只算 W、b，不碰權重與正規化參數）
  apply_linear         用重估的線性層產生預報；座標不同（權重、節點或前處理不同）就拒絕

coordinate_id＝權重＋前處理＋最佳／最後的雜湊：不同折次、來源模型或前處理版本的向量不是同一組座標，不能混用。
目前支援 LSTM 單頭（分類、回歸、正值輸出）。只讀產物，不寫資料庫。

命令列（訓練容器內，讀正式產物與行情、輸出 npz）：
  python -m training.representation --job <job_id> --node <node_id> --start YYYY-MM-DD --end YYYY-MM-DD --out rep.npz
"""

import hashlib
import json

import numpy as np
import pandas as pd

VERSION = "representation-1"
TOLERANCE = 1e-5  # 相對於輸出尺度的容差（權重是 float32，重建用 float64）


def coordinate_id(weights: bytes, preprocessing_state: dict, which: str) -> str:
    h = hashlib.sha256(bytes(weights))
    h.update(json.dumps(preprocessing_state, sort_keys=True, default=str).encode())
    h.update(which.encode())
    return h.hexdigest()


def _transform(u: np.ndarray, model_config: dict) -> np.ndarray:
    """線性輸出 u（n, out_dim）→ 模型的原輸出。"""
    mode, sc = model_config["mode"], model_config["target_scaling"]
    if mode == "cls":
        e = np.exp(u - u.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    if mode == "pos":
        return np.exp(u[:, 0]) * sc["std"]
    return u[:, 0] * sc["std"] + sc["mean"]


def _encode(model, X, batch: int = 2048) -> np.ndarray:
    import torch

    got = []
    hook = model.head.register_forward_pre_hook(lambda _m, args: got.append(args[0].detach().cpu().numpy().astype(np.float64)))
    try:
        model.eval()
        with torch.no_grad():
            for i in range(0, len(X), batch):
                idx = np.arange(i, min(i + batch, len(X)))
                model(torch.tensor(np.asarray(X[idx], dtype=np.float32)))
    finally:
        hook.remove()
    return np.concatenate(got)


def extract(art: dict, X, *, which: str = "best") -> dict:
    """art：模型產物（weights／weights_last／model_config／preprocessing_state）；X：同一前處理組出的窗格。"""
    import io

    import torch

    from training.registry import architectures  # noqa: F401 — 要先載入登記表，直接先匯入 lstm 會循環匯入
    from training.registry import lstm

    if art["architecture_key"] != lstm.KEY:
        raise ValueError(f"固定表徵目前只支援 lstm，收到 {art['architecture_key']!r}")
    mc = art["model_config"]
    if mc["mode"] == "dual":
        raise ValueError("固定表徵目前只支援單頭（heads=single）")
    blob = bytes(art["weights"] if which == "best" else art["weights_last"])
    model = lstm.build_net(mc["n_features"], mc["config"], mc["out_dim"], mc.get("input_layout"))
    model.load_state_dict(torch.load(io.BytesIO(blob), map_location="cpu"))
    z = _encode(model, X)
    W = model.head.weight.detach().numpy().astype(np.float64)
    b = model.head.bias.detach().numpy().astype(np.float64)
    rebuilt = _transform(z @ W.T + b, mc)
    preds = lstm._predictors(model, mc["mode"], mc["target_scaling"], "cpu")
    Xa = np.asarray(X[np.arange(len(X))], dtype=np.float32)
    original = preds["predict_proba"](Xa) if mc["mode"] == "cls" else preds["predict"](Xa)
    scale = max(1.0, float(np.abs(original).max())) if len(original) else 1.0
    err = float(np.abs(rebuilt - original).max()) if len(original) else 0.0
    return {"version": VERSION, "which": which, "coordinate_id": coordinate_id(blob, art["preprocessing_state"], which),
            "weights_sha256": hashlib.sha256(blob).hexdigest(), "z": z, "W": W, "b": b, "mode": mc["mode"],
            "target_scaling": dict(mc["target_scaling"]), "output": original, "rebuilt": rebuilt,
            "check": {"max_abs_error": err, "tolerance": TOLERANCE * scale, "relative_tolerance": TOLERANCE, "n": int(len(z)),
                      "ok": err <= TOLERANCE * scale}}


def extract_from_graph(graph_spec: dict, artifacts: dict, dfs: dict, start, end, *, which: str = "best") -> dict:
    """用推論同一套組裝取得 [start, end) 每個發報點的 z，附時間、真值與答案可用時間。"""
    from training import v2_inputs as vi
    from training.engine_v2 import run_infer_v2

    out = run_infer_v2(graph_spec, artifacts, dfs, start, end, weights=("best",))
    nid = out["node_id"]
    art = artifacts[nid]
    nz = vi.apply_normalization(out["asm"], art["preprocessing_state"])
    pts = out["points"]
    R = extract(art, vi.packed(out["asm"], nz, pts), which=which)
    rows = out["rows"]
    ok = np.array([rows.frame_reason[r] is None for r in pts], dtype=bool)
    t = rows.clock.origin_end[pts] if rows.clock is not None else rows.tau[pts]
    R.update(node_id=nid, t=t, issue_ts=rows.tau[pts], answer_available=rows.le[pts], y=np.where(ok, rows.y[pts], np.nan),
             source_period={"start": graph_spec.get("start"), "end": graph_spec.get("end")})
    return R


def _loss(eta, ys, loss: str) -> float:
    return float(np.mean(eta + ys * np.exp(-eta))) if loss == "variance_s" else float(np.mean((eta - ys) ** 2))


def refit_linear(R: dict, *, fit_start, fit_end, eval_start, loss: str | None = None, ridge: float = 1e-6,
                 source_train_end=None, max_iter: int = 100) -> dict:
    """在 [fit_start, fit_end) 重估線性層。樣本的起點要在區間內、答案可用時間要早於 fit_end 與 eval_start；
    區間必須晚於來源模型的訓練期間（source_train_end，預設＝來源圖的 end），與之後的評估區間分開。

      mse         恆等輸出：標準化尺度上的最小平方（ridge 只加在 W，不加在 b）
      variance_s  正值輸出 f＝c·exp(W·z＋b)：S(Y,f) 對 (W,b) 是凸的，用牛頓法"""
    ts = lambda v: np.datetime64(pd.Timestamp(v), "ns")  # noqa: E731
    a, b, e = ts(fit_start), ts(fit_end), ts(eval_start)
    src_end = ts(source_train_end if source_train_end is not None else R["source_period"]["end"])
    if a < src_end:
        raise ValueError(f"重估區間（{fit_start} 起）必須晚於來源模型的訓練期間（到 {src_end}）")
    if b > e:
        raise ValueError("重估區間不能超過評估起點（要與驗證分離）")
    if R["mode"] == "cls":
        raise ValueError("分類輸出目前只支援取出表徵與重建，不支援重估線性層")
    loss = loss or ("variance_s" if R["mode"] == "pos" else "mse")
    if (loss == "variance_s") != (R["mode"] == "pos"):
        raise ValueError("正值輸出用 loss=variance_s，恆等輸出用 loss=mse")
    m = (R["t"] >= a) & (R["t"] < b) & np.isfinite(R["y"]) & (R["answer_available"] < min(b, e))
    n = int(m.sum())
    d = R["z"].shape[1]
    if n < d + 1:
        raise ValueError(f"重估區間可用樣本 {n} 筆，少於參數個數 {d + 1}")
    sc = R["target_scaling"]
    ys = (R["y"][m] - sc["mean"]) / sc["std"]
    A = np.c_[R["z"][m], np.ones(n)]
    pen = ridge * np.r_[np.ones(d), 0.0]
    w0 = np.r_[R["W"][0], R["b"][0]]
    if loss == "mse":
        w = np.linalg.lstsq(A.T @ A / n + np.diag(pen), A.T @ ys / n, rcond=None)[0]
        it = 1
    else:
        w = w0.copy()
        obj = lambda v: _loss(A @ v, ys, loss) + 0.5 * float((pen * v * v).sum())  # noqa: E731
        cur, it = obj(w), 0
        for it in range(1, max_iter + 1):
            q = ys * np.exp(-(A @ w))
            grad = A.T @ (1.0 - q) / n + pen * w
            H = (A * q[:, None]).T @ A / n + np.diag(pen) + 1e-12 * np.eye(d + 1)
            step, t = np.linalg.lstsq(H, grad, rcond=None)[0], 1.0
            while t > 1e-10 and not obj(w - t * step) <= cur:
                t /= 2
            new = obj(w - t * step)
            if not new < cur - 1e-12:
                break
            w, cur = w - t * step, new
    return {"version": VERSION, "coordinate_id": R["coordinate_id"], "mode": R["mode"], "target_scaling": dict(sc), "loss": loss,
            "ridge": ridge, "W": w[:d].reshape(1, -1), "b": w[d:], "n_fit": n, "iterations": it,
            "fit_start": str(a)[:19], "fit_end": str(b)[:19], "eval_start": str(e)[:19],
            "max_answer_available": str(R["answer_available"][m].max())[:19],
            "loss_before": _loss(A @ w0, ys, loss), "loss_after": _loss(A @ w, ys, loss)}


def apply_linear(fit: dict, R: dict) -> np.ndarray:
    if fit["coordinate_id"] != R["coordinate_id"]:
        raise ValueError("線性層與表徵不是同一組座標（來源權重、折次或前處理版本不同），不能混用")
    return _transform(R["z"] @ fit["W"].T + fit["b"], {"mode": fit["mode"], "target_scaling": fit["target_scaling"]})


def _main():
    import argparse
    import asyncio
    from datetime import date

    from training.worker_v2 import _artifact_chain, load_v2

    ap = argparse.ArgumentParser(description="取出 LSTM 固定表徵（唯讀）")
    for k in ("job", "node", "start", "end", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--which", choices=("best", "last"), default="best")
    a = ap.parse_args()

    async def go():
        snap, arts = await _artifact_chain(a.job, a.node)
        dfs, _req = await load_v2(snap, date.fromisoformat(a.start), date.fromisoformat(a.end))
        return snap, arts, dfs

    snap, arts, dfs = asyncio.run(go())
    R = extract_from_graph(snap, arts, dfs, a.start, a.end, which=a.which)
    meta = {k: R[k] for k in ("version", "which", "coordinate_id", "weights_sha256", "mode", "target_scaling", "node_id",
                              "source_period", "check")}
    np.savez_compressed(a.out, z=R["z"], W=R["W"], b=R["b"], t=R["t"], issue_ts=R["issue_ts"], answer_available=R["answer_available"],
                        y=R["y"], output=R["output"], meta=json.dumps({**meta, "job_id": a.job}, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    _main()
