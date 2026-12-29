"""規格 TX-V2-20261230 v1.0 的驗收測試 T01～T13（全部合成資料；容差 TOL）。

T01～T07、T10、T11 對公式與時段；T08、T09 走完整 v2 引擎；T12 重播；T13 固定表徵。另有舊模式不變、設定驗證、
結算核對與 worker／介面輸出的端到端檢查。"""

import asyncio
import json
import math
import os
import sys
import unittest
import warnings

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)
warnings.filterwarnings("ignore")

import tests  # noqa: E402,F401 — 正式 DB 防護
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tests.contract_harness import lstm_params, xgb_params  # noqa: E402
from training import alignment as al  # noqa: E402
from training import clock  # noqa: E402
from training import engine_v2 as ev  # noqa: E402
from training import forecast_scores as fs  # noqa: E402
from training import replay as rp  # noqa: E402
from training.content_hash import frame_content_hash  # noqa: E402
from training.graph_refs import GraphValidationError, validate_graph_spec  # noqa: E402
from training.registry import clock_features as cf  # noqa: E402

TOL = 1e-6
Y1 = 19801.816818
Y3 = 9900.908409


def bars(rows, contract="202401", session="day", day="2024-01-10"):
    """rows：[(結束時刻, 收盤價[, 覆寫欄位])]；結束時刻可帶日期。"""
    out = []
    for t, p, *o in rows:
        end = pd.Timestamp(t if len(t) > 5 else f"{day} {t}")
        r = {"bar_start_ts": end - pd.Timedelta(minutes=1), "bar_end_ts": end, "datetime": end - pd.Timedelta(minutes=1),
             "open": p, "high": p, "low": p, "close": p, "volume": 5.0, "trades": 3, "contract_month": contract,
             "session": session, "trading_day": pd.Timestamp(day).date()}
        r.update(o[0] if o else {})
        out.append(r)
    return pd.DataFrame(out)


def tfdata(df, delay=0, **cfg):
    T = al.TfData("tx_1m", df, delay)
    T.clock_cfg = cfg or None
    return T


def lab(df, H=2, mode="raw", delay=0, origin=None, as_of=None, **cfg):
    return clock.ClockLabel(tfdata(df, delay, **cfg), H, mode, origin, as_of=as_of)


class ClockLabelTests(unittest.TestCase):
    def one(self, df, mode="raw", i=0, **kw):
        c = lab(df, mode=mode, **kw)
        return c, i

    def test_t01_round_trip(self):
        for mode in ("raw", "carry"):
            c = lab(bars([("09:23", 100), ("09:24", 101), ("09:25", 100)]), mode=mode)
            self.assertTrue(c.direction_ok[0] and c.variance_ok[0])
            self.assertEqual(c.raw("log_return")[0][0], 0.0)
            self.assertAlmostEqual(c.variance[0], Y1, delta=TOL)

    def test_t01_labels_two_and_three_class(self):
        for k, want in ((2, 0.0), (3, 1.0)):
            y, *_ = ctx_labels(bars([("09:23", 100), ("09:24", 101), ("09:25", 100)]), {"n_classes": k})
            self.assertEqual(y[0], want)  # 二分類 0；三分類 1＝平

    def test_t02_flat_is_scored(self):
        c = lab(bars([("09:23", 100), ("09:24", 100), ("09:25", 100)]))
        self.assertTrue(c.variance_ok[0])
        self.assertEqual(c.variance[0], 0.0)  # 剛好是 0，不是極小值
        self.assertEqual(fs.variance_s([c.variance[0]], [1.0])[0], 0.0)

    def test_t03_gap_in_the_middle(self):
        df = bars([("09:23", 100), ("09:25", 101), ("09:26", 99)])
        raw, carry = lab(df), lab(df, mode="carry")
        for c in (raw, carry):
            self.assertTrue(c.direction_ok[0])
            self.assertEqual(c.pT[0], 101)
            self.assertGreater(c.raw("log_return")[0][0], 0)
            self.assertEqual(int(c.n_gaps[0]), 1)
            self.assertEqual(str(c.target_end[0])[11:16], "09:25")
        self.assertFalse(raw.variance_ok[0])
        self.assertEqual(raw.variance_reason[0], "path_gap_unknown")
        self.assertAlmostEqual(carry.variance[0], Y3, delta=TOL)
        self.assertTrue(carry.assumed[0])
        zero = bars([("09:23", 100), ("09:24", 100, {"volume": 0.0, "trades": 0}), ("09:25", 101), ("09:26", 99)])
        z = lab(zero)
        self.assertEqual(z.variance_reason[0], "path_gap_no_trade")  # 有確認無成交的證據時分得出來
        self.assertFalse(lab(zero, mode="carry").assumed[0])

    def test_t04_endpoint_without_trade(self):
        df = bars([("09:23", 100), ("09:24", 101), ("09:26", 99)])
        raw, carry = lab(df), lab(df, mode="carry")
        self.assertFalse(raw.direction_ok[0] or raw.variance_ok[0])
        self.assertEqual(raw.direction_reason[0], "endpoint_unknown")
        self.assertEqual((carry.pT[0], int(carry.age_min[0]), bool(carry.end_traded[0])), (101, 1, False))
        self.assertGreater(carry.raw("log_return")[0][0], 0)
        self.assertAlmostEqual(carry.variance[0], Y3, delta=TOL)
        strict = lab(df, mode="carry", unknown_gap="exclude")
        self.assertFalse(strict.direction_ok[0] or strict.variance_ok[0])

    def test_t05_roll_and_known_loss(self):
        roll = bars([("09:23", 100), ("09:24", 101), ("09:25", 100, {"contract_month": "202402"})])
        for mode in ("raw", "carry"):
            c = lab(roll, mode=mode)
            self.assertEqual((c.direction_reason[0], c.variance_reason[0]), ("label_contract_changed",) * 2)
        loss = bars([("09:23", 100), ("09:25", 101)])
        for mode in ("raw", "carry"):
            c = lab(loss, mode=mode, known_loss=[["2024-01-10 09:23", "2024-01-10 09:24"]])
            self.assertTrue(c.direction_ok[0])
            self.assertEqual(c.variance_reason[0], "path_known_loss")
            self.assertTrue(np.isnan(c.variance[0]))
        tail = bars([("09:23", 100), ("09:26", 99)])
        c = lab(tail, mode="carry", known_loss=[["2024-01-10 09:23", "2024-01-10 09:24"]])
        self.assertEqual(c.direction_reason[0], "endpoint_known_loss")  # 遺失那分鐘可能有更晚的成交，不能沿用

    def test_t06_midnight_and_session_end(self):
        night = bars([("2024-01-10 23:59", 100), ("2024-01-11 00:00", 101), ("2024-01-11 00:01", 100)], session="night", day="2024-01-11")
        c = lab(night)
        self.assertEqual(str(c.target_end[0])[:16], "2024-01-11T00:01")
        self.assertAlmostEqual(c.variance[0], Y1, delta=TOL)
        both = pd.concat([bars([("13:44", 100), ("13:45", 101)]),
                          bars([("2024-01-10 15:01", 102), ("2024-01-10 15:02", 103)], session="night", day="2024-01-11")])
        c = lab(both)
        self.assertEqual(c.direction_reason[0], "target_out_of_session")
        self.assertFalse(c.eligible[0])

    def test_expiry_day_and_closing_print(self):
        # 2024-01-17 是 202401 的到期日：日盤 13:30 結束；13:31 那一根是收盤撮合，不當成額外一分鐘
        ex = bars([("13:28", 100), ("13:29", 101), ("13:30", 100), ("13:31", 105)], day="2024-01-17")
        c = lab(ex)
        self.assertTrue(c.variance_ok[0])
        self.assertEqual(list(c.direction_reason[1:]), ["target_out_of_session", "target_out_of_session", "origin_outside_session"])
        normal = lab(bars([("13:28", 100), ("13:29", 101), ("13:30", 100), ("13:31", 105)], day="2024-01-16"))
        self.assertTrue(normal.direction_ok[1])
        n = bars([("2024-01-11 04:59", 100), ("2024-01-11 05:00", 101), ("2024-01-11 05:01", 102)], session="night", day="2024-01-11")
        self.assertFalse(lab(n, H=1).eligible[1])
        s = clock.resolve_schedule(None)
        for cm, d in {"202401": "2024-01-17", "202301": "2023-01-30", "201502": "2015-02-24", "201308": "2013-08-22"}.items():
            self.assertEqual(str(clock.expiry_date(cm, s)), d)

    def test_t10_minutes_horizon(self):
        mins = pd.date_range("2024-01-10 09:23", "2024-01-10 10:30", freq="min")
        df = bars([(str(t), 100 + i % 3) for i, t in enumerate(mins)])
        for H, end in ((15, "09:38"), (30, "09:53"), (60, "10:23")):
            c = lab(df, H=H)
            self.assertEqual(str(c.target_end[0])[11:16], end)
            self.assertTrue(c.variance_ok[0])
        self.assertEqual(str(lab(df, H=60).target_end[30])[11:16], "10:53")

    def test_pending_not_called_no_trade(self):
        c = lab(bars([("09:23", 100), ("09:24", 101)]))
        self.assertEqual((c.direction_reason[0], c.variance_reason[0]), ("label_unmatured",) * 2)
        d = lab(bars([("09:23", 100), ("09:24", 101), ("09:25", 102)]), delay=120, as_of="2024-01-10 09:26")
        self.assertEqual(d.direction_reason[0], "label_unmatured")  # 09:25 結束、09:27 才可用

    def test_accounting_balances_per_target(self):
        rng = np.random.default_rng(0)
        mins = pd.date_range("2024-01-10 08:46", periods=290, freq="min")
        keep = rng.random(len(mins)) > 0.15
        df = bars([(str(t), 100 + rng.integers(-3, 4)) for t, k in zip(mins, keep) if k])
        c = lab(df, H=15)
        acc = c.accounting(np.nonzero(c.eligible)[0])
        for k in ("direction", "variance"):
            a = acc[k]
            self.assertEqual(a["scorable"] + a["pending"] + a["unscorable"], acc["issued"])
            self.assertEqual(sum(a["unscorable_reasons"].values()), a["unscorable"])
        self.assertLess(acc["variance"]["scorable"], acc["direction"]["scorable"])
        self.assertGreater(acc["direction"]["pending"], 0)

    def test_variance_matches_brute_force(self):
        rng = np.random.default_rng(3)
        mins = pd.date_range("2024-01-10 08:46", periods=299, freq="min")
        px = {t: 18000 + float(x) for t, x in zip(mins, np.cumsum(rng.integers(-5, 6, len(mins)))) if rng.random() > 0.1}
        df = bars([(str(t), p) for t, p in px.items()])
        for mode in ("raw", "carry"):
            c = lab(df, H=30, mode=mode)
            for i in range(0, len(df), 7):
                t = df["bar_end_ts"][i]
                path, last = [], None
                for j in range(31):
                    p = px.get(t + pd.Timedelta(minutes=j))
                    last = p if p is not None else (last if mode == "carry" else None)
                    path.append(last)
                end = t + pd.Timedelta(minutes=30)
                settled = end <= df["bar_end_ts"].iloc[-1] and end <= pd.Timestamp("2024-01-10 13:45")
                self.assertEqual(bool(c.variance_ok[i]), settled and None not in path)
                if not c.variance_ok[i]:
                    continue
                want = sum((1e4 * math.log(b / a)) ** 2 for a, b in zip(path, path[1:]))
                self.assertAlmostEqual(c.variance[i], want, delta=1e-6)


def ctx_labels(df, params, outcome="log_return", rule="fixed_threshold", **settings):
    g = {"mode": "v2", "start": "2024-01-01", "end": "2024-02-01", "settings": settings,
         "nodes": [{"id": "f", "type": "feature", "key": "raw_price", "timeframe": "tx_1m"},
                   {"id": "l", "type": "label", "timeframe": "tx_1m", "outcome": outcome, "labeling_rule": rule,
                    "params": {"horizon": 2, "horizon_unit": "minutes", **params}},
                   {"id": "m", "type": "model", "key": "xgboost", "inputs": ["f"], "label": "l", "window": 1, "params": xgb_params()}]}
    return ev.Ctx(g, {"tx_1m": df}).labels("l")


class ScoreTests(unittest.TestCase):
    def test_t07_scores(self):
        self.assertAlmostEqual(fs.brier([1], [0.8])[0], 0.04, delta=1e-12)
        self.assertAlmostEqual(fs.log_loss([1], [0.8])[0], 0.223144, delta=1e-6)
        self.assertAlmostEqual(fs.variance_s([4], [2])[0], 2.693147, delta=1e-6)

    def test_three_class_same_event_as_binary(self):
        lbl = {"outcome": "log_return", "labeling_rule": "fixed_threshold", "params": {"n_classes": 3}}
        e = fs.up_event(lbl)
        self.assertEqual((e["classes"], e["index"], e["event"]), (["down", "flat", "up"], 2, "P(T) > P(t)"))
        s3 = fs.row_score("direction", e, {"y_true": 1.0, "y_pred": 1.0, "proba": [0.1, 0.1, 0.8]})
        s2 = fs.row_score("direction", fs.up_event({**lbl, "params": {"n_classes": 2}}), {"y_true": 0.0, "y_pred": 1.0, "proba": [0.2, 0.8]})
        self.assertEqual(s3["up"], 0)
        self.assertAlmostEqual(s3["brier"], s2["brier"], delta=1e-12)

    def test_floor_is_explicit(self):
        s = fs.score_forecasts("variance", [1.0, 0.0], f=[-3.0, 2.0])
        self.assertIsNone(s["variance_s"])
        self.assertEqual((s["n"], s["n_nonpositive"]), (2, 1))
        s = fs.score_forecasts("variance", [1.0, 0.0], f=[-3.0, 2.0], floor=0.5)
        self.assertAlmostEqual(s["variance_s"], np.mean([math.log(0.5) + 2, math.log(2)]))
        self.assertEqual(s["n_floored"], 1)
        r = fs.row_score("variance", None, {"y_true": 1.0, "y_pred": -3.0}, floor=0.5)
        self.assertEqual((r["forecast"], r["forecast_scored"], r["floored"]), (-3.0, 0.5, True))


class FeatureTests(unittest.TestCase):
    def test_t11_two_minute_history(self):
        T = tfdata(bars([("08:46", 100), ("08:47", 101), ("08:48", 100)]))
        v, short, _ = cf.raw_values("clock_variance", T, {"windows": [2]})
        self.assertAlmostEqual(v[2, 0], Y1, delta=TOL)
        self.assertTrue(short[0, 0] and short[1, 0] and not short[2, 0])
        # 同樣三個價格，但第一筆屬於前一盤：標示歷史不足，不借用
        df = pd.concat([bars([("2024-01-10 05:00", 100)], session="night"), bars([("08:46", 101), ("08:47", 100)])])
        v, short, _ = cf.raw_values("clock_variance", tfdata(df), {"windows": [2]})
        self.assertTrue(np.isnan(v[2, 0]) and short[2, 0])
        flagged = cf.compute("clock_variance", tfdata(df), {"windows": [2], "on_insufficient": "flag"})
        self.assertEqual(flagged[2].tolist(), [0.0, 1.0])

    def test_returns_session_variance_minutes_trades(self):
        T = tfdata(bars([("08:46", 100), ("08:47", 101), ("08:48", 100)]))
        r = 1e4 * math.log(1.01)
        v = cf.compute("clock_return", T, {"lags": [0, 1], "output": ["return", "square"]})
        np.testing.assert_allclose(v[2], [-r, r * r, r, r * r], rtol=1e-12)
        self.assertTrue(np.isnan(v[0]).all())
        s = cf.compute("clock_session_variance", T, {})[:, 0]
        self.assertTrue(np.isnan(s[0]))  # 第一個報酬要有兩個價格
        np.testing.assert_allclose(s[1:], [r * r, 2 * r * r], rtol=1e-12)
        self.assertEqual(cf.compute("clock_session_minutes", T, {})[:, 0].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(cf.compute("raw_trades", T, {})[:, 0].tolist(), [3.0, 3.0, 3.0])

    def test_gap_modes(self):
        df = bars([("08:46", 100), ("08:48", 101), ("08:49", 101)])
        v, short, gap = cf.raw_values("clock_variance", tfdata(df), {"windows": [2]})
        self.assertTrue(gap[1, 0] and not short[1, 0])
        v, *_ = cf.raw_values("clock_variance", tfdata(df), {"windows": [2], "gap": "carry"})
        self.assertAlmostEqual(v[1, 0], Y3, delta=TOL)
        v, _, gap = cf.raw_values("clock_variance", tfdata(df, known_loss=[["2024-01-10 08:46", "2024-01-10 08:47"]]),
                                  {"windows": [2], "gap": "carry"})
        self.assertTrue(gap[1, 0])

    def test_no_future_no_roll(self):
        df = bars([("08:46", 100), ("08:47", 101), ("08:48", 100, {"contract_month": "202402"}), ("08:49", 101, {"contract_month": "202402"})])
        _v, short, _ = cf.raw_values("clock_variance", tfdata(df), {"windows": [1, 2]})
        self.assertTrue(short[2, 0] and short[3, 1] and not short[3, 0])
        for key, p in (("clock_variance", {"windows": [2], "gap": "carry"}), ("clock_return", {"lags": [0, 1]}), ("clock_session_variance", {"gap": "carry"})):
            full = cf.compute(key, tfdata(df), p)
            np.testing.assert_array_equal(full[:2], cf.compute(key, tfdata(df.iloc[:2]), p))


# ── 引擎端到端 ─────────────────────────────────────────────────────────────
def synth(days=6, seed=0, drop=0.05, start="2024-01-08"):
    """日盤 300 分鐘＋夜盤 840 分鐘、整數價、約 5% 分鐘沒有成交（缺列），契約 202401／202402 依到期日換。"""
    from tests.v2_synth import make_1m

    df = make_1m(days, start=start, seed=seed, night=True)
    rng = np.random.default_rng(seed + 100)
    df["close"] = 18000 + np.cumsum(rng.integers(-3, 4, len(df))).astype(float)
    df["open"] = df["close"]
    df["high"], df["low"] = df["close"] + 1, df["close"] - 1
    df["trades"] = rng.integers(1, 30, len(df))
    df["contract_month"] = np.where(pd.to_datetime(df["trading_day"]) <= pd.Timestamp("2024-01-17"), "202401", "202402")
    return df[rng.random(len(df)) > drop].reset_index(drop=True)


FEATS = [{"id": "f", "type": "feature", "key": "clock_return", "timeframe": "tx_1m", "params": {"lags": [0], "gap": "carry", "on_insufficient": "flag"}},
         {"id": "v", "type": "feature", "key": "clock_variance", "timeframe": "tx_1m",
          "params": {"windows": [5, 15], "gap": "carry", "on_insufficient": "flag"}},
         {"id": "t", "type": "feature", "key": "raw_trades", "timeframe": "tx_1m"}]


def graph(kind="variance", *, H=15, mode="raw", model="lstm", params=None, strategy="chronological", classes=2, **settings):
    if kind == "variance":
        lbl = {"outcome": "realized_variance", "labeling_rule": "identity", "params": {}}
        p = params or lstm_params(epochs=2, batch_size=256, output_transform="exp", loss="variance_s",
                                  early_stopping={"monitor": "val_variance_s", "patience": 0})
    else:
        lbl = {"outcome": "log_return", "labeling_rule": "fixed_threshold", "params": {"n_classes": classes}}
        p = params or lstm_params(epochs=2, batch_size=256)
    lbl["params"].update(horizon=H, horizon_unit="minutes", price_mode=mode)
    return {"mode": "v2", "start": "2024-01-09", "end": "2024-01-12", "settings": {"split_seed": 1, "val_ratio": 0.2, **settings},
            "nodes": [*FEATS, {"id": "label", "type": "label", "timeframe": "tx_1m", **lbl},
                      {"id": "m", "type": "model", "key": model, "inputs": ["f", "v", "t"], "label": "label", "window": 5,
                       "params": p, "split_strategy": strategy, **({"output_mode": "probability"} if kind != "variance" else {})}]}


def artifacts(g, res):
    return {n: {"architecture_key": next(x["key"] for x in g["nodes"] if x["id"] == n), "task_type": r["task_type"], "weights": r["weights"],
                "weights_last": r.get("weights_last"), "model_config": json.loads(json.dumps(r["model_config"])),
                "preprocessing_state": r["preprocessing_state"], "train_class_counts": r["train_stats"], "graph_spec_snapshot": g}
            for n, r in res.items()}


class SplitTests(unittest.TestCase):
    V = "2024-01-11T10:00"

    def test_t08_answer_must_be_available_before_V(self):
        g = graph("direction", H=2, validation_start=self.V, alignment={"delays": {"tx_1m": {"sec": 120, "status": "assumed"}}},
                  )
        validate_graph_spec(g)
        ctx = ev.Ctx(g, {"tx_1m": synth(drop=0)})
        f = ev.build_main_frame(ctx, phase=2, split_strategy="chronological", start=g["start"], end=g["end"])
        cl = ctx.clock_label("label")
        pos = np.searchsorted(ctx.tfs["tx_1m"].index.values, f.ts)
        V = np.datetime64(self.V)
        end, avail, t = cl.target_end[pos], cl.target_avail[pos], cl.origin_end[pos]
        late = end == np.datetime64("2024-01-11T09:59")   # 09:59 結束、10:01 可用
        good = avail == np.datetime64("2024-01-11T09:59")  # 09:59 已可用
        self.assertEqual((f.status[late][0], f.reason[late][0]), ("excluded", "boundary"))
        self.assertEqual(f.status[good][0], "train")
        tr, va = f.status == "train", f.status == "val"
        self.assertTrue((end[tr] < V).all() and (avail[tr] < V).all() and (t[tr] < V).all() and (t[va] >= V).all())
        self.assertEqual(t[va].min(), V)
        self.assertEqual(f.definition["validation_start"], "2024-01-11 10:00:00")
        # 正規化只擬合訓練樣本窗格：改掉 V 之後的成交筆數（極端值）不影響 min／max 與權重
        d2 = synth(drop=0)
        d2.loc[pd.to_datetime(d2["bar_end_ts"]) > pd.Timestamp("2024-01-11 09:59"), "trades"] = 10 ** 6
        a, *_ = ev.run_train_v2(g, {"tx_1m": synth(drop=0)}, phase=2)
        b, *_ = ev.run_train_v2(g, {"tx_1m": d2}, phase=2)
        self.assertEqual(a["m"]["preprocessing_state"], b["m"]["preprocessing_state"])
        self.assertEqual(a["m"]["weights_last"], b["m"]["weights_last"])

    def test_random_split_ignores_V(self):
        ctx = ev.Ctx(graph("direction", validation_start=self.V), {"tx_1m": synth()})
        ctx0 = ev.Ctx(graph("direction"), {"tx_1m": synth()})
        kw = dict(phase=1, split_strategy="random", start="2024-01-09", end="2024-01-12")
        self.assertEqual(ev.build_main_frame(ctx, **kw).hash, ev.build_main_frame(ctx0, **kw).hash)

    def test_unscorable_validation_origins_are_still_issued(self):
        g = graph("variance", mode="raw", validation_start=self.V)
        d = synth()
        d = d[d["bar_start_ts"] < pd.Timestamp(g["end"])].reset_index(drop=True)  # 正式載入只到期間結束
        res, _f, ex = ev.run_train_v2(g, {"tx_1m": d}, phase=2)
        e = ex["records"]["m"]
        cl, pts = e["rows"].clock, e["points"]
        acc = cl.accounting(pts)
        self.assertTrue(acc["variance"]["balanced"] and acc["direction"]["balanced"])
        self.assertGreater(acc["variance"]["unscorable"], 0)
        self.assertGreater(acc["variance"]["pending"], 0)
        elig = np.nonzero(cl.eligible & (cl.origin_end >= np.datetime64(self.V)) & np.isin(e["rows"].status, ("val", "excluded")))[0]
        self.assertEqual(sorted(pts.tolist()), elig.tolist())  # 發不發報只看發報前就知道的條件
        self.assertEqual(res["m"]["training_meta"]["n_val"], int((e["rows"].status[pts] == "val").sum()))


class EngineTests(unittest.TestCase):
    def test_t09_past_features_and_issued_forecasts_do_not_change(self):
        g = graph("variance", mode="carry")
        res, *_ = ev.run_train_v2(g, {"tx_1m": synth(drop=0)}, phase=2)
        art = artifacts(g, res)
        full = synth(drop=0)
        cut = pd.Timestamp("2024-01-15 10:00")
        end = pd.to_datetime(full["bar_end_ts"])
        changed = full.copy()
        changed.loc[end > cut, ["open", "high", "low", "close"]] += 50.0
        changed.loc[(end > cut) & (np.arange(len(full)) % 2 == 0), "close"] += 7
        short = full[end <= cut].reset_index(drop=True)
        outs = {}
        for k, d in {"full": full, "changed": changed, "short": short}.items():
            o = ev.run_infer_v2(g, art, {"tx_1m": d}, "2024-01-15", "2024-01-17")
            n = int((o["rows"].clock.origin_end[o["points"]] <= np.datetime64(cut)).sum())
            r = o["points"][:n]
            outs[k] = (o["rows"].ts[r], o["by_weights"]["best"]["pred"][:n], o["asm"].bases["main"][r], o["rows"].y[r],
                       frame_content_hash(d)["sha256"])
        for k in ("changed", "short"):
            np.testing.assert_array_equal(outs["full"][0], outs[k][0])
            np.testing.assert_array_equal(outs["full"][1], outs[k][1])
            np.testing.assert_array_equal(outs["full"][2], outs[k][2])
            self.assertNotEqual(outs["full"][4], outs[k][4])
        self.assertFalse(np.array_equal(outs["full"][3], outs["changed"][3], equal_nan=True))  # 真值可以變
        self.assertGreater(len(outs["full"][0]), 50)

    @staticmethod
    def families(base):
        rest = {k: v for k, v in base.items() if k != "lstm_layers"}
        return {"lstm": base, "gru": {**rest, "gru_layers": [{"units": 8, "dropout": 0.0}]},
                "cnn_lstm": {**rest, "conv_layers": [{"filters": 4, "kernel_size": 3}], "pool_size": 1, "lstm_layers": [{"units": 8, "dropout": 0.0}]},
                "transformer": {**rest, "transformer": {"d_model": 8, "n_heads": 2, "n_layers": 1, "ff_dim": 16, "dropout": 0.0}}}

    def test_direction_probability_all_families(self):
        d = synth(days=8)
        for k, p in {**self.families(lstm_params(epochs=1, batch_size=256)), "xgboost": xgb_params()}.items():
            with self.subTest(model=k):
                g = graph("direction", model=k, params=p, classes=3)
                validate_graph_spec(g)
                res, *_ = ev.run_train_v2(g, {"tx_1m": d}, phase=2)
                o = ev.run_infer_v2(g, artifacts(g, res), {"tx_1m": d}, "2024-01-15", "2024-01-17")
                s = fs.score_entry({"rows": o["rows"], "points": o["points"], "by_weights": o["by_weights"]}, g["nodes"][3], p)
                for w in ("best", "last"):
                    self.assertTrue(0 < s["by_weights"][w]["binary_brier"] < 1)

    def test_positive_output_all_sequence_models(self):
        base = lstm_params(epochs=2, batch_size=256, output_transform="exp", loss="variance_s",
                           early_stopping={"monitor": "val_variance_s", "patience": 0})
        ps = self.families(base)
        d = synth(days=8)
        for k, p in ps.items():
            for loss in ("variance_s", "mse"):
                with self.subTest(model=k, loss=loss):
                    g = graph("variance", model=k, params={**p, "loss": loss})
                    validate_graph_spec(g)
                    res, _f, ex = ev.run_train_v2(g, {"tx_1m": d}, phase=2)
                    r = res["m"]
                    e = ex["records"]["m"]
                    pred = e["by_weights"]["best"]["pred"]
                    self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
                    s = fs.score_entry(e, g["nodes"][3], p)["by_weights"]["best"]
                    # 訓練時逐輪回報的 S 與共用評分介面（原始單位）一致
                    self.assertAlmostEqual(s["variance_s"], r["final_metrics"]["val_variance_s"], delta=1e-5)
                    self.assertEqual(r["model_config"]["output"]["training_loss"], loss)
                    # 存下來的權重重新載入推論：同一批起點得到同樣的預報，全部為正
                    o = ev.run_infer_v2(g, artifacts(g, res), {"tx_1m": d}, "2024-01-11", "2024-01-16")
                    f = o["by_weights"]["best"]["pred"]
                    self.assertTrue(np.isfinite(f).all() and (f > 0).all())
                    at = {t: x for t, x in zip(o["rows"].ts[o["points"]], f)}
                    pairs = [(x, at[t]) for t, x in zip(e["rows"].ts[e["points"]], pred) if t in at]
                    self.assertGreater(len(pairs), 50)
                    np.testing.assert_allclose(*zip(*pairs), rtol=1e-4)

    def test_xgboost_variance_runs_and_scores_or_reports(self):
        g = graph("variance", model="xgboost", params=xgb_params())
        res, _f, ex = ev.run_train_v2(g, {"tx_1m": synth()}, phase=2)
        s = fs.score_entry(ex["records"]["m"], g["nodes"][3], {})["by_weights"]["best"]
        self.assertTrue(s["variance_s"] is not None or s["unavailable_reason"])

    def test_t10_row_mode_unchanged(self):
        """同一份資料多了 contract_month／trades 欄位，舊的按根數設定結果與框架雜湊不變。"""
        d = synth()
        g = graph("direction")
        g["nodes"] = [{"id": "f", "type": "feature", "key": "ohlcv", "timeframe": "tx_1m"},
                      {"id": "label", "type": "label", "timeframe": "tx_1m", "outcome": "log_return", "labeling_rule": "fixed_threshold",
                       "params": {"horizon": 15, "n_classes": 2}},
                      {"id": "m", "type": "model", "key": "xgboost", "inputs": ["f"], "label": "label", "window": 5,
                       "params": xgb_params(), "split_strategy": "chronological"}]
        a, fa, _ = ev.run_train_v2(g, {"tx_1m": d}, phase=2)
        b, fb, xb = ev.run_train_v2(g, {"tx_1m": d.drop(columns=["contract_month", "trades"])}, phase=2)
        self.assertEqual((fa.hash, a["m"]["weights"]), (fb.hash, b["m"]["weights"]))
        T = al.TfData("tx_1m", d)
        rows = xb["records"]["m"]["rows"]
        self.assertIsNone(rows.clock)
        np.testing.assert_array_equal(rows.target_ts[:100], T.index.values[15:115])  # 仍是往後數 15 根


class ReplayTests(unittest.TestCase):
    def ev(self, t, f, y, avail, **k):
        return {"t": f"2024-01-10 {t}", "issue_ts": f"2024-01-10 {t}", "answer_available_ts": f"2024-01-10 {avail}", "f": f, "y": y,
                "target": "realized_variance", "horizon": 2, "horizon_unit": "minutes", "price_mode": "raw", "forecast_version": "v", "contract": "202401", **k}

    def test_t12(self):
        a, b = self.ev("09:00", 10.0, 10.0, "09:02"), self.ev("09:01", 10.0, 90.0, "09:05")
        c, d = self.ev("09:04", 20.0, None, "09:06"), self.ev("09:06", 20.0, None, "09:08")
        none = rp.replay([a, b, c, d], "none")["rows"]
        self.assertEqual([r["corrected"] for r in none], [10.0, 10.0, 20.0, 20.0])
        out = rp.replay([a, b, c, d], "multiplier")["rows"]
        self.assertEqual([r["multiplier"] for r in out], [1.0, 1.0, 1.0, 5.0])  # 1 與 9 → 5；第二筆晚完成時先用 1
        self.assertEqual((out[3]["corrected"], out[3]["n_history"], out[3]["original"]), (100.0, 2, 20.0))
        again = rp.replay([a, b, c, d, dict(b)], "multiplier")
        self.assertEqual((again["rows"], again["n_duplicates_ignored"]), (out, 1))
        late = rp.replay([a, b, c, d], "multiplier", update_delay_sec=120)["rows"]
        self.assertEqual([r["multiplier"] for r in late], [1.0, 1.0, 1.0, 1.0])  # 09:05＋2 分鐘才完成
        same = rp.replay([a, self.ev("09:02", 10.0, None, "09:04")], "multiplier")["rows"]
        self.assertEqual(same[1]["n_history"], 0)  # 同一刻完成不算「發報前已完成」

    def test_groups_and_zero_mean(self):
        a = self.ev("09:00", 10.0, 0.0, "09:02")
        b = self.ev("09:05", 10.0, 5.0, "09:07")
        o = self.ev("09:05", 10.0, 5.0, "09:07", price_mode="carry")
        r = {x["price_mode"]: x for x in rp.replay([a, b, o], "multiplier", multiplier_floor=0.01)["rows"] if x["t"].endswith("09:05:00")}
        self.assertEqual((r["raw"]["multiplier"], r["raw"]["floored"], r["carry"]["multiplier"]), (0.01, True, 1.0))


class RepresentationTests(unittest.TestCase):
    def test_t13(self):
        from training import representation as rep

        d = synth(days=9)
        for g, how in ((graph("variance", mode="carry"), "variance_s"),
                       (graph("variance", mode="carry", params=lstm_params(epochs=2, batch_size=256, target_scaling="standardize")), "mse"),
                       (graph("direction", mode="carry"), None)):
            with self.subTest(how=how):
                res, *_ = ev.run_train_v2(g, {"tx_1m": d}, phase=2)
                art = artifacts(g, res)
                before = (bytes(art["m"]["weights"]), json.dumps(art["m"]["preprocessing_state"], sort_keys=True))
                R = rep.extract_from_graph(g, art, {"tx_1m": d}, "2024-01-12", "2024-01-19")
                self.assertGreater(len(R["z"]), 100)
                self.assertLessEqual(R["check"]["max_abs_error"], R["check"]["tolerance"])
                self.assertEqual(R["z"].shape[1], R["W"].shape[1])
                if how is None:
                    continue
                fit = rep.refit_linear(R, fit_start="2024-01-12", fit_end="2024-01-16T08:45", eval_start="2024-01-16T08:45", loss=how)
                self.assertEqual((bytes(art["m"]["weights"]), json.dumps(art["m"]["preprocessing_state"], sort_keys=True)), before)
                self.assertEqual(fit["coordinate_id"], R["coordinate_id"])
                self.assertLessEqual(fit["loss_after"], fit["loss_before"] + 1e-9)
                self.assertLess(fit["max_answer_available"], "2024-01-16T08:45")
                p = rep.apply_linear(fit, R)
                self.assertEqual(p.shape, (len(R["z"]),))
                if how == "variance_s":
                    self.assertTrue((p > 0).all())
                other = {**R, "coordinate_id": "x"}
                with self.assertRaises(ValueError):
                    rep.apply_linear(fit, other)
                with self.assertRaises(ValueError):
                    rep.refit_linear(R, fit_start="2024-01-10", fit_end="2024-01-16", eval_start="2024-01-16", loss=how)


    def test_extract_works_in_a_fresh_process(self):
        import subprocess

        code = ("from training import representation as r\n"
                "try:\n    r.extract({'architecture_key': 'xgboost'}, [])\n"
                "except ValueError as e:\n    print('ok')\n")
        p = subprocess.run([sys.executable, "-c", code], cwd=BACKEND_DIR, capture_output=True, text=True)
        self.assertEqual(p.stdout.strip(), "ok", p.stderr[-500:])


class ValidationTests(unittest.TestCase):
    def bad(self, g, text):
        with self.assertRaises(GraphValidationError) as cm:
            validate_graph_spec(g)
        self.assertIn(text, str(cm.exception))

    def test_rejections(self):
        validate_graph_spec(graph("variance"))
        validate_graph_spec(graph("direction", classes=3))
        g = graph("direction")
        g["nodes"][3]["params"]["horizon_unit"] = "bars"
        self.bad(g, "horizon_unit")
        g = graph("variance")
        g["nodes"][3]["params"].pop("horizon_unit")
        g["nodes"][3]["params"].pop("price_mode")
        self.bad(g, "realized_variance")
        g = graph("direction")
        g["nodes"][3]["timeframe"] = "tx_5m"
        self.bad(g, "一分 K")
        self.bad(graph("direction", validation_start="2025-01-01"), "validation_start")
        self.bad(graph("variance", clock={"known_loss": [["2024-01-02", "2024-01-01"]]}), "known_loss")
        self.bad(graph("variance", scoring={"variance_floor": 0}), "variance_floor")
        self.bad(graph("variance", params=lstm_params(output_transform="exp", target_scaling="standardize")), "target_scaling")
        self.bad(graph("variance", params=lstm_params(loss="variance_s")), "loss")
        g = graph("variance")
        g["nodes"][3].update(outcome="log_return")
        self.bad(g, "不帶負號")
        g = graph("direction")
        g["nodes"][3]["params"]["gaps"] = "ignore"
        self.bad(g, "gaps")
        g = graph("direction")
        g.pop("mode"), g.pop("settings")
        self.bad(g, "mode=v2")


class WorkerAndApiTests(unittest.TestCase):
    """worker → 逐筆結果 → 介面：各取回一筆方向與一筆變異數預報（資料庫以記憶體替身取代）。"""

    def run_job(self, g, phase=2):
        from tests.test_worker_v2 import Env
        import services.quotes as q
        from training import worker_v2
        from training.v2_records import COLUMNS

        env = Env(self)
        d = synth()

        async def fetch(symbol, timeframe, start, end, **kw):
            env.calls["fetch"].append((timeframe, kw))
            s = pd.to_datetime(d["bar_start_ts"])
            out = d[s < pd.Timestamp(end)].reset_index(drop=True)
            out.attrs["read_report"] = {"table": "synthetic", "rule_versions": {"synth-1": len(out)}, "start": str(start), "end": str(end)}
            return out
        q.fetch_ohlcv_dataframe = fetch
        jid = "00000000-0000-0000-0000-00000000000a"
        asyncio.run(worker_v2.run_train_job(jid, g, phase))
        recs = []
        for i, r in enumerate(env.calls["records"]):
            x = dict(zip(COLUMNS, r))
            for k in ("proba", "branches"):
                x[k] = json.loads(x[k]) if x[k] else None
            recs.append({**x, "id": i + 1})
        return jid, env, recs

    def api(self, env, recs):
        from routers import model_experiments as mx

        async def get_job(j):
            return {"job_id": j, "result": env.calls["done"], "status": "done"}

        async def list_records(j, node, dataset, weights, cursor, limit):
            return [r for r in recs if (weights is None or r["weights"] == weights) and (dataset is None or r["dataset"] == dataset)
                    and (cursor is None or r["id"] > cursor)][:limit]
        for mod, n, fn in ((mx.job_store, "get_job", get_job), (mx.es, "list_records", list_records)):
            orig = getattr(mod, n)
            setattr(mod, n, fn)
            self.addCleanup(setattr, mod, n, orig)
        return mx

    def test_direction_and_variance_forecasts_readable(self):
        for kind, classes in (("direction", 2), ("direction", 3), ("variance", 2)):
            with self.subTest(kind=kind, classes=classes):
                g = graph(kind, classes=classes, validation_start="2024-01-11T08:46")
                jid, env, recs = self.run_job(g)
                self.assertEqual(env.calls["fetch"][0][1]["extra_columns"], ("contract_month", "trades"))
                self.assertIn("content_hash", env.calls["reports"][-1])
                mx = self.api(env, recs)
                for w in ("best", "last"):
                    out = asyncio.run(mx.job_forecasts(jid, weights=w))
                    row = next(r for r in out["rows"] if r["status"] == "scored")
                    self.assertEqual((row["product"], row["horizon"], row["horizon_unit"], row["price_mode"]), ("TX", 15, "minutes", "raw"))
                    self.assertEqual(pd.Timestamp(row["T"]) - pd.Timestamp(row["t"]), pd.Timedelta(minutes=15))
                    for k in ("contract", "trading_day", "session", "issue_ts", "answer_available_ts", "forecast_version", "data_sha256"):
                        self.assertTrue(row[k], k)
                    self.assertIn(f":{w}:", row["forecast_version"])
                    keys = ("brier", "log_loss") if kind == "direction" else ("variance_s",)
                    scored = [r for r in out["rows"] if r["status"] == "scored"]
                    s = out["spec"]["scores"]["by_weights"][w]
                    for k, agg in zip(keys, fs.METRICS[kind]):
                        self.assertAlmostEqual(np.mean([r["score"][k] for r in scored]), s[agg], places=10)
                    acc = out["spec"]["accounting"]
                    self.assertEqual(acc["issued"], sum(r["status"] != "not_forecast" for r in out["rows"]))
                    self.assertEqual(acc[kind]["scorable"], len(scored))
                best = next(e for e in env.calls["done"]["m"]["evaluations"] if e["point"]["kind"] == "best")
                self.assertIn(fs.METRICS[kind][0], best["metrics"])
                if kind == "variance":
                    r = asyncio.run(mx.job_replay(jid, mode="multiplier"))
                    self.assertEqual(r["n_rows"], acc["issued"])
                    n = asyncio.run(mx.job_replay(jid, mode="none"))
                    self.assertEqual([x["original"] for x in n["rows"]], [x["corrected"] for x in n["rows"]])
                else:
                    from fastapi import HTTPException
                    with self.assertRaises(HTTPException):
                        asyncio.run(mx.job_replay(jid))


if __name__ == "__main__":
    unittest.main()
