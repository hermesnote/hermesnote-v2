# 2026-11-21 新目標、特徵、指標、上游機率保存、三種序列模型（本機完成，尚未部署）

## 來源
Dot 的評估請求（首次越界、區間高低點、價格位置／K 棒形態、越界機率串接、CNN-LSTM／GRU／Transformer）。CC 回覆評估並提出 7 個問題；依 Hermes 的原則「能做的先做、先升一版、有缺再補」，研究端尚未回覆的部分先用下列預設實作，Dot 回覆後再調整。

## 預設值（待 Dot 確認）
| 問題 | 本版預設 |
|---|---|
| 上下界來源 | `params.bounds`：上下界各為一個 TA-Lib 指標的某個輸出（例 BBANDS 上下軌）；標籤與 `price_position` 特徵共用同格式 |
| 9 類順序 | 0～H-1＝上穿第 1～H 根、H～2H-1＝下穿第 1～H 根、2H＝未越界；名稱 `up_k`／`down_k`／`none` 寫進 output_specs.classes |
| 缺格／跨時段 | 新目標預設 `gaps=exclude`、`cross_session=false`（日線預設 true）；不連續＝前一根 bar_end_ts ≠ 下一根 bar_start_ts；排除原因 `label_gap` |
| 最高／最低單位 | 相對 T 收盤的點數，範圍 T+1～T+H |
| 有加／沒加機率的樣本 | 未處理（沿用各自的框架與排除）；配對比較本來就只比共同時間點 |
| 多分類 Brier | 各類加總（Brier 1950）；二元用 mean((p₁−y)²)；log_loss labels 固定全部類別 |
| CNN-LSTM | stride 1、padding same、activation 預設 relu；MaxPool 步長＝pool_size |

## 改動
- `training/registry/bounds.py`（新）：上下界設定驗證與計算。
- `training/registry/outcomes.py`：`first_crossing`、`future_high_offset`、`future_low_offset`；meta `gap_check`、`v2_only`、`OUTCOME_CLASSES`。
- `training/registry/labeling_rules.py`：`class_index`；類別型目標與規則的組合檢查。
- `training/graph_refs.py`：`_outcome_issues`（v2 限定、bounds、n_classes＝2H+1、gaps／cross_session 型別）。
- `training/engine_v2.py`：`label_gaps()`、`Ctx.label_gap`／`gap_mask()`；框架建立傳 `gap`；上游 `save_oof` 保存；`run_train_v2` extras 多 `upstream_oof`。
- `training/frame.py`：`label_gap` 原因；`build_frame`／`derive_frame` 多 `gap` 參數（None 時與原本完全相同）。
- `training/output_specs.py`：分類輸出加 `classes`（類別型目標）。
- `training/registry/features.py`：`candle_parts`、`price_position`；`warmup.py` 對應記憶類型。
- `training/evaluation.py`、`registry/metrics.py`：`brier`、`log_loss`（加入 CLASSIFICATION_EVAL）。
- `training/cascade.py`：`upstream_policy.save_oof`；`v2_records.upstream_oof_rows`；`worker_v2.py` 寫入 `dataset=upstream_oof`、`result[上游].n_upstream_oof_records`。不需要 DB 遷移（dataset 欄位是 TEXT）。
- `training/registry/seq_models.py`（新）：`gru`、`cnn_lstm`、`transformer`，共用 `lstm.train_lstm`（新增 `_builder`／`_arch`／`_summary` 參數，LSTM 不傳，行為與權重格式不變）；`v2_inputs.ENCODERS`、`optimizers.adam` 相容清單加入三個家族。
- 文件：`docs/agent-api/training/api.md` 新增「新目標、特徵、模型（2026-11-21）」、版本表增補列、已知限制更新。

## 測試
- `tests/test_targets_models.py`（原名 test_targets_models_20261121.py）12 項：首次越界對照逐筆參考迴圈、碰線算區間內；高低點；拿掉一根 K 棒後前 H 根為 label_gap、跨日預設 label_gap、cross_session／ignore；既有目標無 label_gap；驗證規則；兩個特徵與暖機；Brier／Log loss 手算；9 類 XGBoost 上游＋save_oof＋LSTM 下游（類別名稱、9 欄機率、折次、評估含 brier／log_loss）；三種模型分類與回歸訓練後重新載入推論與訓練當下預測一致、多分支、d_model 驗證；LSTM 產物不含 arch。
- 全部 324 項測試通過（skipped 15，需本機測試庫）；`contract_harness compare`（m1 基準）ALL MATCH。
- 過程中抓到自己的錯：框架缺格區塊一開始插錯位置，把切分程式吞進 if 裡（gap=None 時全部樣本變 excluded），測試抓到後已修正。
- 未測：上游 OOF 寫入真的 DB（欄位數與既有逐筆寫入相同，走同一個 COPY）；真實資料全期間的筆數與記憶體。

## 未做
- 網站舊版模型畫布未加入新目標／模型（用實驗頁 JSON 或 API）。
- 部署：需 Hermes 同意。

## 第二輪：依 Dot 規格收斂（同日）
| Dot 項目 | 改動 |
|---|---|
| 1 上下界 | 首版 BBANDS(20, SMA, ±2σ) 收盤（格式不變，文件給範例）；新增 `label_start_outside`：T 收盤在界外排除；越線維持嚴格 |
| 2 類別順序 | 不變；測試驗證 `output_specs.default.classes` 與 9 欄機率、逐筆 `proba` 欄序 |
| 3 缺格／跨盤 | `label_exclusions()` 取代 `label_gaps()`：`label_gap`（同時段內首尾不相接、K 棒長度≠週期、起點不在時間格上）、`label_cross_session`（新）、尾端仍是 `label_unavailable`／`label_unmatured`；日線例外；框架參數 `gap`→`label_reasons` |
| 4 高低點 | 改百分比 `100×(極值/Close[T]−1)`，unit=percent |
| 5 有／無機率 | 分支 `role: "mask"`：只套用可用性不輸入模型；`training_meta.sample_sets`（train／val 筆數＋ID 雜湊）、Phase 3 `holdout.sample_set`；OOF 逐筆 `upstream` 多 `train_end`、`train_max_label_end` |
| 6 Brier／Log loss | 算法不變；文件補尺度差異、零機率（列和正規化＋sklearn 1.9 截到 [eps,1−eps]）、驗證缺類、訓練折缺類 |
| 7 CNN-LSTM | 測試確認 window 60 → LSTM 20 步、padding same、摘要寬 64 |
| 8 GRU／Transformer | Dot 配置可直接送；差異：`shared` Dense 為必填（不能直接接輸出層），共同欄位必填 |

真實資料（quotes 唯讀，2024-01～06，first_crossing H=4、BBANDS 20）：tx_1m 132,771 點，排除 start_outside 15,378、gap 1,742、cross_session 932、unavailable 4；tx_15m 8,890 點（start_outside 1,108、cross_session 932）；tx_60m 2,344 點（cross_session 932、start_outside 133）。cross_session 932＝233 個時段×每段最後 4 根，符合預期；未越界類別約佔 60～65%。

測試：本檔 16 項（新增：跨時段與缺格與尾端分開、K 棒長度錯誤＝label_gap、起點在界外、有／無機率 train／val／holdout 樣本雜湊相同且輸入少 9 欄、不加遮罩時樣本較多、Dot 三種模型配置訓練、CNN-LSTM 20 步）；全部 328 項通過（skipped 15）；harness ALL MATCH。

## 版本管理整理（同日，Hermes 指示）
- `backup/`（Hermes 建立）：`backup/index.md`＋`backup/20261121/`＝部署前 NAS 線上版中今天改過的 20 個檔與舊 `deploy.ps1`（從 NAS 唯讀複製）。退版方式見 `backup/index.md`。
- `deploy.ps1`：robocopy backend 時排除 `backend\tests`（只在本機執行；完整路徑排除）。下次部署時 NAS 上既有的 tests 會被同步移除。
- 根目錄 `.gitignore`：`tmp/`、`output/`。
- 測試檔改名 `test_targets_models.py`。
- 一次 commit 全部未提交的變更（含 11-16 M2～M7、11-18 OOM 修正、今天）並 push；`backend/tmp_ind_full.json` 不收。

## 部署（2026-11-21 14:35，Hermes 同意）
- 部署前：pending／running 0 筆（done 145）；版本＝commit `618f43c`（已 push）；退版＝`backup/20261121/`（見 `backup/index.md`）。
- `deploy.ps1` 完成，backend／training 重建。容器內 `engine_v2.py`、`seq_models.py`、`frame.py` md5 與本機相同。
- 輕量檢查：architectures 清單含 gru／cnn_lstm／transformer；outcomes 含三個新目標；`job-summaries` 200；`POST /train` 不帶憑證 401；worker 取得鎖、等待 30 秒、回收 0 筆、開始輪詢。
- 已知：robocopy 的 `/XD` 排除的資料夾不會被 `/MIR` 刪除，NAS 上仍留著舊的 `backend/tests`（不再更新，不影響訓練容器）。
- 未做：MCP 小資料驗收（交由 MCP 端執行）。

- 部署後（Hermes 同意）：透過 SMB 刪除 NAS 上舊的 `backend/tests`（26 個舊測試檔，皆在 Git 內）。後端容器映像內仍有一份舊副本，下次部署重建時自然消失。

## job.result 漏 v2（MCP 回報，同日，未部署）
- 原因：`training/worker.py` 的 `_SUMMARY_KEYS` 白名單沒有 `v2`，`engine_v2` 產生的 `res["v2"]` 經 `_summarize` 後被丟掉。
- 修正：白名單加 `v2`；`res["v2"]` 多 `model_input_format`（`input_layout`／`legacy_single_branch`）與 `mask_branches`。模型、權重、訓練流程不變（harness ALL MATCH）。
- 舊任務：`GET /api/model/jobs/{id}` 回應時用 `services/model_artifacts.backfill_v2` 從同任務 `model_artifacts`（model_config／preprocessing_state／graph_spec_snapshot／warmup_policy／history_requirements／fingerprint）唯讀推回，標 `backfilled`／`source`／`unknown`；不寫 DB、不重訓。
- 測試：`V2SummaryTests` 4 項（API 回應補回、摘要保留、A 14 欄 cols [0,5]/[5,14]、B 5 欄單分支相容、產物推回與原值相同、來源矛盾時維持未知）；全部 332 項通過（skipped 15）。另以 MCP 指定的 A／B Phase 1 任務唯讀驗證：A dn 14 欄（u＝[5,14]，來源 model_config.input_layout）、B dn 5 欄（legacy_single_branch，來源 n_features＋graph_spec_snapshot）。
- 部署（Hermes 同意，commit `92673fd`）：部署前 pending／running 0 筆；backend／training 重建，容器內 4 個改動檔 md5 與本機相同。線上 `GET /api/model/jobs/{id}`：A dn 14 欄（u＝[5,14]）、B dn 5 欄 legacy_single_branch、mask_branches＝["u"]，皆 backfilled；`job-summaries` 200；worker 取得鎖。退版＝`git checkout 24ab98e -- <改動檔>` 後重新部署。
- 同次刪除 `backend/tmp_ind_full.json`（Hermes 同意；本機刪除，NAS 由部署同步移除）。
- MCP 唯讀驗收通過（同日）：A dn 14 欄、B dn 5 欄 legacy_single_branch＋mask_branches＝["u"]、兩組 up 5 欄，source／unknown 正確；移除新增的 v2 後原有結果欄位雜湊與部署前一致。未重訓、未改既有結果。

## Phase 3 holdout.n_unmatured 混算（MCP 回報，同日，未部署）
- 原因：`v2_records.evaluate_entry` 以「未納入評估」計 `n_unmatured`；11-21 新增 label_gap／cross_session／start_outside 後被一起算進去。實例（唯讀）：高點 97f106eb、低點 11efbc24 摘要 65＝gap 40＋cross_session 20＋unmatured 5，納入 2,507 筆，評分本身正確。
- 修正（Hermes 同意：n_unmatured 只算未成熟）：新增 `n_excluded`、`excluded_reasons`；說明文字依原因列出；`model_evaluations.n_excluded` 改用 `n_excluded`＋`n_skipped`（數值不變）；舊路徑 Phase 3 同步補欄；後台實驗頁 Holdout 行顯示分項。
- 舊任務：`GET /jobs/{id}` 對 Phase 3 依逐筆 exclusion_reason 唯讀補正並標 `backfilled`；總數不符維持原值。兩筆實例唯讀試算：n_unmatured 5、n_excluded 65。
- 測試：`HoldoutCountTests` 2 項；全部 334 項通過（skipped 15）；harness ALL MATCH；前端 tsc 通過。
- 部署（Hermes 同意，commit `94b8ae1`）：部署前 pending／running 0 筆；容器內改動檔 md5 與本機相同；線上 GET /jobs/{id}：97f106eb、11efbc24 皆 n_unmatured 5、n_excluded 65、分項 gap 40／cross_session 20／unmatured 5（backfilled）；job-summaries 200。
- MCP 唯讀驗收通過（同日）：兩筆 best／last 共 10,288 筆逐筆紀錄，計數、分項、backfilled、說明文字、指標皆正確；/evaluations 舊值保留 65，依約以 GET /jobs/{id} 判讀。

## 2026-11-25：H5 極值根序、H1 缺格選配（Dot 規格，未部署）
- 新目標 `future_high_bar`／`future_low_bar`（`training/registry/outcomes.py`）：T+1～T+H 各根 High 最大／Low 最小所在根序，不含 T、並列取最早；`class_index`、`n_classes`＝H，classes＝bar_1～bar_H，`y_true` 0～H−1；gap_check、v2_only，缺格／跨時段／尾端未成熟沿用既有規則；`target_available_ts`＝T+H 收完。
- H1：既有 `simple_return` 在 v2 圖帶 `params.gaps:"exclude"` 即做缺格／跨時段排除，引擎不改；不帶時行為不變。`graph_refs._outcome_issues` 新增：非 v2 圖帶 `params.gaps`／`cross_session` 回 400（以前默默忽略）。
- 測試：`ExtremeBarTests` 5 項（驗收例高點第 2 根／低點第 4 根、對照參考、中途缺棒 5 筆 label_gap 不補根、跨時段、尾端、成熟時間＝T+H、送出檢查、訓練與 classes）、`SimpleReturnGapTests` 4 項（持平＝0、缺格／跨時段／尾端、未帶 gaps 時 y 與排除不變且帶 gaps 框架雜湊不同、非 v2 拒絕）；全部 343 項通過（skipped 15）；harness ALL MATCH。
- 正式框架唯讀核對（load_v2＋build_main_frame，quotes 只 SELECT，不寫 DB）2024-03 tx_1m 24,137 點：H1 gaps=exclude → label_gap 88、label_cross_session 42、label_unavailable 1（粗篩 130 筆＝這 130 筆）；未帶 gaps 只有 label_unavailable 1；持平且納入 3,498 筆 y 全為 0。H5 high_bar／low_bar 與現行 future_high_offset 排除相同：gap 400、cross_session 210、unavailable 5；類別分布 high bar_1～5＝8325／3543／3199／3337／5118、low＝8958／3583／3113／3194／4674。
- 部署（Dot 經 Hermes 轉達同意，commit `e4f56fd`，2026-11-25 01:56～01:59）：部署前 pending／running 0 筆；backend／training 重建，容器內 outcomes.py、graph_refs.py md5 與本機相同；worker 取得鎖。正式 `GET /registry/outcomes` 含 future_high_bar／future_low_bar（unit class、gap_check、v2_only）；labeling_rules、job-summaries 200。容器內送出檢查：舊格式／v2 simple_return 通過、v2 帶 gaps 通過、非 v2 帶 gaps 400、非 v2 future_high_bar 400、n_classes≠H 400；驗收例 high 1、low 3。未送訓、未重算歷史結果。退版＝`git checkout <前一版> -- <改動檔>` 後重新部署。
- 文件更正（MCP 回報，同日）：`POST /train` 的 TrainRequest 只有 start／end／nodes／phase／parent_job_id，根層 `mode`／`settings` 被忽略、圖當舊格式驗證——api.md 原寫「直接送 v2 圖」不成立，改為新建 v2 任務只走實驗層；補「建立實驗 → 建立組別 → run」最小範例（settings.label 注入 id＝label、最終模型 label＝"label"、output_mode=probability）與各欄位何時可見。程式未改、未部署。
