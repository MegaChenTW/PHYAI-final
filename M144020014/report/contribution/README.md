# 個人成果包｜合併團隊報告用

這是 M144020014 的 Cup Stacking 研究成果，依作業 §6.4 的報告七節整理，方便四人合併成一份 15 頁的英文報告。內容已先精簡，詳細內容另見長版草稿 [../report_draft.md](../report_draft.md)。

更新時間為 2026-12-21 21:30（台北）。所有預定實驗都已完成，最終模型為 **V5-150（第 168,510 步），45/50**。

## 檔案

| 檔案 | 內容 | 合併時怎麼用 |
|---|---|---|
| [CONTRIBUTION.md](CONTRIBUTION.md) | 英文，依報告七節排列。每節分「可直接貼的重點句」、證據、延伸閱讀；資料演進以「問題 → 修改 → 結果」呈現 | 合併時挑段落貼入報告 |
| [CONTRIBUTION_zh.md](CONTRIBUTION_zh.md) | 中文易讀版，依八輪迭代說明每輪的問題、修改、資料量、訓練與結果 | 給隊友快速了解，或準備簡報 |
| [experiments.csv](experiments.csv) | 每一輪配對評估一列，含 seed、N、成功數、Wilson 區間、配對四格、McNemar p、結論、原始檔路徑 | 隊友依同樣欄位加列，就能合成一張總表 |
| [datasets.csv](datasets.csv) | 每個資料集一列，含收集方法、seed、嘗試數、保存數、幀數、覆蓋格數、用途 | §2 要求的「各方法集數比例」直接加總 |
| [figures/](figures/) | 精選圖，見下表 | 直接放進報告 |

## 一句話摘要

先前四種調整均未通過替換門檻。示範從 50 集增加到 150 集後，成功率從 25/50 提高到 **45/50（+40 個百分點，p = 3.6×10⁻⁵）**。在訓練次數相同的條件下，150 集也勝過 50 集的 T15（45 vs 34，p = 0.027），此為探索比較。主比較同時增加資料與更新次數，T15 又曾跨機續訓，無法單獨估計資料量的效果。

## 精選圖

| 圖 | 對應報告章節 | 說明 |
|---|---|---|
| `paired_evaluations.png` | §4 結果（建議當主圖） | 所有配對評估的成功率、95% 區間和 p 值。由 `experiments.csv` 產生 |
| `fig_dataset_example.png` | §1、§2 | 策略看到的前視、腕部畫面，以及狀態和動作曲線 |
| `fig_dataset_viewer.png` | §2（作業要求用官方工具視覺化） | `lerobot-dataset-viz` 的畫面 |
| `fig_coverage_iterations.png` | §4.1 | 四個資料集的覆蓋從 4/9、1/9 改善到 9/9、9/9 |
| `fig_coverage_p6_150_blue.png`、`_pink.png` | §4.1 | P6 150 集的覆蓋 |
| `fig_carry_overshoot.png` | §2 或附錄 | V5 與 V7.8-C2 的搬運越過量比較 |
| `fig_loss_p6.png` | §3、§4.2 | V5、T15、V5-150 的 loss 曲線：loss 幾乎相同，成功卻是 25、34、45 |
| `fig_loss_p4.png` | §3、§4.2 | V3、V5、V7.8-C2 的 loss 曲線 |
| `fig_rollout_failure_modes.png` | §4.2 | 成功、對準後懸停、沒抓到三種典型結果 |
| `fig_rollout_p6_*.png` | §4.2 | 同一場景（第 0 場）V5-150 成功與 V5 失敗；V5-150 的失敗例；T15 成功。都是前視加腕部合圖 |

## 作業 §6.4 必填項目對照

| 項目 | 狀態 | 位置或缺口 |
|---|---|---|
| 1 任務說明 | ✅ | CONTRIBUTION §1 |
| 2 收集總集數與各方法比例 | ✅ | 407 集：課程 SM 9.8%、自製 SM 90.2%、遙操作 0% |
| 2 用官方工具視覺化 | ✅ | `fig_dataset_viewer.png` |
| 3 模型架構與超參數 | ✅ | CONTRIBUTION §3 |
| 4 泛化軸、spec 要求與理由 | ✅ | 物件位置，3×3，每格至少 2 |
| 4 verify 結果（哪些滿足、哪些沒有） | ✅ | §4.1 表 |
| 4 覆蓋圖 | ✅ | 兩組覆蓋圖 |
| 4 覆蓋內外成功率 | ⚠️ | 所有正式場景都在覆蓋內，覆蓋外是 N/A，須在報告說明 |
| 4 資料是否足夠與下一輪改變 | ✅ | §4.1 最後一段 |
| 4 loss 曲線 | ✅ | `fig_loss_p6.png`、`fig_loss_p4.png` |
| 4 N 次 rollout 成功率與成功條件 | ✅ | §4.2 表 |
| 4 rollout 截圖 | ✅ | 五張 |
| 5 討論 | ✅ | §5 |
| 6 分工與百分比 | ⚠️ | 已列出我負責的部分，百分比要全隊決定 |
| 7 HF 資料集、最佳權重、GitHub 連結 | ❌ | HF 都還沒上傳；GitHub 要決定用哪個 repo |

## 跨成員合併須知

1. **不同 seed 的成功率不能直接比較。** 同一份 V5 權重換 seed 就有 18–25/50 的差異。
2. **共同設定**：官方評估檔 SHA-256 `5e9afa82…`、20 秒、單環境、ACT chunk 100、h100、TE 關。合併總表時請隊友一併填這幾欄。若設定不同（例如 TE 開），要另外註明。
3. **「成功」只指官方判定**。我們的提起、對準、失準等是團隊自訂的診斷指標，不是官方成功條件。
4. **跨組補充實驗（seed 42）**。V5-150 第 168,510 步成功 39/50（78%），tera0406 的 widepos 為 47/50（94%），widepos-aug 為 49/50（98%）。兩組各 50/50 場的杯位、燈光及指令逐場一致。以 V5-150 減對手計算，差值依序為 −16、−20 個百分點，雙側精確 McNemar p 為 0.0215、0.0063，兩項 Bonferroni 校正後為 0.0430、0.0127。此為單一 seed 的跨機探索比較。P6 正式選模依 seed 20261230 的 V5-150 45/50 對 V5 25/50，採用 V5-150。 [逐場對照](../../records/seed42-tera/episodes.csv)

## 待補

- HF 上傳 `cup_v5_p6_150` 與 V5-150 權重，並記下 commit hash。
- 分工百分比由全隊決定。

## 重新產生

在本資料夾內執行：

- `python3 tools/build_tables.py` 產生 `experiments.csv`。它會從配對四格重算 Wilson 區間和精確 McNemar p，並檢查四格加總等於成功數。新增評估時在腳本的 rows 加一列。
- `../../physical-ai26-course-project/.venv/bin/python tools/paired_figure.py` 由 `experiments.csv` 重畫 `figures/paired_evaluations.png`（需要 matplotlib）。
- 同一個 Python 執行 `tools/p6_loss_figure.py`，重畫 `figures/fig_loss_p6.png`。
