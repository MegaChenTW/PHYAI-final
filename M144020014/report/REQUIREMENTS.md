# 作業核對與交付清單｜2026-12-21

**[P6 正式結果](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/p6/eval-v150/README.md)｜2026-12-21 完成。個人模型採用 V5-150 `168510`。** 同一批 50 個場景（seed 20261230），V5 25/50、T15 34/50、V5-150 **45/50（90%）**。主要比較比 V5 高 40 個百分點，雙側精確 McNemar p = 0.000036，通過預設替換門檻。

沿用 V5 狀態機，原 50 集加上新增 100 集，共 135,258 幀。訓練至 169,075 步，依[事前計畫](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/P6_EVAL_PLAN.md)只評估第 168,510 步的 V5-150。同更新數下比 T15 高 22 個百分點（探索性 p = 0.027）。主要比較同時增加示範與更新次數，無法單獨估計資料量的效果。

[英文草稿](report_draft.md) §4.8 與[個人成果包](contribution/README.md)已收錄 P6。團隊選模、姓名與比例、HF 版本、英文 PDF 與簡報仍待確認。

## Entry Level 研究要求

| 依據 | 本組執行與驗收 | 目前證據或缺口 |
|---|---|---|
| §2.1、3.3、6.1 | 指定 Cup Stacking，至少一個泛化軸，說明門檻、診斷失敗、改進及前後比較。樣本數與門檻自行論證。 | 位置直接影響抓放。每杯 20 cm 正方形切 3×3，可區分中心、邊、角。每格至少兩筆要求重複觀察，50 集下平均約 5.6 筆。格寬約 67 mm，不能證明達 20 mm 精度。 |
| §5.3、5.4 | 只改示範端，課程 recorder 使用 `--use_lerobot_recorder`，重置跳過 5 步，60 Hz、LeRobot v3。檢視首末、雙 RGB 640×480、state 9、action 8、幀數及特徵。 | 報告圖 1–2 已有 V5。A3 另留檢視器證據。杯位和照明只供示範與診斷。 |
| §5.5、5.8 | 每組獨立 ingest、verify、compare。保留規格、覆蓋圖、越界及警告，區分違規與執行錯誤。多軸同驗時說明聯合判定。 | P6 雙杯各 9/9 格，保留 4 集邊界警告。V5、T15、V5-150 覆蓋內成功 25/50、34/50、45/50，外部皆為 0/0（N/A）。格對與光照另作探索。不可為產生外部樣本事後縮界。 |
| §5.6–5.7 | ACT 用 front、wrist、關節狀態。官方成功為 20 秒內首次兩軸絕對差各 ≤20 mm 且藍減粉高度差 80–100 mm。60 Hz 共 1,200 步。 | 開爪、穩定、C2 與 3 mm 都是額外診斷。用相同 seed 核實每對，正整數 N 自訂，保留失敗。公開評估無法代替私測。 |
| §4.5、7.2 | 程式放 GitHub，資料與權重放 HF。遵守原創要求，排除金鑰、敏感內容與大型執行產物。 | [公開資料比較](https://github.com/z631200/physical-ai26-course-project/blob/cup-stacking-v7-results/local_workspace/experiment_records/hf_20261220/README.md)只供設計參考。尚未確認本組對外連結、版本與匿名可讀性。 |

## 英文報告依 §6.4 順序

單份英文 PDF，含引用與附錄最多 15 頁。以下是排版預算，尚未產生定稿。

| 頁 | 必要章節 | 交付前核對 |
|---|---|---|
| 1 | Task Description | 任務、輸入輸出、官方成功條件 |
| 2–4 | Data Collection | 三種方法集數與比例、嘗試／保存／選用、工具畫面、修訂理由。分開試錄及合併來源，避免重算。 |
| 5–6 | Policy Training | ACT 架構、最佳化、超參數、硬體、更新數及名義遍數 |
| 7–11 | Experimental Results | 先放 P6 主表及同場景對照，再列 P4、P5、驗證通過和未通過項目、覆蓋圖與內外分母、三條 loss、成功與失敗 rollout 截圖、迭代前後。篇幅不足優先縮減 V7 版本史及短測。 |
| 12–13 | Discussion | 堆杯失敗、資料是否足夠、單一種子、篩選偏差、P6 等更新數比較及跨機續訓限制 |
| 14 | Work Distribution | 待填真實姓名、職責及貢獻比例，合計 100% |
| 14–15 | Resources | GitHub 分支見草稿 §7，待填公開資料集及團隊最佳模型。每份報告涉及的資料和 checkpoint 留 HF commit hash。保留引用空間。 |

## 簡報與封裝

§6.3 英文簡報 ≤15 分鐘。建議任務 2 分、資料迭代 4 分、模型與評估 5 分、洞見與限制 3 分、留 1 分緩衝。若校方要求影片，依 §7 將 `video.mp4` 與 `report.pdf` 直接放入 `<group-id>_cp.zip` 根層，否則只放 PDF。交前實查頁數、片長、可讀性、連結及壓縮檔清單。尚缺分工、公開版本及最終封裝。
