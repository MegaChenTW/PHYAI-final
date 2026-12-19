# 以自收集 eval-aligned 資料作為主訓練資料；PHYAI26-cs 僅作外部 baseline

- 日期：2026-12-20
- 狀態：accepted

## 背景

課程 Entry Level 以官方 `eval/cup_stacking_eval.py`（寬位置 ±0.10 m、光照
2500–8000 / 3000–6500 K、命名 0.5/0.5）為公開參考。參考其他 fork 的整理
（`reference/callanges.txt`、`reference/reference.txt`）顯示：
- 預設窄位置資料在官方 eval 常見 0–4/50；位置對齊 eval 後同架構可到 40–70%。
- 要 70–95% 通常需要約 170–400 筆 eval-aligned 且示範正確的資料。
- 更換示範節奏（state machine / controller）後混用新舊節奏資料曾造成掉分。
- PHYAI26-cs 是外部資料集，381 集、595 frames/集、窄位置/窄光照/全 name-form；
  我們修正後的 state machine 每集 775 frames，節奏不同。

## 選項

- A：主訓練用 PHYAI26-cs 80 eps subset，再 fine-tune 我們的特殊光照資料。
  成本低，但 baseline 本身分佈窄、舊節奏，官方 eval 高分機率低。
- B：主訓練用自收集 eval-aligned 資料（寬位置 + eval 光照 + eval 參考形式），
  PHYAI26-cs 只當外部 baseline 比較。成本為數小時收集 + 訓練，但分佈對齊、節奏一致。

## 決定

選 B。目前正在遠端用 `HCIS-CupStacking-EvalAligned-SingleArm-v0` 收集
`mega-chen/cup-stack-eval-v1`（120 attempts 起始，依成功率/驗證缺口可再補）。
PHYAI26-cs 只在報告作為外部 baseline/資料分佈對照，不混入主訓練。

## 何時重新考慮

- 若時間/credits 不足以完成自收集資料與訓練，退回 PHYAI26-cs baseline 並在報告
  明確標成 external/pilot，不宣稱官方高分。
- 若需要做「節奏混合」消融，才另外建實驗，不混入主線資料集。

## 證據

- `reference/reference.txt` §1、§3、§4；`reference/callanges.txt` A1–A5。
- `README.md`、`docs/branch_lighting_runbook.md` 決策紀錄。
