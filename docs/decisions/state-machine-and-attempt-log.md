# State machine 對齊 eval 成功條件並加入 attempt log

- 日期：2026-12-20
- 狀態：accepted

## 背景

參考其他 fork（`reference/callanges.txt` B1–B8）指出原始 Cup Stacking state
machine 有明確品質問題：成功判定過寬（±5 cm、不檢查高度）、release 高度過低、
phase 1/4 過短、抬手的同時張爪；且只儲存成功 episode 會造成 survivorship bias。
我們的 pilot 也觀察到 state machine 嘗試偶爾失敗（HighWarm 首輪 0/1）。

## 選項

- A：保持上游 state machine，事後 QC 剔除不合格 episode。需重錄/重編碼、且
  失敗原因仍無法追蹤。
- B：先修正 state machine（嚴格成功 + 高度、release 高度、phase 時長、原地
  開爪），再加 attempt log 記錄所有嘗試。成本是舊 pilot 需重錄、節奏與舊
  PHYAI26-cs 不同；但新資料乾淨且行為可追蹤。

## 決定

選 B，已於 commit `c84e71b` 實作：
- `_SUCCESS_XY_TOLERANCE=0.02`、`_SUCCESS_Z_RANGE=(0.08, 0.10)`（與 eval 相同）
- `_RELEASE_Z_OFFSET=0.172`
- phases `[160, 160, 20, 100, 180, 40, 40, 80]`（13.0 s）
- phase 6 原地開爪 40 steps，再做 phase 7 抬手
- `generate.py --attempt_log <jsonl>` 記錄所有嘗試（含失敗）的起始位置、光照、
  成功/失敗原因、階段、步數、是否錄取

已驗證 `EvalAligned` headless 2/2 成功，最後幀 z≈0.092 m 符合新條件；`--num_envs 4`
4/4 成功但無吞吐優勢，正式收集用 `--num_envs 1`。

## 何時重新考慮

- 若在寬位置邊緣出現大量失敗，需檢查 phase 時長/路徑或加入收斂觸發（並維持
  single-env 或同步）。
- 若成功判定過嚴導致可收集資料量不足，先分析 attempt log 的失敗原因，不要直接
  放寬回 ±5 cm。

## 證據

- `packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py`、
  `scripts/datagen/generate.py`、`docs/branch_lighting_runbook.md`。
- `reference/callanges.txt` B1–B8、A5；remote pilot/test logs（`~/pilots/test_evalsm.log`、
  `~/collection_logs/collection_evalaligned_v1.log`）。
