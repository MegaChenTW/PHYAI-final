# 評估協定：官方 eval 不改，dev/held-out seed 分開，正式評估單 env

- 日期：2026-12-20
- 狀態：accepted

## 背景

其他 fork 紀錄顯示：同 checkpoint 同 seed 重跑 50 局也可能翻 2–8 局；50 局
95% CI 約 ±14 個百分點；多 env 評估可能出現 env 間成功率偏差；平行 rollout
在 log 檔名只到秒時會互相覆蓋；`store.py verify/compare --json` 在含
`image_augmentation` spec 時會 crash。

## 選項

- A：用官方 eval 快速掃單一 seed/checkpoint，直接報最佳數字。快但不可靠且易過擬合。
- B：官方 eval 保持原樣；固定 dev seeds 先調 checkpoint/推論設定，保留 held-out
  seeds 當最終數字；正式評估 `--num_envs 1`，多 seeds、報 CI/配對比較；branch
  變因用新增的 eval 檔（不改官方檔）。

## 決定

選 B。協定：
- 官方 eval：`eval/cup_stacking_eval.py` 不改，作為公開基準。
- Branch eval：新增複製檔（例如 lighting/position controlled），清楚命名，
  不覆蓋官方檔。Branch eval 採「一次只動一個因子」：非受測因子固定在
  recording defaults（位置 narrow boxes、光照 4500–5500/5300–5900 K、task
  text reference weights `name 0.99 / color 0.01`），以隔離光照或位置；這與
  官方 eval（位置寬、光照廣、0.5/0.5）不同，報告中要分開標示，不把 branch
  eval 當官方分數。
- Dev seeds（例：42、7）用來選 checkpoint 與推論設定（n_action_steps 100/50/
  20、TE）；最終 hold-out seed（例：2026、2027）不參與調參。
- 正式評估用 `--num_envs 1`；平行執行要錯開或序列化避免 rollout log 檔名碰撞。
- 指標：成功率 + Wilson 95% CI；同 checkpoint 不同設定/模型用同 seed 配對
  （McNemar）。
- 不使用 `store.py --json`；用文字報告或獨立 parser。
- 不使用 W&B；訓練 stdout/log 存檔，報告圖自行從 log/progress 產生。

## 何時重新考慮

- 若 GPU 時間不足需要減少 eval rounds，先縮小 dev sweep，保留下 held-out seed
  與 CI；不要用單一 50 局當結論。
- 若之後允許 W&B，再把同一組 metrics 接上。

## 證據

- `reference/callanges.txt` C1、C4、E1–E3、E6；`reference/reference.txt` §2、§4。
- 官方 `eval/cup_stacking_eval.py`、`docs/rollout.md`、`docs/data_verification.md`。
