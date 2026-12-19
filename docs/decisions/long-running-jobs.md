# 長時 GPU Job：檔案化 detached runner，不依賴 tmux 或長連線 SSH

- 日期：2026-12-20
- 狀態：accepted

## 背景

資料收集、ACT 訓練與 rollout 可跑數小時。SSH 連線或 agent session 可能中斷，
tmux pane 的文字輸出不好由 agent 解析，且 tmux server 結束會帶走 job。

## 選項

- A：純 SSH + `nohup`/`setsid` + log/status/done 檔。遠端可承受 SSH 斷線；
  agent 只讀結構化狀態檔；新 session 也能接手。
- B：tmux session 裡跑。方便人類 attach，但 agent 解析 pane 脆弱、非結構化、
  且多一層 session 管理器可能意外死掉。
- C：systemd user service。最強（可自動重啟/查看狀態），但 GlowsAI VM 是否
  允許 lingering / 系統限制需先確認；可作為進階選項。

## 決定

採 A 為標準，tmux 只作為人類除錯/額外視窗的便利工具，不作為 job 生命週期
的唯一依靠（也不要求 agent 用 tmux）。

- 每個 job 有自己的目錄（例：`~/collection_logs/`、之後 `~/train_logs/`）：
  - `run_*.sh`：完整命令與環境設定，重跑可重建
  - `<job>.log`：stdout/stderr
  - `<job>.pid` / `started`：process 身分
  - `<job>.status.json`：heartbeat（時間、進度、pid alive、最後 log 行）
  - `<job>.done`：結束時原子寫入，含 `EXIT`/summary
  - 用 `flock` 防同一 job 被重複啟動
- job 用 `nohup setsid ... </dev/null >log 2>&1 &` 或 systemd-run（若驗證可用）
  啟動；SSH 只做「啟動、查狀態、收結果」的控制通道，不把 SSH 當 job 的 parent。
- agent 喚醒：本機背景 waiter 可每 30–60 秒 SSH 讀 done/status（失敗會重連），
  但這只是最佳努力喚醒；**durable source of truth 是遠端 status/done 檔 +
  `docs/SESSION_STATE.md`**。Waiter 死掉時，下一個 session 直接查 status 接手；
  done 檔存在也能安全地重跑查詢。
- 復原原則：訓練存中間 checkpoint；資料收集用 `--resume`；不要 `kill -9`；
  job 卡住先看 heartbeat 與 log，再以 SIGINT 清理。

## 何時重新考慮

- 若需要在 VM reboot 後仍自動續跑，改用 systemd user service/timer（確認
  lingering 後）。
- 若需要在 job 完成時主動 push 通知（email/webhook），可在 done 時呼叫外部
  webhook；目前用 sentinel + local waiter/automation 即可。

## 證據

- `docs/branch_lighting_runbook.md`、`/home/mega/PHYAI/final/docs/REMOTE_OPS.md`（ops 文件，若尚未建立由 ops subagent 補上）
- `reference/callanges.txt` F4（credits/長時間工作）、C9（resume）。
