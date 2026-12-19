# AGENTS.md — 本專案的工作規則與背景

這份文件給未來進入這個 repo 的 coding agent / 組員快速掌握背景、決策與操作規範。
改動前請先讀完，尤其是「安全與機密」與「已知問題」。

## 1. 專案背景

- 課程：Physical AI (TAICA / NYCU, Fall 2026) — Course Project:
  Robot Learning from Evaluation Feedback，**Entry Level**（不做 Advanced）。
- 題目：Cup Stacking，task id `HCIS-CupStacking-SingleArm-v0`，官方公開評估檔
  `eval/cup_stacking_eval.py`，graded episode length **20 s**。
- 成功條件：blue cup 在 pink cup 的 xy 誤差 ≤ 2 cm，且 z 高 8–10 cm。
- 本組 repo：`git@github.com:MegaChenTW/PHYAI-final.git`（private）。
- 分支：`main` 是共同基底；**主要工作分支是 `b_B123015003`**。
- 上游模板：`HCIS-Lab/physical-ai26-course-project` commit
  `60e3e6ec4c347115e1da25fcbc75410c79f1bafd`（MIT）。
  **不要 push 到上游**；只 push 到 `origin`。

### 名詞定義（避免混淆）

| 名詞 | 意義 |
|---|---|
| **PHYAI26-cs** | 外部資料集 [`etracs14/phyai26-cs`](https://huggingface.co/datasets/etracs14/phyai26-cs)，revision `95cfff3244942e420df04803f393ba3a6d5db872`；別人的資料，不是我們的 |
| **recording defaults** | 本 repo `cup_stacking_env_cfg.py` 的預設資料收集設定；PHYAI26-cs 剛好完全符合這些設定 |
| **baseline ACT** | 用 PHYAI26-cs 固定抽出的 80 eps 子集訓練的 ACT |
| **official public eval** | `eval/cup_stacking_eval.py`（rollout 官方公開檔） |
| **private test** | 課程 leaderboard 未公開的測試設定，看不到；服從 rollout contract |
| **branch eval** | 我們為了分析變因另外建立的評估檔，不能取代官方檔 |

### 我們的 branch 實驗（已定案方向）

- **主要變因：光照條件**（STAR-Gen V-AUG，`lighting.rect_light`）
- Baseline 資料：PHYAI26-cs 固定抽 **80 episodes**（記錄抽樣 seed 與 episode list；盡量依 baseline 光照 2×2 分層）
- 自己收的光照資料：**32–40 episodes**，集中在 eval 光照範圍的四個極端角落：

  | 批次 | 強度 | 色溫 | 目標 eps |
  |---|---:|---:|---:|
  | low-warm | 2500–3500 | 3000–4000 K | 8–10 |
  | low-cool | 2500–3500 | 5500–6500 K | 8–10 |
  | high-warm | 6500–8000 | 3000–4000 K | 8–10 |
  | high-cool | 6500–8000 | 5500–6500 K | 8–10 |

- **另外加一些 wide-position 取樣**（朝向 eval 的 ±0.10 m 位置範圍）；光批本身位置維持
  recording defaults（藍杯 base `(8.95,6.52)`、±0.05；粉杯 base `(9.07,6.43)`、x/y +0.02~+0.05）。
  wide-position 批次的位置/光照/數量要在收集紀錄中明確標示。
- 收集用 task profiles 已實作在
  `packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_branch_env_cfg.py`、
  註冊在 `cup_stacking/__init__.py`、加入 `scripts/datagen/generate.py` 的 `TASK_REGISTRY`：
  `HCIS-CupStacking-LightLowWarm-SingleArm-v0`、`...LightLowCool...`、`...LightHighWarm...`、
  `...LightHighCool...`、`HCIS-CupStacking-WidePosition-SingleArm-v0`。
  原始 `cup_stacking_env_cfg.py` 與 `eval/*` 不動。詳細設定與收集指令見
  `docs/branch_lighting_runbook.md`。
- Fine-tune 採 **選項 B**：從 baseline ACT checkpoint
  （`--policy.path=.../pretrained_model`）開始，fine-tune 資料 = 特殊光照 32–40 eps
  **+ baseline replay（16–24 eps，從 80 eps 子集抽）** + wide-position samples；實際混合比與
  數量記錄在訓練 run。
- 評估：official public eval + **branch 專用 eval**（可多個，例如：
  1) 固定位置/語意、只掃光照的 lighting-controlled eval；
  2) wide-position eval 或 lighting × position 分析）。
  可以新增 branch eval 檔，但**不要修改 `eval/cup_stacking_eval.py` 當作官方結果**。
- **不使用 Weights & Biases**（目前註冊不了；MCP 不需要）。訓練用
  `--wandb.enable=false`，把 stdout/loss log 存到 `outputs/train/<job_name>/` 再自行畫圖。
  如果之後 W&B 可用可再開，但不是必要。
- 報告要引用外部資料時要完整標註 PHYAI26-cs 的 HF URL、revision，明確區分「外部資料」與
  「本組收集資料」。

### 目前狀態（2026-12-19）

- 遠端 L40S 已安裝完成：
  `.venv`（general：lerobot 0.4.4、torch 2.7.0），`.venv-sim`（isaacsim 5.1.0.0、
  isaaclab 0.54.3、leisaac 0.4.0、torch 2.7.0+cu128、CUDA available）。
- `make test`：135 passed，1 failed（`tests/test_rollout_comparison.py::test_rollout_writes_log_after_each_reset`）。
  這是**上游 test drift**：test 還找舊字串 `obs_dict, _ = env.reset()`，但
  `scripts/rollout.py` 已改用 `reset_rollout_round(env, 0)`。不是環境問題；除非上游修正，
  不要為了它改 rollout 程式。
- Smoke test 成功：`generate.py --num_demos 2 --seed 42 --headless --enable_cameras
  --record --use_lerobot_recorder` 2/2 成功，資料集寫到
  `datasets/glows/cup-stacking-smoke`，`store.py ingest` 成功。
- Branch collection profiles 已加入且推上 `b_B123015003`：窄位置四角 `Light*`、`WidePosition`，
  以及新的 eval-aligned profiles（`EvalAligned` + 四個 `EvalWide*`：wide 位置 + eval 光照 +
  name/color 0.5/0.5）。
- Cup Stacking state machine 已修（commit `c84e71b`）：success 對齊 eval（xy ≤2cm、z 8–10cm）、
  release 高度 0.172、fixed phases `[160,160,20,100,180,40,40,80]`、新增原地開爪階段；
  每集 775 frames（舊 PHYAI26-cs 是 595 frames，節奏不同，不可隨便混練）。
- `scripts/datagen/generate.py` 已加入 `--attempt_log`（JSONL，含失敗 attempt 的起始位置/光照/原因）。
- 實測：`EvalAligned` headless 2/2 成功（strict success、attempt log OK）；`--num_envs 4` 4/4 成功
  但 4 集花 363s（約 91s/集，和單 env 差不多）→ 正式收集用 `--num_envs 1`。
- 目前目標：以自收集 eval-aligned 資料為主（規劃 ~100–160 eps），PHYAI26-cs 只當外部 baseline/比較，
  不混入主訓練。尚未收正式資料、尚未訓練。

## 2. 環境與常用指令

### 本機與遠端

- 本機（`/home/mega/PHYAI/final`）**沒有 GPU**，只做 repo 編輯、metadata 分析、報告。
- 遠端是 **GlowsAI L40S (46 GB, 12 CPU, 78 GB RAM)**，Ubuntu 24.04，driver 580，
  Isaac Sim / Isaac Lab 裝在 `~/physical-ai26-course-project`。
- 連線位址、密碼、HF token、VNC 密碼都在本機
  `/home/mega/PHYAI/final/.env`（`by569p3r_SUDO_PASSWD`、`HF_API`、`by569p3r_VNC_PASSWD`）
  或隊內筆記；**不要把 host/密碼/token 寫進 repo、README、commit、log 或回覆**。
- `course/cookies.txt` 含有 NTU COOL session cookie，也很敏感，不要 commit/貼出。
- 遠端可以用 deploy key 連 GitHub（可 pull/push `MegaChenTW/PHYAI-final`）；推建議以本機編輯、
  commit、push 為主，遠端再 pull，避免兩邊分叉。
- `HF_USER`/HF 帳號是 `mega-chen`；上傳時用 `hf auth login --token ...`（token 不要進 repo）。
  外部資料集 `etracs14/phyai26-cs` 是公開的，下載不需要 token。

### 兩個 Python 環境

| 環境 | 啟用 | 用途 |
|---|---|---|
| `.venv` | `make launch-gen` 或 `uv run ...` | 訓練 `lerobot-train`、驗證 `scripts/store.py`、`make test` |
| `.venv-sim` | `source scripts/sim_env.sh`（或 `make launch-sim`） | `scripts/datagen/generate.py`、`scripts/teleop.py`、`scripts/rollout.py` |

注意：
- 模擬器 shell 裡跑 `uv run` 會警告 VIRTUAL_ENV 不匹配，通常無害但盡量避免混用。
- 不要在 conda env 啟動狀態下跑安裝/訓練；遠端非互動 bash 用
  `bash --noprofile --norc` 可避免 `.bashrc` 自動 conda activate。
- 遠端 apt 需要的系統 ffmpeg 已安裝（torchcodec 需要 `libavutil.so.58`）；`~/.local/bin/ffmpeg`
  是靜態版，兩者可並存。`uv` 在 `~/.local/bin`。
- `PATH` 要包含 `$HOME/.local/bin`。

### 實際指令範例（遠端）

錄資料（headless，state machine；**不是 teleop**）：
```bash
source scripts/sim_env.sh
export PYTHONUNBUFFERED=1
python scripts/datagen/generate.py \
  --task HCIS-CupStacking-SingleArm-v0 --num_demos 10 --seed <seed> \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id mega-chen/<dataset_name>
```
- `--num_demos` 是「嘗試次數」，不是成功數；只有成功且通過 recorder 的 episode 才存。
- `--resume` 會附加到同 repo id 的 dataset，`--num_demos` 會把已錄的集數算進去。
- 已存在的 dataset 目錄再開新錄會 `FileExistsError`；不要用 `kill -9` 中斷（會壞檔），
  用 Ctrl+C/SIGINT。
- GUI / VNC preview：不加 `--headless` 可開視窗；遠端 VNC 可用，但正式批次用 headless 較快。
  用 GUI 前先確認正確的 `DISPLAY`。
- `teleop.py` 目前只有 GUI，且需要真人按鍵。

資料驗證（general env）：
```bash
uv run python scripts/store.py ingest --dataset datasets/mega-chen/<name>
mkdir -p my_specs && cp specs/cup_stacking/image_augmentation.ttl my_specs/
# 填好 TODO 後：
uv run python scripts/store.py verify --store stores/<name> --spec my_specs/image_augmentation.ttl
```

訓練（general env；目前不用 W&B）：
```bash
lerobot-train \
  --dataset.repo_id=mega-chen/<repo_name> \
  --dataset.root=datasets/mega-chen/<repo_name> \
  --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --output_dir=outputs/train/<job_name> --job_name=<job_name> \
  --policy.repo_id=mega-chen/<policy_name> \
  --wandb.enable=false
```
- `--output_dir` 不能已存在。
- fine-tune 從現有 checkpoint 開始時用 `--policy.path=<best_checkpoint>/pretrained_model`
  載入 policy config 與權重（實際寫法先確認 LeRobot CLI 版本）。
- 若不想推 Hub：加 `--policy.push_to_hub=false`；本地 dataset 用 `--dataset.root`。
- 訓練 stdout 請用 `tee outputs/train/<job_name>/train.log` 之類方式保存。
- 每次訓練/評估都要記錄：dataset repo+revision、checkpoint revision、seed、
  config 差異、rollout log 時間戳。

Rollout（simulator env）：
```bash
python scripts/rollout.py \
  --task=eval/cup_stacking_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/<job_name>/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless \
  --eval_rounds=50 --seed=42
```
- rollout 自動寫 `outputs/rollout/<timestamp>.jsonl`，不要刪；`store.py compare` 會用。
- 評估環境永遠讀 `eval/` 指定的檔案，不會讀 `cup_stacking_env_cfg.py` 的 recording
  設定（錄資料的改動只影響資料）。
- **Official public eval 不能用來代表 private leaderboard**，但作為公開分數基準。
- Branch-specific eval 檔可新增在 `eval/`，檔名要清楚標示（例如
  `eval/cup_stacking_lighting_eval.py`），且不能覆寫官方檔案。

## 3. 寫程式與修改規範

- 保持 repo 原有風格、命名、結構；不要大重構，除非任務要求。
- **不要改 rollout contract**：front/wrist 相機影像 640×480 RGB、state 9 維、action 8 維
  （7 關節絕對位置 + 1 gripper）、60 fps、成功條件等。除非有明確理由且在報告記錄。
- 資料收集端可改的參數：`randomize_objects_apart` 的位置範圍、`randomize_light_conditions`
  的 intensity/color temp、`reference_weights`、state machine 常數；改動要寫進
  dataset provenance 與報告。
- 我們的 branch 以光照為主，**wide-position 取樣為輔**；不要擅自改動其他因子或加新
  物件/場景，除非你已經跟使用者確認。
- 驗證 spec 先放 `my_specs/`（不要原地填 `specs/<task>/*.ttl`，保留 shipped TODO 原檔），
  數值不加引號；文字 phrase 保持引號且不要改 shipped phrase。
- 任何改動後，至少在能力範圍內跑相關測試；不要聲稱做完而沒有實際跑過。
- 若遇到需要長時間 GPU 的動作（收 30-40 eps、完整 100k step 訓練、大檔下載），
  先告知使用者估計花費/影響，再執行。
- 檔案路徑避免按鈕式或破壞性操作（不要 `rm -rf` 不確定來源的資料夾、不要 `git push -f`）。
- 不要提交：`datasets/`、`checkpoints/`、`outputs/`、`stores/`、`.env`、任何 token/password。
  這些多在 `.gitignore` 中；commit 前 `git status` 確認。
- Commit 訊息清楚描述；push 只到 `origin b_B123015003`（除非使用者要求其他分支）。

## 4. 已知問題與注意事項

- `make test` 的那 1 個 fail 是上游 stale test（見上），不是我們造成的。
- LeIsaac import 時會印 `Failed to import: ModuleNotFoundError("No module named 'pxr'")`，
  那是 remote teleop 相關，對本機模擬無影響。
- Isaac Sim 第一次啟動會編譯 shader，較慢（~1–2 分鐘）；屬正常。
- `PYTHONUNBUFFERED=1` 必要，否則 headless 程式的 Python 輸出可能在 Isaac Sim 結束時遺失。
- `data/chunk-*.parquet` 的 task text 不在 parquet 欄位裡，而是在 `meta/tasks.parquet`
  （`__index_level_0__`）並用 `task_index` 對應；PHYAI26-cs 只有 1 個 task text
  （全 name form）。Verification reader 已支援。
- Parquet 影片是 AV1；system ffmpeg / torchcodec 已可解碼。
- PHYAI26-cs 的資料分布（已知）：381 eps、全部 595 frames、光照 4500–5500 / 5300–5900 K、
  位置只覆蓋 eval 區域右上小塊、name form 100%；當 baseline 時要記得它不代表完整 eval 分布。
- 外部資料集無 README/license；我們只引用作比較，報告一定要標明，不可當成本組收集資料。

## 5. 待辦（下一步）

1. 設計改好 recording config 的光照批次（四角落）與 wide-position 批次；先跟使用者確認細節。
2. 用 VNC 目視確認 4 角光照的 front/wrist 畫面；狀態燈流程正確後再 headless 放大收集。
3. 收集 32–40 eps 光照資料 + wide-position samples；跑 `store.py ingest` 與 `image_augmentation.ttl` spec。
4. 下載 PHYAI26-cs，固定抽 80 eps 子集，訓練 baseline ACT。
5. Fine-tune（Option B）與 official / branch eval；畫 loss curves、coverage 圖、比較表。
6. 上傳 HF dataset/checkpoint，更新 README/報告與來源標註。
