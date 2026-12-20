# Cup Stacking · quick start

Start from the existing remote checkout on host `ai` (Windows SSH alias `lab-6000`). No desktop session is required for the two-camera viewer. See [Windows transport](STREAMING.md) for troubleshooting and [capture format](cup_capture.md) for recording details.

## Windows

In the connected Orca workspace, open [the camera](http://127.0.0.1:8765/) or [TensorBoard scalars](http://127.0.0.1:6006/#scalars). Windows Electron displayed the simulator and metrics via localhost. On the idle page, choose a **Controller** and a **Terminal**, then use **Copy command**. Paste it in a dedicated terminal and press Enter when the simulator GPU is free. The camera page is read-only. It switches to the live views automatically. If clipboard access is blocked, press Ctrl+C on the selected command.

If the ports are not forwarded, open Windows PowerShell and leave one tunnel running.

```powershell
ssh.exe -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8765:127.0.0.1:8765 -L 127.0.0.1:6006:127.0.0.1:6006 lab-6000
```

Without the alias, replace the final argument with `-p 728 shuzen001@140.117.73.162`. Only use the trusted lab SSH host. For an occupied local port, change just the first 8765 to 18765 and browse the corresponding port. As a camera-only alternative, copy the [launcher](../scripts/cup_view/watch.ps1) to Windows and run `.\watch.ps1` or `.\watch.ps1 -Direct`. Stop the tunnel with Ctrl+C. Reconnect using the same command. The SSH client and the simulator have separate lifetimes.

The live page also shows the last accepted/attempted or successful/completed counts, the latest ACT training run with the last logged loss, GPU utilization, used GPU memory and free disk space. These figures refresh about every 10 seconds. The simulator can finish a round before the recorder flushes it to disk. Accepted counts can therefore exceed persisted episode counts while video encoding is active. A completed model is labeled verified after reload. Read [TensorBoard](http://127.0.0.1:6006/#scalars) for the full curves.

The [recordings page](http://127.0.0.1:8765/recordings) replays saved trials even after the simulator stops. Use **Return to live cameras** to switch back. The [trial comparison](http://127.0.0.1:8765/trials) shows a complete indexed set of ACT episodes. Pick two models, filter by outcomes or a 5 cm cell for either cup, then select an episode and press Play. The last frame of the shorter clip is held when the other policy runs longer. Both views display elapsed simulation time.

The viewer opens the final cohort when available. Switch to [Development](http://127.0.0.1:8765/trials#dev) (32 starts) or [Final](http://127.0.0.1:8765/trials#final) (100 starts) using the tabs. Only complete cohorts are indexed. Check the displayed seed when one split is available. Inside and outside counts refer to each model's own pose coverage across the entire split. The grid below responds to your filters.

Use **Episode link** to open the current comparison with its split, policies, episode and filters in a new tab. The link stays on localhost. Try these three examples, then press **Play**.

- [E1 and E3, trial 8](http://127.0.0.1:8765/trials#final/e1/e3/8) shows the first held-out gain over the baseline.
- [E3 and E8, trial 8](http://127.0.0.1:8765/trials#final/e3/e8/8) shows a start where E3 succeeded and E8 did not.
- [E7 and E8, trial 19](http://127.0.0.1:8765/trials#final/e7/e8/19?pose=bOnly) opens the 15 starts covered only by E8 relative to E7. They scored 1/15 and 7/15 there.

To inspect the effect of filling gaps, select **E1 original** for A and **E3 targeted** for B. Under **Initial conditions**, set **Pose coverage** to **Inside B only**. The two rates now use the same starts, those inside E3 coverage and outside E1 coverage. In Development the result is 1/24 for A and 10/24 for B. Select **Gain · B only** above the clips to watch the nine improvements. The outcome filter narrows the visible episodes and grid counts while preserving the denominator of the two rates. Selecting a cell for either cup restricts the rates to that region. Brackets show 95% Wilson intervals. Use **Reset filters** to clear all three types of filter.

The [English report](http://127.0.0.1:8765/report) opens on the same forwarded port. Scroll through its 15 pages or download the [PDF](http://127.0.0.1:8765/report.pdf) or [draft ZIP](http://127.0.0.1:8765/report.zip). The draft badge indicates that some official fields are still pending. The preview uses images rendered from the verified PDF, so an embedded PDF viewer is optional. If the page says pending, see [report generation](REPRODUCE.md#rebuild-the-english-report).

Open **Download result tables · CSV** on the report page to inspect the six summaries in a spreadsheet. Filter **Grid cells** by split, policy and axis to see a separate count and interval for each starting region. **Matched changes** gives the gains and losses on identical trials. See the [column guide](../report/tables/README.md). The tables remain outside the submission ZIP.

**Live** means the simulator is producing frames. Watch the controller label. The two images are the fixed front and moving wrist views. During dataset video encoding the simulation can pause for tens of seconds. A stale indicator will clear when the next round begins. Idle marks a run that has ended. Leave the page open to join the next live run. Batch mode has no camera stream. There is no public viewer, remote robot control or direct WebRTC client login. Never forward to 0.0.0.0.

## Remote Linux · initialize only what is missing

```bash
cd /home/shuzen001/PHYAI-final
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
tmux ls
nvidia-smi
df -h .
mkdir -p outputs/coord
tmux has-session -t =cup-web 2>/dev/null || tmux new-session -d -s cup-web 'python3 -u scripts/cup_view/server.py >outputs/coord/web-service.log 2>&1'
tmux has-session -t =cup-metrics 2>/dev/null || tmux new-session -d -s cup-metrics '.venv-sim/bin/python scripts/cup_pipeline/monitor.py --events --follow'
tmux has-session -t =cup-board 2>/dev/null || tmux new-session -d -s cup-board 'CUDA_VISIBLE_DEVICES="" .venv-sim/bin/tensorboard --logdir outputs/tb --host 127.0.0.1 --port 6006 --load_fast=false'
curl -fsS http://127.0.0.1:8765/status.json
python3 scripts/cup_pipeline/monitor.py
```

### Watch the scripted controller or the selected ACT

When GPU 0 is free and the services above are running, choose one command in the lab checkout. Keep the [camera page](http://127.0.0.1:8765/) open in Windows. Each command creates a new timestamped session, uses one environment and exits after eight attempts. The first launch can spend time loading the scene.

```bash
python3 -m scripts.cup_pipeline.watch scripted
python3 -m scripts.cup_pipeline.watch act
python3 -m scripts.cup_pipeline.watch act --policy e8
```

You can also start any one command from a second Windows PowerShell terminal while leaving the tunnel open. The direct lab address works in place of the SSH alias as above.

```powershell
ssh.exe -t lab-6000 "cd /home/shuzen001/PHYAI-final && python3 -m scripts.cup_pipeline.watch scripted"
ssh.exe -t lab-6000 "cd /home/shuzen001/PHYAI-final && python3 -m scripts.cup_pipeline.watch act"
ssh.exe -t lab-6000 "cd /home/shuzen001/PHYAI-final && python3 -m scripts.cup_pipeline.watch act --policy e8"
```

Both ACT commands validate the 20,000-step weights. The default is E3, selected during development. The explicit `--policy e8` command runs the highest-scoring configuration on the reserved split. Add `--record` to save the original two-camera MP4s under the printed run directory, `--episodes 3` for a shorter session or `--check` to print and validate the command without starting Isaac Sim. The preview uses seed 73 for the script and 4107 for ACT. Single-environment previews do not enter any comparison. Use the [trial viewer](http://127.0.0.1:8765/trials) to see the actual scored episodes.

### Run one simulator job at a time

Use a **new ID** for each job. The launcher acquires a lock, preserves both observation cameras, selects card 0 and saves the exact command, timestamps, source hashes, console and audit in `outputs/runs/ID/`. The commands below are separate examples. Let each finish before starting the next. Recording mode adds MP4 clips and keeps the preview active.

```bash
tmux new-session -d -s cup-demo 'bash scripts/cup_pipeline/sim.sh live demo01 73 12 1 demo'
tmux attach-session -t cup-demo
# Detach with Ctrl+B then D. To stop your own demo cleanly use:
tmux send-keys -t cup-demo C-c
```

```bash
bash scripts/cup_pipeline/sim.sh batch practice01 2001 16 2 collect local/cup_practice 8
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/inspect_data.py datasets/local/cup_practice outputs/practice01 --visualize 0
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval verify --dataset datasets/local/cup_practice --output outputs/practice01/verify
```

### Train and watch ACT

Use a finalized dataset. GPU 1 appears as cuda:0 in its own process. Keep the verified ResNet-18 file in `outputs/cache/torch/hub/checkpoints/`. See [training prerequisites](../scripts/cup_act/README.md). This local smoke example does not upload files.

```bash
tmux new-session -d -s cup-fit 'bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 practice_fit 10 2 10'
tail -f outputs/train/practice_fit.log
# Once reload.json is produced, use the completed model, or the existing P2 checkpoint:
bash scripts/cup_pipeline/sim.sh record practice_act 47 2 1 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval compare --verification outputs/p2/verify --rollout-log outputs/runs/practice_act/rollout.jsonl --expected-trials 2 --output outputs/practice_act_compare
```

The ten-step model is for debugging. [Project status](PROJECT_STATUS.md) tracks formal results. Use `tmux attach-session -t NAME` and Ctrl+B, D to detach. Ctrl+C in a recording session requests a clean stop. Wait for the recorder to finalize. A partial training run must be labeled as such. To stop the UI services alone, run `tmux send-keys -t cup-web C-c`, `tmux send-keys -t cup-board C-c` and `tmux send-keys -t cup-metrics C-c`. Do not kill unrelated sessions.
