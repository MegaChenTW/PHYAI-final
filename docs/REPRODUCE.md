# Reproducing the Cup Stacking study

Use a clean local output directory per experiment. Existing runs are immutable. The initial fork was imported at `0f5a621` from course revision `60e3e6e`. Use the integration revision recorded by each run. The on-host GPU UUIDs are deliberately pinned in [sim.sh](../scripts/cup_pipeline/sim.sh) and [train.sh](../scripts/cup_pipeline/train.sh). Change those IDs only when reproducing on another host. The checked-in evaluation file must retain SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

## Prepare

Follow the original [setup](getting_started.md) if starting on another machine. On lab-6000 reuse both virtual environments. Select `.venv` for CPU checks and `.venv-sim` for camera work and Blackwell ACT. Avoid using uv run to launch the simulator. The system toolkit reports CUDA 12.0 but the wheels include their own runtime. The offline training command checks the ImageNet weights against the hash listed in [the ACT guide](../scripts/cup_act/README.md). No Hugging Face credentials are needed locally.

```bash
cd /home/shuzen001/PHYAI-final
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
git rev-parse HEAD
git submodule status
nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv
sha256sum eval/cup_stacking_eval.py outputs/cache/torch/hub/checkpoints/resnet18-f37072fd.pth
bash scripts/cup_pipeline/general.sh python -m pytest -q tests scripts/cup_act scripts/cup_eval scripts/cup_merge scripts/cup_trace
```

The general wrapper exposes FFmpeg 7 libraries already shipped in PyAV under the major-version filenames TorchCodec expects, only for the invoked process. The simulator uses the NVIDIA Vulkan ICD. Monitor disk, GPU, completed episodes, loss and measured outcomes with `python3 scripts/cup_pipeline/monitor.py`. [Quick start](QUICKSTART.md) covers the viewer, disconnection, restart, TensorBoard and tmux.

## Course specification and implementation choices

The 23-page English course brief supplied as `Course_Project_Robot_Learning_from_Evaluation_Feedback.pdf` is the source for the Entry requirements. The project brief selects Cup Stacking and ACT. The precise implementation is pinned to the supplied repository and installed packages.

| Subject | Course specification | Decision and evidence |
| --- | --- | --- |
| Task and endpoint | Sections 3.5 and 5.7 specify the public evaluation and a 20-second limit. | `eval/cup_stacking_eval.py` matches the stated 2 cm axis tolerances and 8–10 cm height interval. Its SHA-256 is unchanged. Use a positive trial count. |
| Training environment | Sections 5.1 and 5.6 normally use the general environment for training. | On this host PyTorch 2.7.0+cu126 reports no kernel image for sm_120. The existing cu128 build passed convolution, matrix multiplication and backward on the same GPU. See `outputs/coord/handoffs/check_gpu.venv{,-sim}.log`. ACT uses this build without launching Kit. Verification stays on the CPU. |
| Demonstration quality | Section 5.4 permits changes to collection. The supplied state machine checks only horizontal offsets under 5 cm. | Save formal episodes only when the script accepts them and they also satisfy all three public geometric constraints at the end. The grader still accepts the first qualifying step. |
| Actions | Section 5.7 defines seven absolute arm targets in radians and a binary gripper. | The shared template comment only mentions positive/negative. Isaac Lab closes for values below zero and opens otherwise. The recorded command takes values −1 and +1. State entries are seven arm angles followed by two finger positions in metres. |
| Visualization | Section 5.4.5 recommends the hosted LeRobot dataset visualizer. | Public posting is pending. Use the official local LeRobot visualizer with PyAV, record to Rerun and extract the two original camera streams and synchronized signals. |
| Evaluation factors | The public file samples a wider pose range, lighting range and different descriptions. | Hold the training light range and description weights constant across the main study. ACT ignores text. V-AUG is a separate diagnostic. The two marginal pose grids define the primary inside/outside groups. |
| Publication | Sections 6 and 7 require public artifact links, contributions and a flat archive. | Retain local hashes and mark public versions and team data TODO. No login, publication, remote push, submission or claim about private leaderboard performance. |

The 50/100/100 episode budgets, exact 20,000 steps, 32 development trials and 100 held-out trials are experimental choices. The course fixes the task, contract, success test and reporting requirements. See [protocol](PROTOCOL.md).

## Smoke test

Use new IDs on a nonempty machine. The original first preview and P2 used a temporary camera reader, now replaced by the integrated live hook. Seeds and control settings below match the experiment.

```bash
bash scripts/cup_pipeline/sim.sh record preview 73 3 1 demo
bash scripts/cup_pipeline/sim.sh live smoke_collect 2026 8 1 collect local/cup_p2
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/inspect_data.py datasets/local/cup_p2 outputs/p2 --visualize 0
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval verify --dataset datasets/local/cup_p2 --output outputs/p2/verify
bash scripts/cup_pipeline/train.sh datasets/local/cup_p2 p2 10 2 10
bash scripts/cup_pipeline/sim.sh record p2_act 47 2 1 act outputs/train/p2/lerobot/checkpoints/000010/pretrained_model
bash scripts/cup_pipeline/general.sh python -m scripts.cup_eval compare --verification outputs/p2/verify --rollout-log outputs/runs/p2_act/rollout.jsonl --expected-trials 2 --output outputs/p2/compare
```

Inspect the first and last images, duration, frame counts and values in quality.csv and open the .rrd with the Rerun viewer. Compare against the official JSONL. A new verify or ingest must use a new output path. Successive comparisons copy the verified store. Where the script reports coverage unmet, inspect the violations and do not treat them as a runtime crash.

## Formal protocol

The [predeclared protocol](PROTOCOL.md) specifies the data, budget and analysis. These are intended reproduction commands. [Status](PROJECT_STATUS.md) and [log](EXPERIMENT_LOG.md) identify which have actually finished. The second positional count is a ceiling on attempts. Each round completes all four slots. Unused valid final slots are counted separately.

```bash
bash scripts/cup_pipeline/sim.sh live e1 1101 100 4 collect local/cup_e1 50
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/e1 datasets/local/cup_e1
bash scripts/cup_pipeline/fit.sh e1
bash scripts/cup_pipeline/sim.sh live add_random 1102 200 4 collect local/cup_random 50 random
bash scripts/cup_pipeline/assemble.sh e2
bash scripts/cup_pipeline/evaluate.sh e1 dev
bash scripts/cup_pipeline/fit.sh e2
bash scripts/cup_pipeline/sim.sh live add_target 1103 240 4 collect local/cup_target 50 targeted outputs/study/e1/dev/regions.csv
bash scripts/cup_pipeline/assemble.sh e3
bash scripts/cup_pipeline/evaluate.sh e2 dev
bash scripts/cup_pipeline/fit.sh e3
bash scripts/cup_pipeline/evaluate.sh e3 dev
```

Random collection may overlap E1 training. The targeted sampler requires the E1 development report. The first four position bins on each axis each span 5 cm. E3 starts from the accepted E1 counts, prioritizes cells below two examples, then prefers lower counts. Attempts add a penalty of 0.15 each and development failures subtract 0.25 each up to three failures. A provisional count within each batch encourages diversity. After eight proposals to a still-underfilled cell, only one slot retains the original priority for that cup. The other three rank the difficult cell last. See the E2 evidence in the protocol amendment. The sampler rejects separations below 11 cm and leaves 7 mm margins within chosen cells to reduce drift during initial settling. This latter choice affects within-cell diversity. Additional sets use eight background PNG writers with the same AV1 export settings, synchronized before reset. Keep object positions as verification data only.

Formal training uses the same official LeRobot training loop, policy, action chunks and preprocessor as the smoke run. A process-local CPU cache decodes immutable videos sequentially, checks presentation timestamps, validates action and image equality against the official reader at boundary and midpoint samples and releases RAM on exit. Budget approximately 51 GiB for 50 episodes or 102 GiB for 100 episodes plus worker buffers. Run only one training job. The uncached train.sh route is available when RAM is limited.

The official configuration patcher may remove training-only fields during inference. Subsequent formal runs copy the model first and record the immutable source and its hashes. Evaluation uses the public 20-second file with eight parallel slots, the same seed sequence and a fixed positive number of trials. Keep seeds reserved until the development choice is locked. A held-out result cannot guide more tuning.

## Inspect the evidence

Each collection saves attempts.csv. The launch version used for E1 predated that check, so the coordinator ran `.venv/bin/python scripts/cup_pipeline/check_collection.py outputs/runs/e1 datasets/local/cup_e1 50` separately. Run it only once. The current launcher already includes it. The supplementary collection check validates the positions of the first and last recorded sample against the accepted slot, and measures the settling displacement before step six. It writes collection.json and starts.csv. See [dataset assembly](../scripts/cup_merge/README.md) for input hashes, duplicate checks, statistics and video references. Compare the two manifests' E1 entries before treating E2 and E3 as a shared-prefix study.

Use `PYTHONHASHSEED=0` for repeated assembly. LeRobot can serialize the same statistics in a different key order depending on the interpreter's hash seed. The original E2/E3 builds used the interpreter default. We verified that reassembly under a fixed seed reproduced all trajectory hashes and all numerical statistics. Repeated builds on the same files and environment produced identical bytes. This check is separate from physics and training reproducibility. New simulated rollouts or fits can differ even with the same random seeds.

Each evaluate command checks the reloaded checkpoint hash, runs the public evaluator, then invokes [analyze.sh](../scripts/cup_pipeline/analyze.sh) on the completed official log. The VB-POSE comparison uses the preserved training snapshot. V-AUG uses a separate snapshot and the same log. [Trajectory diagnostics](cup_trace.md) check status and strict geometry against every official outcome and extract labeled evidence from the saved clips. The encoder excludes auto-reset frames. The final recorded image can precede task termination by up to five steps.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace --audit outputs/runs/p2_act/audit.jsonl --rollout-log outputs/runs/p2_act/rollout.jsonl --out-dir outputs/diagnostics/p2_act --frames
bash scripts/cup_pipeline/general.sh python -m scripts.cup_merge check --dataset datasets/local/cup_p2
```

## Compare individual trials locally

The loopback camera service includes the [paired trial viewer](http://127.0.0.1:8765/trials). Index a completed development split after the analysis command exits. Start with just `e1` if that is the only completed configuration, then rebuild the index with the later configurations. The right-hand policy can be changed without changing the starting conditions. The filters use the official first poses in the rollout log. The stage is a diagnostic label.

```bash
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4
node tests/cup_view_trials.mjs "$HOME/.local/share/phyai-tools/bin/ffmpeg" /usr/bin/google-chrome
```

The command checks the original log, archive hashes, factor equality, eight-slot geometry, outcomes, checkpoint and action horizon. It adds hard links to the immutable MP4s on the same filesystem. It only replaces the current index after all checks pass. Reload the page after a split change. The service checks the current split and each clip's hash and never accepts arbitrary filesystem paths. A browser that still has an older split cannot fetch a different split's movie under an old episode ID. The optional browser smoke test serves synthetic H.264 fixtures on a temporary loopback port and starts a clean Chrome profile. It does not create simulation runs or report evidence.

## Separate scripted timing diagnostic

The [protocol](PROTOCOL.md) distinguishes exploratory starts drawn from E2 proposals and the two new confirmation batches. The reproducer below uses the timing options introduced at 91bbaec and a612edb and the matched-start check at 8838b9f. The `probe` job writes camera clips and trajectory diagnostics without writing LeRobot data. It accepts only a complete single batch in the original Cup Stacking scene. Keep the phase changes isolated from E1 through E4.

```bash
mkdir -p outputs/coord
.venv/bin/python -m scripts.cup_pipeline.expert_probe outputs/coord/far-starts.json
for seed in 2210 2211 2212; do
    variants=(0 late)
    starts=outputs/coord/far-$seed.json
    options=(--fresh "$seed")
    result=outputs/coord/probe-$seed.csv
    if [[ $seed == 2210 ]]; then
        variants=(0 15 late)
        starts=outputs/coord/far-starts.json
        options=()
        result=outputs/coord/probe-2210-extended.csv
    else
        .venv/bin/python -m scripts.cup_pipeline.expert_probe "$starts" "${options[@]}"
    fi
    runs=()
    for variant in "${variants[@]}"; do
        id="probe_${seed}_${variant}"
        early=0
        delay=0
        if [[ $variant == 15 ]]; then early=15; fi
        if [[ $variant == late ]]; then delay=15; fi
        bash scripts/cup_pipeline/sim.sh record "$id" "$seed" 10 10 probe "$starts" "$early" "$delay"
        runs+=("outputs/runs/$id")
        bash scripts/cup_pipeline/general.sh python -m scripts.cup_trace \
            --audit "outputs/runs/$id/audit.jsonl" --out-dir "outputs/diagnostics/$id" --frames
    done
    .venv/bin/python -m scripts.cup_pipeline.expert_probe "$result" "${options[@]}" --runs "${runs[@]}"
done
```

Treat the first ten positions as an exploratory subset. They were identified after seeing the collection outcomes. The two 10-start batches sample the same subregion using independent seeds. The hand offset is measured on the final open step. The timing check changes the state-machine timeline only. Each clip contains the first and last frames. Success at the end is a training-quality diagnostic and does not change any ACT outcome.

A subsequent [whole-grid check](PROTOCOL.md#whole-grid-timing-check--after-e1-development-during-e3-collection) uses seeds 2213 and 2214. Run `bash scripts/cup_pipeline/grid_probe.sh` once on free GPU 0. Each batch contains all 16 marginal cells of each cup. Results use the same audit and output convention as the earlier fixed-start pairs. All probes use local files and leave the official evaluation code unchanged.

## Development decision and reserved-seed evaluation

The instructions below describe a **new reproduction** on a clean output tree. Keep the original `report/design.json`, the archived measurements and run directories intact. A new fit can yield different model weights and outcomes even when seeds match. For a new study use a separate local decision file. The evaluated data and exact scores of the original study are in [the experiment log](EXPERIMENT_LOG.md).

After E3 development, the shorter horizon E4 uses E3 weights without another fit. The [independent extension](PROTOCOL.md#independent-extension--during-e3-collection-before-e2-development) also needs the earlier probe runs and the separate whole-grid check. Complete the diagnostic commands above first. The two grid batches determine the timing for E5. Read terminal geometry on the two matched sets of 16 each, including every failure. The chosen delay is 15 steps for a tie or gain, otherwise zero.

```bash
bash scripts/cup_pipeline/evaluate.sh e4 dev e3 25
delay=$(bash scripts/cup_pipeline/general.sh python - <<'PY'
from report import evidence as e
from report.timing import timing
g = timing(e.ROOT, e.table, e.read, e.remember, seeds=(2213, 2214))["groups"]
print(15 if g["grid_late"]["terminal"]["successes"] >= g["grid_0"]["terminal"]["successes"] else 0)
PY
)
bash scripts/cup_pipeline/sim.sh live e5 1105 360 4 collect local/cup_e5 100 balanced "$delay"
bash scripts/cup_pipeline/general.sh python scripts/cup_pipeline/collection_evidence.py outputs/runs/e5 datasets/local/cup_e5 --balanced
bash scripts/cup_pipeline/fit.sh e5
bash scripts/cup_pipeline/evaluate.sh e5 dev
bash scripts/cup_pipeline/evaluate.sh e6 dev e5 25
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6
```

The balanced reset is training-only. With no preceding E1 demonstrations its marginal histograms start empty. It adds eight ranks to the sum of marginal ranks per earlier use of the cell pair. This encourages new combinations without requiring that all 256 combinations be physically possible. The remaining rules and limits are described in the protocol. The command records the complete attempted sequence, the timing and the training-only RectLight ranges. The same 100 E5 episodes supply both E5 and E6.

### Matched additions after E5

Check the E5 verification grid. The second feedback round is conditional on at least one blue cell with fewer than two demonstrations. Use the E5 development regions as a frozen reference. Save both independent 50-episode additions before opening the reserved split. The two runs share seed 1107, four slots per batch, the same position proposal sequence, lighting draws and strict acceptance checks. Both use a 288-attempt ceiling. The E8 command transfers 15 steps of retreat time to the descent only in batches targeting under-covered blue cells. The extra controller checks use separate trajectories and never enter ACT.

```bash
reference=outputs/study/e5/dev/regions.csv
bash scripts/cup_pipeline/sim.sh live add_standard 1107 288 4 collect local/cup_standard 50 recovery "$reference" 0
bash scripts/cup_pipeline/assemble.sh e7
bash scripts/cup_pipeline/fit.sh e7
bash scripts/cup_pipeline/sim.sh live add_delayed 1107 288 4 collect local/cup_delayed 50 recovery "$reference" 15
bash scripts/cup_pipeline/assemble.sh e8
bash scripts/cup_pipeline/evaluate.sh e7 dev
bash scripts/cup_pipeline/fit.sh e8
bash scripts/cup_pipeline/evaluate.sh e8 dev
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog dev e1 e2 e3 e4 e5 e6 e7 e8
```

For shorter wall time, the E7 fit may overlap the delayed collection and the E8 fit may overlap E7 evaluation. Run only one simulation and one fit at a time. `assemble.sh` compares the saved grid with E5's current development grid, replays the position proposals, checks each of the 600 phase labels per attempt and recomputes all light draws, including unsuccessful attempts. It appends the successes to an immutable copy of E5. Both fits use 150 episodes, 89,250 frames and the original 20,000 updates. Allow at least 154 GiB of available RAM for the image cache alone. The two additions can overlap because their proposal streams are matched. The report counts shared trajectory hashes and verifies the common prefix of complete rounds. Neither addition may duplicate any trajectory in the same training set.

### Development repeatability diagnostic

The original E7 development launch logged a camera frame discard. We kept its original outputs, repeated the first eight starts once and then specified the [same check for all eight configurations](PROTOCOL.md#repeatability-check--after-e7-development-and-before-e8-development). These are descriptive checks on development data only. The selection program never reads the repeated evaluations.

On a fresh output tree with all original development trials available, run the following command on GPU 0. On this checkout, E7 was run first with the equivalent command in the [experiment log](EXPERIMENT_LOG.md#separate-e7-repeat--205734205909). Keep those existing results.

```bash
bash scripts/cup_pipeline/repeat.sh e7 e1 e2 e3 e4 e5 e6 e8
```

The script checks the source checkpoint, keeps the same camera, weights and action interval, and launches one new eight-slot round per configuration. Each pair of logs must agree on all initial factors, the instruction, evaluation source and execution flags other than the local copy path and number of trials. The E1 and E2 collection wrappers predate additions to the training sampler. Their actual rollout commands and simulator sources match. We verified their previously unlisted `scene_factors.py` hashes against the two original Git revisions. No logged pose or light value is overwritten.

See `outputs/coord/<id>-framecheck.json` for original and repeat outcomes, first observed coordinate differences and decoded frame comparisons. Recordings sample one frame per five control steps and stop before the reset image. Video differences depend on rendering and compression. They do not identify where nondeterminism first arose. The evidence build rechecks every pair from its original logs and clips.

### Selection and testing

Before opening the reserved split, run the selection check once. It rechecks all six sources, all four merges, hashes, light draws for every recorded frame, the paired controller check, completed training runs, development cohorts and pairwise factors. The choice uses only the number of development hits and the predeclared tie rule. Our original decision uses `report/design.json`. The following commands write a separate one for a new run. Keep the environment variable set across the commands and any new tmux sessions. No part of the final test is used to change the selection.

```bash
export CUP_DESIGN="$PWD/outputs/study/new-design.json"
bash scripts/cup_pipeline/general.sh python report/selection.py freeze --selection "$CUP_DESIGN"
bash scripts/cup_pipeline/evaluate.sh e1 final
bash scripts/cup_pipeline/evaluate.sh e2 final
bash scripts/cup_pipeline/evaluate.sh e3 final
bash scripts/cup_pipeline/evaluate.sh e4 final e3 25
bash scripts/cup_pipeline/evaluate.sh e5 final
bash scripts/cup_pipeline/evaluate.sh e6 final e5 25
bash scripts/cup_pipeline/evaluate.sh e7 final
bash scripts/cup_pipeline/evaluate.sh e8 final
bash scripts/cup_pipeline/general.sh python report/selection.py pair-final --selection "$CUP_DESIGN"
bash scripts/cup_pipeline/general.sh python -m scripts.cup_pipeline.trial_catalog final e1 e2 e3 e4 e5 e6 e7 e8
```

Each call for the final split checks that the requested model, horizon, weights and all original development logs match the decision. It then runs 100 episodes in eight slots, with four active slots in the last round. The evaluator supplies a 20-second limit at 60 Hz and uses episode IDs to reset pose, light and text. The comparison checks the logged factors for equality. `outputs/study/pairs/<split>/<left>-vs-<right>/` stores the paired counts. Each dataset has its own coverage groups. Inside and outside rates from two different training sets can have different denominators, so compare the fixed subsets and raw paired changes as well.

### Independent checks on the raw recordings

The two read-only commands below use the local Parquet files, initial positions, native rollout logs, per-step camera audit and comparison snapshots. They need PyArrow and the standard library. They work without Isaac Sim or a GPU. Use the same `CUP_DESIGN` as for the study, or leave it unset for the original runs.

```bash
.venv/bin/python -m report.check_raw dev
.venv/bin/python -m report.check_raw final
```

Each output row gives the policy, split, counted control steps, official hits and trials, and the two coverage denominators. To check one finished policy while another is still running, append its ID, for example `final e3`. E1 must exist as the reference. The check requires all eight slots in the run header and counts only assigned episodes in the last batch.

The check rebuilds the two pose grids and the light grid from the first recorded Parquet frames using exact fractions for the bin edges. It compares membership by episode with both official comparisons, verifies the conditions shared across policies and checks for exact repeats of the four XY coordinates across training, development and testing. Different coordinates may still be close. It follows every step until the first valid offset or the 1,200-step timeout, including the sample before automatic reset. Agreement checks the recorded evidence against the official verdict. It cannot confirm release or subsequent stability.

## Rebuild the English report

The report source is in [report/](../report/). Reuse the general environment plus the two PDF libraries in project-local `outputs/report_deps`. For a fresh machine, install those two packages there once. The command does not modify system Python. Rendering uses Liberation fonts under `/usr/share/fonts/truetype/liberation` and Poppler's `pdftoppm` on the lab host. Use the same fonts and rendering versions when comparing bytes.

```bash
export PATH="$HOME/.local/share/phyai-tools/bin:$PATH"
uv pip install --python .venv/bin/python --target outputs/report_deps --no-deps reportlab==4.4.5 pypdf==6.4.0
bash report/make.sh typeset
```

The default typesetting path reads the verified measurement export, the English interpretation, the team and resource record, the matched-trial metadata and the vector figures. It writes `report.pdf`, the flat local ZIP in `outputs/submission/` and a separate `checks.json`. Checks cover page count, seven ordered headings and bookmarks, extractable text, links, displayed scores, weight and data hashes, TODO markers, archive contents and CRC. Every preview page is rasterized from the checked PDF. The loopback service can then display the pages and serve the exact PDF and ZIP. No resource is pushed or published.

The preview step regenerates the aggregate CSVs in a temporary directory from `report/facts.json` and compares them with the saved tables before replacing the local preview. The [report page](http://127.0.0.1:8765/report) serves each verified table separately with a fixed filename. To repair a stale set of summaries from the original measured facts, run `.venv/bin/python -m report.tables report/facts.json report/tables` before typesetting.

To regenerate numerical evidence from the lab logs and checkpoints, run the following on the reserved comparison after all evaluations finish. These commands write new report inputs. Use a separate checkout if reproducing a new run. Leave `CUP_DESIGN` unset for the original selection file. The task image derives from a separate 30 Hz camera recording of seed 73. A reproduction without that recording can use the original tracked figure and its source fingerprint. The remaining figures require the archived .rrd, Parquet data, evaluation clips and trajectories. Every generated chart has a PDF and a 300 dpi PNG. The [result tables](../report/tables/README.md) give the individual cell rates and intervals, including empty cells, in a format readable by Windows spreadsheets.

```bash
bash report/make.sh evidence
# Review interpretation.json and any numeric prose against the regenerated results.
bash report/make.sh typeset
python3 -m scripts.cup_pipeline.replay
```

`bash report/make.sh full` combines evidence generation and typesetting when the interpretation already matches the archived experiment. The original measured facts and curated English commentary are separate. Commentary cannot override an exported metric. The replay command selects the first held-out improvement over E1 if there is one, or a documented fallback, and preserves the original camera frames. Development clips remain in the original run directories. The illustrated example uses the same start for E1, E3 and E8. [Episode 8](http://127.0.0.1:8765/trials#final/e3/e8/8) demonstrates why a policy can lead on the complete split yet fail on a start that another policy solves.

### Check the original draft

On 20 December 2026 a fresh `full` build reproduced the 34 checked files, including the PDF, ZIP, raw measurement summary, chart metadata, charts and tables. The script reads archived evidence without retraining. For a lightweight check from a clean checkout of this report, save the tracked hashes before rebuilding. Ensure the two PDF libraries, fonts and Poppler above are available. Keep the default draft credits for the comparison. The ZIP has a fixed timestamp.

```bash
(
    set -eu
    manifest=$(mktemp)
    trap 'unlink "$manifest"' EXIT
    sha256sum report.pdf report/facts.json report/figures/*.pdf report/figures/*.png report/figures/*.json report/tables/*.csv >"$manifest"
    bash report/make.sh typeset
    sha256sum -c "$manifest"
    echo '9cbff03bb0f0ad3c8cf6a8d732a011005718b1f878806c10699a0ff48963f5c6  outputs/submission/TODO_cp.zip' | sha256sum -c -
)
```

### Complete student and publication details

The current team fields are deliberately pending. Add only confirmed student names, shares and work descriptions to `report/credits.json`. Confirm the publication URLs, revisions, permissions and institutional requirements separately. The packager uses `TODO_cp.zip` while the group ID is unknown. The archive has only `report.pdf` in its root. The course allows an additional `video.mp4` only if the institution requires it. The current report-only packager does not add video.

Each confirmed member record uses `name`, `work` and numeric `share`. Dataset records are keyed by E1, E2, E3, E5, E7 and E8 in lowercase. Each dataset and the E8 checkpoint record needs its own HTTPS `url` and immutable `revision`. Set `published_commit` to the public fork commit only after publication and `verified_public_access` to true only after checking anonymous access. The last page wraps names and responsibilities and places each dataset link in its own table row. Run `bash report/make.sh typeset` again after changes. Check page 15 before submission. The original draft hashes no longer apply after any content changes.
