# Cup Stacking with ACT

**Scope** · Entry Level, Fall 2026. Source of requirements: Course Project, pp. 11–21. See [quick start](QUICKSTART.md), [experiment log](EXPERIMENT_LOG.md) and [reproduction](REPRODUCE.md). All times are Asia/Taipei unless noted.

## Responsibilities and constraints

Orca run `run_059ac62e47fa` on host `ai`. The coordinator owns GPU scheduling, experiments, review and integration. A (cup-a) owns camera and trace hooks, B (cup-b) owns ACT and reload, C (cup-c) owns VB-POSE verification and comparisons, D (cup-d) owns local transport and Windows instructions. These are software tasks only. All four initial handoffs, the A/D integration review, the A trace analysis and the C merge tool have been delivered and reviewed. The student contribution breakdown is pending. The course repository is read-only. Local fork remote is MegaChenTW/PHYAI-final. No uploads, publication, push or submission authorized.

## Milestones

- **P0 verified** · Ubuntu 24.04, 24 cores / 48 threads, 503 GiB RAM. 244 GiB free on a 97% full shared volume at intake. Two initially idle RTX PRO 6000 Blackwell Max-Q GPUs, 97,887 MiB each. Driver 580.196.07. No existing course dataset or checkpoint found in this checkout. Preserve pre-existing edits to scripts/install_sim_host.sh and scripts/sim_env.sh.
- **P1 verified on Windows Orca** · Official scripted controller. Saved Win32 Electron screenshots in `outputs/coord/orca-shot{,2,3}.jpg`, server log in `outputs/coord/first.log`, NVENC video in `outputs/coord/state-machine-seed73.mp4`. Camera delivery via loopback HTTP through the Orca/SSH connection. No raw WebRTC listener. Three completed attempts met the public position test, then the preview stopped during attempt four to start recording. No ACT score inferred.
- **P2 verified** · Seven of eight demonstrations, both poses covered 2/16 grids each, 10-step GPU ACT reload and two official 20-second timeouts. Comparison, videos and logs archived. See outputs/p2/compare/report.md. Windows ACT evidence at outputs/coord/orca-shot-act.jpg.
- **P3 verified** · Six 20,000-step ACT fits passed reload. Eight configurations completed 32 development and 100 reserved trials each, with 15 matched comparisons per split. The [development decision](../report/design.json) locked E3 with 100 actions per query before opening seed 95173. No held-out outcomes were used to tune a model. The independent pose, lighting and first-hit audit matched all 1,056 trial verdicts.
- **P4 local draft verified** · The [English PDF](../report.pdf) has seven ordered sections and 15 pages. The [Windows report viewer](http://127.0.0.1:8765/report) serves the PDF, a flat [draft ZIP](http://127.0.0.1:8765/report.zip) and [six result tables](../report/tables/README.md). The complete offline rebuild reproduced all 34 checked files byte for byte. Student credits, group ID, institutional instructions and public artifact links remain pending. The archive is not ready to submit.

## Development outcomes

The same 32 starting configurations use seed 4107 and eight slots. In and out refer to each training set's own VB-POSE coverage. The [trial viewer](http://127.0.0.1:8765/trials#dev) can also compare both policies on the same subset. The grouped rates include Wilson intervals in the viewer.

| ID | Training data | Actions per query | Overall | Inside | Outside |
| --- | --- | ---: | ---: | ---: | ---: |
| E1 | 50 original, 72 attempts | 100 | 3/32 | 2/3 | 1/29 |
| E2 | E1 plus 50 random, 76 extra attempts | 100 | 6/32 | 4/26 | 2/6 |
| E3 | E1 plus 50 targeted, 132 extra attempts | 100 | 15/32 | 13/27 | 2/5 |
| E4 | E3 weights | 25 | 9/32 | 8/27 | 1/5 |
| E5 | 100 broad starts, 292 attempts | 100 | 7/32 | 6/22 | 1/10 |
| E6 | E5 weights | 25 | 9/32 | 6/22 | 3/10 |
| E7 | E5 plus 50, original timing, 116 extra attempts | 100 | 10/32 | 8/29 | 2/3 |
| E8 | E5 plus 50, delay on blue gaps, 80 extra attempts | 100 | 14/32 | 14/32 | N/A |

E2, E3 and E5 each cover 13/16 blue and 15/16 pink cells. They differ in cell membership, density and joint coverage. E5 contains 100 different cell pairs and satisfies the nine lighting requirements. The whole-grid script probe produced 19/32 terminal hits for the original schedule and 17/32 for the delay, so E5 used the original timing. E8 restricts the delay to under-covered blue positions.

E7 added 50/116 successes to E5 with the original timing. It covered 14/16 blue, 16/16 pink and 9/9 lighting cells. E8 added 50/80 to E5 with a 15-step delay limited to blue-gap batches. Both training sets have 150 demonstrations and share 131 trajectories. See [the experiment log](EXPERIMENT_LOG.md) for the collection check and its limitations.

## Held-out results

The development decision was committed in `12ef2bc` before opening seed 95173. Every row uses the same 100 starts and the official 20-second limit. The confidence intervals are 95% Wilson intervals on the overall hit rate. The last two columns use the training set of each policy. They can contain different trials.

| Policy | Hits | 95% interval | Inside | Outside |
| --- | ---: | ---: | ---: | ---: |
| E1 original | 2/100 | 0.6–7.0% | 1/3 | 1/97 |
| E2 random | 13/100 | 7.8–21.0% | 12/73 | 1/27 |
| E3 targeted | 18/100 | 11.7–26.7% | 15/67 | 3/33 |
| E4 shorter | 10/100 | 5.5–17.4% | 8/67 | 2/33 |
| E5 balanced | 21/100 | 14.2–30.0% | 20/80 | 1/20 |
| E6 shorter | 21/100 | 14.2–30.0% | 18/80 | 3/20 |
| E7 control | 27/100 | 19.3–36.4% | 26/85 | 1/15 |
| E8 delayed | 31/100 | 22.8–40.6% | 31/100 | N/A |

E3 turned 17 E1 failures into hits and lost one E1 hit. The paired change was +16 percentage points (bootstrap range +9 to +24). On the 64 starts outside E1 coverage and inside E3 coverage, E1 scored zero and E3 scored 13. At equal training size E3 gained 13 and lost eight versus E2 (+5 points, −4 to +14). The data do not establish a consistent advantage of targeting over random additions.

Watch [the original policy](http://127.0.0.1:8765/recordings#baseline) and [the selected policy](http://127.0.0.1:8765/recordings#selected) on held-out episode 8. E3 first met all three pose conditions at 8.90 s. An [alignment failure](http://127.0.0.1:8765/recordings#failure) shows E3 on episode 4. The official outcome captures the first valid position, without a release or stability requirement.

## Access and remaining decisions

| Checkpoint | Local path | Reason to use it |
| --- | --- | --- |
| E3 | `outputs/train/e3/lerobot/checkpoints/020000/pretrained_model` | Selected on development (15/32). Default for `watch act`. |
| E8 | `outputs/train/e8/lerobot/checkpoints/020000/pretrained_model` | Highest observed held-out score (31/100). Use `watch act --policy e8`. |

E8 gained 12 and lost eight against E7 (+4 points, paired range −5 to +13). Both used 150 demonstrations. In the [15 starts outside E7 and inside E8](http://127.0.0.1:8765/trials#final/e7/e8/19?pose=bOnly) the score changed from 1/15 to 7/15. Different demonstrations and gripper timing limit causal interpretation. In 29 E8 hits, the fingers were at most 60 mm apart at termination. The reported 31 hits cannot certify 31 stable releases.

All 11 native Orca tasks were reviewed. The general suite passed 365 tests with seven torchvision deprecation warnings. The Chrome test passed on the same revision. The Windows viewer played the live script, ACT and the matched [E1/E3](http://127.0.0.1:8765/trials#final/e1/e3/8) and [E7/E8](http://127.0.0.1:8765/trials#final/e7/e8/19?pose=bOnly) clips. The [camera page](http://127.0.0.1:8765/) shows commands to start a new run when idle. See [quick start](QUICKSTART.md) and [the protocol](PROTOCOL.md).

On 20 December, GitHub's repository API and unauthenticated access both returned HTTP 404 for the configured fork. The public upstream, ACT paper, LeRobot project and visualizer returned HTTP 200. The check is saved in `outputs/coord/reference-links.txt`. A 404 alone cannot distinguish a private repository from a missing or renamed one. No change was made to remote visibility. Public versions of this work remain pending approval. Group details, contributions, the submission deadline and any presentation requirement remain deferred. The next step after these are confirmed and public access is approved is to verify the actual published revisions, complete `report/credits.json` and rebuild the package.
