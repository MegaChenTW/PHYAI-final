# Cup Stacking with ACT

**Scope** · Entry Level, Fall 2026. Source of requirements: Course Project, pp. 11–21. See [quick start](QUICKSTART.md), [experiment log](EXPERIMENT_LOG.md) and [reproduction](REPRODUCE.md). All times are Asia/Taipei unless noted.

## Responsibilities and constraints

Orca run `run_059ac62e47fa` on host `ai`. The coordinator owns GPU scheduling, experiments, review and integration. A (cup-a) owns camera and trace hooks, B (cup-b) owns ACT and reload, C (cup-c) owns VB-POSE verification and comparisons, D (cup-d) owns local transport and Windows instructions. These are software tasks only. All four initial handoffs, the A/D integration review, the A trace analysis and the C merge tool have been delivered and reviewed. The student contribution breakdown is pending. The course repository is read-only. Local fork remote is MegaChenTW/PHYAI-final. No uploads, publication, push or submission authorized.

## Milestones

- **P0 verified** · Ubuntu 24.04, 24 cores / 48 threads, 503 GiB RAM. 244 GiB free on a 97% full shared volume at intake. Two initially idle RTX PRO 6000 Blackwell Max-Q GPUs, 97,887 MiB each. Driver 580.196.07. No existing course dataset or checkpoint found in this checkout. Preserve pre-existing edits to scripts/install_sim_host.sh and scripts/sim_env.sh.
- **P1 verified on Windows Orca** · Official scripted controller. Saved Win32 Electron screenshots in `outputs/coord/orca-shot{,2,3}.jpg`, server log in `outputs/coord/first.log`, NVENC video in `outputs/coord/state-machine-seed73.mp4`. Camera delivery via loopback HTTP through the Orca/SSH connection. No raw WebRTC listener. Three completed attempts met the public position test, then the preview stopped during attempt four to start recording. No ACT score inferred.
- **P2 verified** · Seven of eight demonstrations, both poses covered 2/16 grids each, 10-step GPU ACT reload and two official 20-second timeouts. Comparison, videos and logs archived. See outputs/p2/compare/report.md. Windows ACT evidence at outputs/coord/orca-shot-act.jpg.
- **P3 in progress** · Five independent 20,000-step fits have passed their reloads. E7 reached 10/32 in development. GPU 1 is training E8. E8 is the first dataset to satisfy 16/16 blue, 16/16 pink and 9/9 lighting cells. Both additions used seed 1107. The delayed controller improved terminal placements on 28 matched blue gaps from 4 to 19, while both versions scored 31/52 on the other starts. No script probes or preview scores enter ACT testing. A separate development repeatability check is in progress. Seed 95173 remains reserved.
- **P4 in progress** · English report requires seven ordered sections and at most 15 pages including appendices and references. Preserve official visualizer evidence, training curves, coverage and violations, per-trial results, screenshots, before/after comparisons and limitations. Leave group ID, contributions, institution-specific requirements and public links pending. ZIP root must contain report.pdf and only if required video.mp4.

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

E2, E3 and E5 each cover 13/16 blue and 15/16 pink cells. They differ in cell membership, density and joint coverage. E5 contains 100 different cell pairs and satisfies the nine lighting requirements. The whole-grid script probe produced 19/32 terminal hits for the original schedule and 17/32 for the delay, so E5 used the original timing. E8 restricts the delay to under-covered blue positions.

E7 added 50/116 successes to E5 with the original timing. It covered 14/16 blue, 16/16 pink and 9/9 lighting cells. E8 added 50/80 to E5 with a 15-step delay limited to blue-gap batches. Both training sets have 150 demonstrations and share 131 trajectories. See [the experiment log](EXPERIMENT_LOG.md) for the collection check and its limitations.

## Access and remaining decisions

The current development leader is `outputs/train/e3/lerobot/checkpoints/020000/pretrained_model`. It gained twelve placements and lost none relative to E1. Versus E2 it gained eleven and lost two. The [Windows trial viewer](http://127.0.0.1:8765/trials) played the official E1 development clips. See `outputs/coord/win-trials-e1.jpg`. E1 through E4 form the primary comparison. The E5 collection, E6 horizon comparison and E7/E8 feedback round are specified in [the protocol](PROTOCOL.md). All eleven native Orca tasks have been reviewed, including the D viewer follow-ups and C's 100-episode prefix support. The report viewer passed its CPU tests and awaits the final checked PDF.

The Windows browser played both camera recordings and returned to the live stream. A fresh Win32 connection at 20:50 showed three scripted successes and switched to the E7 ACT camera without reloading. See [streaming evidence](STREAMING.md). On 20 December, GitHub's repository API and unauthenticated access both returned HTTP 404 for the configured fork. The public upstream, ACT paper, LeRobot project and visualizer returned HTTP 200. The check is saved in `outputs/coord/reference-links.txt`. A 404 alone cannot distinguish a private repository from a missing or renamed one. No change was made to remote visibility. Public versions of this work remain pending approval. Group details and any presentation requirement remain deferred at the user's request.
