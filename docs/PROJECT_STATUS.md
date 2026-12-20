# Cup Stacking with ACT

**Scope** · Entry Level, Fall 2026. Source of requirements: Course Project, pp. 11–21. See [quick start](QUICKSTART.md), [experiment log](EXPERIMENT_LOG.md) and [reproduction](REPRODUCE.md). All times are Asia/Taipei unless noted.

## Responsibilities and constraints

Orca run `run_059ac62e47fa` on host `ai`. The coordinator owns GPU scheduling, experiments, review and integration. A (cup-a) owns camera and trace hooks, B (cup-b) owns ACT and reload, C (cup-c) owns VB-POSE verification and comparisons, D (cup-d) owns local transport and Windows instructions. These are software tasks only. All four initial handoffs, the A/D integration review, the A trace analysis and the C merge tool have been delivered and reviewed. The student contribution breakdown is pending. The course repository is read-only. Local fork remote is MegaChenTW/PHYAI-final. No uploads, publication, push or submission authorized.

## Milestones

- **P0 verified** · Ubuntu 24.04, 24 cores / 48 threads, 503 GiB RAM. 244 GiB free on a 97% full shared volume at intake. Two initially idle RTX PRO 6000 Blackwell Max-Q GPUs, 97,887 MiB each. Driver 580.196.07. No existing course dataset or checkpoint found in this checkout. Preserve pre-existing edits to scripts/install_sim_host.sh and scripts/sim_env.sh.
- **P1 verified on Windows Orca** · Official scripted controller. Saved Win32 Electron screenshots in `outputs/coord/orca-shot{,2,3}.jpg`, server log in `outputs/coord/first.log`, NVENC video in `outputs/coord/state-machine-seed73.mp4`. Camera delivery via loopback HTTP through the Orca/SSH connection. No raw WebRTC listener. Three completed attempts met the public position test, then the preview stopped during attempt four to start recording. No ACT score inferred.
- **P2 verified** · Seven of eight demonstrations, both poses covered 2/16 grids each, 10-step GPU ACT reload and two official 20-second timeouts. Comparison, videos and logs archived. See outputs/p2/compare/report.md. Windows ACT evidence at outputs/coord/orca-shot-act.jpg.
- **P3 in progress** · E1 data verified, 50/72 attempts saved, 29,750 frames. Original VB-POSE coverage is 5/16 blue and 3/16 pink. Seven lighting cells miss the minimum. E1 training passed the first two checkpoints. The E2 random addition saved 50/76 attempts. The combined 100 episodes passed all 200 LeRobot boundary checks. E3 awaits E1 development results. Seed 95173 is reserved for final testing. No model selected yet. The auxiliary expert timing check does not train a policy.
- **P4 in progress** · English report requires seven ordered sections and at most 15 pages including appendices and references. Preserve official visualizer evidence, training curves, coverage and violations, per-trial results, screenshots, before/after comparisons and limitations. Leave group ID, contributions, institution-specific requirements and public links pending. ZIP root must contain report.pdf and only if required video.mp4.

## Access and remaining decisions

The Windows browser played both camera recordings and returned to the live stream. See [streaming evidence](STREAMING.md). On 20 December, GitHub's repository API and unauthenticated access both returned HTTP 404 for the configured fork. The public upstream, ACT paper, LeRobot project and visualizer returned HTTP 200. The check is saved in `outputs/coord/reference-links.txt`. A 404 alone cannot distinguish a private repository from a missing or renamed one. No change was made to remote visibility. Public versions of this work remain pending approval. Group details and any presentation requirement remain deferred at the user's request.
