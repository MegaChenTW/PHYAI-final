# Remote Operations (sanitized copy)

This is a sanitized copy of the local operations notes for the harness / future
sessions. Secrets, SSH host/port, and account credentials are intentionally
omitted; see the local workspace notes (outside the repo) for connection details.

## 1. Background collection watchdog

- Remote repo: `~/physical-ai26-course-project`.
- Generic watchdog: `~/watchdog/watch_job.sh <name> <job_log> <done_file> <status_file> [pid|pattern] [attempt_log]`.
- Behavior (every 30 s by default):
  - Atomically writes status (`TIME`, `STATE`, `PID`, `PID_ALIVE`, `LOG_AGE_SEC`,
    `PROGRESS`, `LAST_LINE`, `ATTEMPT_ROWS`, `EXIT_LINE`, ...).
  - If job log has a line starting with `EXIT=`: writes `.done` with last 20 log
    lines and attempt-row count, then exits.
  - If the process is dead and log has not changed for 5 minutes with no `EXIT=`
    line: writes `.done` marked `STALLED/MISSING_PID`.
  - Read-only with respect to the supervised job; never kills or restarts it.
- Current job: `collection_evalaligned_v1`
  - Log: `~/collection_logs/collection_evalaligned_v1.log`
  - Done: `~/collection_logs/collection_evalaligned_v1.done`
  - Status: `~/collection_logs/collection_evalaligned_v1.status`
  - Attempt log: `~/physical-ai26-course-project/outputs/datagen/collection_evalaligned_v1.jsonl`
  - Dataset: `datasets/mega-chen/cup-stack-eval-v1` (HF dataset repo `mega-chen/cup-stack-eval-v1`).
- Local wait helper (outside repo): `course/wait_for_done.sh` polls the remote
  `.done` file, retries on SSH failures, prints the done content to stdout, and
  exits 0. `--timeout N` returns exit 124 if the sentinel is not present in time.
  Run it in the background to avoid tool/tool-timeout issues.

## 2. GlowsAI instance release (do not execute without explicit confirmation)

- **Release is irreversible**: the platform reclaims resources, stops billing,
  status becomes Released/Terminated, and the instance disk is cleared.
- **Poweroff/shutdown inside the VM is not release**; it only stops the guest
  OS and does not release the platform instance.
- Official flow: Glows.ai Team console -> My Instance -> target instance ->
  `Release` -> confirmation `Stop & Release` -> verify status is Terminated.
  Take a Snapshot first only if the environment must be preserved (snapshot
  pauses the instance and storage may be billed).
- Team HTTP API (from existing local notes, not re-executed):
  - Login `POST https://a.glows.ai/api/login` with `scope: 1` using account
    credentials from local env (never commit/print).
  - List `GET https://a.glows.ai/api/instances` and match the unique `resID`.
  - Release `DELETE https://a.glows.ai/api/instance?id=<node_id>` with a Bearer
    token; only works for the member's own instance. SDK API is for SDK-created
    instances only. Never use it for this web-created instance.
- Before release: confirm sentinel `STATUS=DONE`, dataset/checkpoint uploads
  and revision hashes recorded, code pushed, no other jobs/VNC sessions needed,
  and the target is the correct instance.

## 3. HF upload summary

- HF account: `mega-chen`. Token stays in local `.env` (never printed or
  committed).
- Remote HF CLI: `~/physical-ai26-course-project/.venv/bin/hf` (huggingface_hub
  0.35.x). Log in via token over SSH stdin:
  `ssh ... 'read -r T; ~/physical-ai26-course-project/.venv/bin/hf auth login --token "$T"; unset T'`.
- Upload dataset:
  `hf upload mega-chen/cup-stack-eval-v1 datasets/mega-chen/cup-stack-eval-v1 . --repo-type dataset`.
- Upload model checkpoint:
  `hf upload mega-chen/<policy_name> outputs/train/<job>/checkpoints/last/pretrained_model . --repo-type model`.
- Verify public anonymously: query `https://huggingface.co/api/datasets/<repo>`
  for `private=false`, then test download with a fresh `HF_HOME` and token env
  unset. Record the `sha` revision from the API in the report/README/cards.
- External baseline `etracs14/phyai26-cs` revision
  `95cfff3244942e420df04803f393ba3a6d5db872` must be cited as third-party data,
  distinct from our `mega-chen/...` data.
