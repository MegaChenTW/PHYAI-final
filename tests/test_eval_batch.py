"""CPU-only tests for ``scripts/ops/eval_batch.py``.

Standard library + pytest only; no Isaac Sim, GPU, or real rollout.  Fake
rollout scripts and a fake ``.venv/bin/python`` stand in for the simulator and
``store.py``.  ``--no-sim-env`` is used except in the one test that checks the
default ``sim_env.sh`` sourcing path.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BATCH_PATH = REPO_ROOT / "scripts" / "ops" / "eval_batch.py"

_spec = importlib.util.spec_from_file_location("eval_batch_under_test", BATCH_PATH)
eb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eb)

FAKE_ROLLOUT = r'''#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]


def get(flag, default=None):
    if flag in args:
        idx = args.index(flag)
        return args[idx + 1] if idx + 1 < len(args) else default
    for item in args:
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return default


print("FAKE_ARGV=" + json.dumps(args), flush=True)
print("FAKE_SIM_ENV=" + os.environ.get("EVAL_BATCH_TEST_SOURCED", ""), flush=True)
launch_log = os.environ.get("FAKE_LAUNCH_LOG")
if launch_log:
    with open(launch_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\n")

mode = os.environ.get("FAKE_MODE", "ok")
rounds = int(get("--eval_rounds", "1"))

if mode == "fail":
    print("simulated failure output", flush=True)
    print("simulated failure stderr", file=sys.stderr, flush=True)
    sys.exit(3)

if mode == "nofile":
    sys.exit(0)

if mode == "sleep":
    print("[rollout] fake sleeping", flush=True)
    time.sleep(30)
    sys.exit(0)

out_dir = Path("outputs") / "rollout"
out_dir.mkdir(parents=True, exist_ok=True)


def stamp():
    return time.strftime("%Y%m%d-%H%M%S", time.localtime())


def episode_lines(count, *, aborted_last=False):
    lines = [json.dumps({"type": "header", "version": 1, "task": get("--task"), "seed": int(get("--seed", "0"))})]
    for i in range(count):
        status = "succeeded" if i % 2 == 0 else "failed"
        if aborted_last and i == count - 1:
            status = "aborted"
        lines.append(json.dumps({"type": "episode", "episode": i, "status": status, "factors": {}}))
    return lines


if mode == "multifile":
    for suffix in ("a", "b"):
        path = out_dir / f"{stamp()}-{suffix}.jsonl"
        path.write_text("\n".join(episode_lines(rounds)) + "\n", encoding="utf-8")
    sys.exit(0)

if mode in ("modify_existing", "timeout_modify"):
    modify_path = os.environ.get("FAKE_MODIFY_EXISTING")
    if modify_path:
        with open(modify_path, "a", encoding="utf-8") as handle:
            handle.write('{"type":"tampered"}\n')
    sys.exit(0)

path = out_dir / f"{stamp()}.jsonl"
if mode == "noheader":
    lines = [json.dumps({"type": "episode", "episode": i, "status": "succeeded", "factors": {}}) for i in range(rounds)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)
if mode == "badstatus":
    lines = [json.dumps({"type": "header", "version": 1})]
    for i in range(rounds):
        lines.append(json.dumps({"type": "episode", "episode": i, "status": "weird", "factors": {}}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)
if mode == "extra":
    path.write_text("\n".join(episode_lines(rounds + 2)) + "\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)
if mode == "badjson":
    path.write_text("this is not JSON\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)
if mode == "short":
    path.write_text(json.dumps({"type": "header", "version": 1}) + "\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)
if mode == "aborted":
    path.write_text("\n".join(episode_lines(rounds, aborted_last=True)) + "\n", encoding="utf-8")
    print("[rollout] per-episode log: " + str(path), flush=True)
    sys.exit(0)

path.write_text("\n".join(episode_lines(rounds)) + "\n", encoding="utf-8")
print(f"[Evaluation] fake done: {rounds} rounds", flush=True)
print("[rollout] per-episode log: " + str(path), flush=True)
sys.exit(0)
'''

FAKE_COMPARE = r'''#!{python}
import json
import os
import sys

args = sys.argv[1:]
print("FAKE_COMPARE_ARGS=" + json.dumps(args), flush=True)
print("[compare] sample comparison output", flush=True)
capture = os.environ.get("FAKE_COMPARE_CAPTURE")
if capture:
    with open(capture, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\n")
if os.environ.get("FAKE_COMPARE_STDERR"):
    print("fake compare stderr", file=sys.stderr, flush=True)
sys.exit(int(os.environ.get("FAKE_COMPARE_RC", "0")))
'''


def _make_repo(tmp_path: Path, *, with_compare: bool = False, with_sim_env: bool = False) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    scripts = repo / "scripts"
    (scripts / "ops").mkdir(parents=True)
    (scripts / "rollout.py").write_text(FAKE_ROLLOUT, encoding="utf-8")
    (scripts / "ops" / "rollout_capture.py").write_text(FAKE_ROLLOUT, encoding="utf-8")
    if with_sim_env:
        (scripts / "sim_env.sh").write_text("export EVAL_BATCH_TEST_SOURCED=1\n", encoding="utf-8")

    eval_dir = repo / "eval"
    eval_dir.mkdir()
    for name in (
        "cup_stacking_eval.py",
        "cup_stacking_lighting_eval.py",
        "cup_stacking_widepos_eval.py",
    ):
        (eval_dir / name).write_text("# fake eval file\n", encoding="utf-8")

    ckpt = repo / "outputs" / "train" / "checkpoints" / "v1" / "pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}\n", encoding="utf-8")

    specs = repo / "my_specs"
    specs.mkdir()
    for name in ("image_augmentation.ttl", "object_pose.ttl", "object_property.ttl"):
        (specs / name).write_text("# fake spec\n", encoding="utf-8")

    if with_compare:
        (repo / "stores" / "cup-stack-eval-v1").mkdir(parents=True)
        venv_bin = repo / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        fake_python = venv_bin / "python"
        fake_python.write_text(FAKE_COMPARE.format(python=sys.executable), encoding="utf-8")
        fake_python.chmod(0o755)
    return repo


def _base_run(tag: str, **overrides) -> dict:
    run = {
        "tag": tag,
        "script": "scripts/rollout.py",
        "task": "eval/cup_stacking_eval.py",
        "policy_type": "lerobot-act",
        "checkpoint": "outputs/train/checkpoints/v1/pretrained_model",
        "seed": 42,
        "rounds": 4,
        "num_envs": 1,
    }
    run.update(overrides)
    return run


def _write_plan(repo: Path, runs: list[dict], *, version=1) -> Path:
    path = repo / "plan.json"
    path.write_text(json.dumps({"version": version, "runs": runs}, indent=2), encoding="utf-8")
    return path


def _env_with_python_shim(repo: Path, extra: dict | None = None) -> dict[str, str]:
    bin_dir = repo.parent / (repo.name + "_test_bin")
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "python"
    if not shim.exists():
        shim.symlink_to(sys.executable)
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    if extra:
        env.update(extra)
    return env


def _run_batch(
    repo: Path,
    plan: Path,
    *extra: str,
    env_extra: dict | None = None,
    no_sim_env: bool = True,
):
    cmd = [
        sys.executable,
        str(BATCH_PATH),
        "--plan",
        str(plan),
        "--repo-root",
        str(repo),
        "--out-root",
        "outputs/eval_batch",
    ]
    if no_sim_env:
        cmd.append("--no-sim-env")
    cmd.extend(extra)
    return __import__("subprocess").run(
        cmd,
        cwd=str(repo),
        env=_env_with_python_shim(repo, env_extra),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _launch_lines(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_successful_run_records_meta_and_copies_jsonl(tmp_path: Path):
    repo = _make_repo(tmp_path)
    old_log = repo / "outputs" / "rollout" / "20200101-000000.jsonl"
    old_log.parent.mkdir(parents=True)
    old_log.write_text('{"type":"header"}\n', encoding="utf-8")
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(repo, [_base_run("A_ok", rounds=4)])

    proc = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert proc.returncode == 0, proc.stderr + proc.stdout

    out_root = repo / "outputs" / "eval_batch"
    meta_path = out_root / "meta" / "A_ok.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["tag"] == "A_ok"
    assert meta["status"] == "succeeded"
    assert meta["returncode"] == 0
    assert meta["error"] is None
    assert meta["warnings"] == []
    assert meta["episode_count"] == 4
    assert meta["episodes_succeeded"] == 2
    assert meta["episodes_failed"] == 2
    assert meta["episodes_aborted"] == 0
    assert meta["rounds"] == 4
    assert meta["num_envs"] == 1
    assert meta["seed"] == 42
    assert meta["checkpoint"] == "outputs/train/checkpoints/v1/pretrained_model"
    assert meta["start_utc"].endswith("+00:00")
    assert meta["end_utc"].endswith("+00:00")
    assert isinstance(meta["wall_seconds"], float) and meta["wall_seconds"] >= 0
    assert "scripts/rollout.py" in meta["cmd"]
    assert "--eval_rounds 4" in meta["cmd"]

    log_path = repo / meta["log_path"]
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "FAKE_ARGV=" in log_text
    assert "[Evaluation] fake done: 4 rounds" in log_text

    copy_path = repo / meta["jsonl_copy"]
    source_path = repo / meta["source_jsonl"]
    assert copy_path.is_file()
    assert source_path.is_file()
    assert source_path != old_log
    assert copy_path.read_bytes() == source_path.read_bytes()
    assert meta["jsonl_sha256"] == hashlib.sha256(copy_path.read_bytes()).hexdigest()
    assert old_log.read_text(encoding="utf-8") == '{"type":"header"}\n'

    assert "A_ok" in proc.stdout
    assert "batch_result: OK" in proc.stdout
    assert len(_launch_lines(launch_log)) == 1


def test_resume_skips_existing_success(tmp_path: Path):
    repo = _make_repo(tmp_path)
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(repo, [_base_run("A_resume")])

    first = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert first.returncode == 0, first.stderr
    meta_path = repo / "outputs" / "eval_batch" / "meta" / "A_resume.json"
    meta_before = meta_path.read_text(encoding="utf-8")

    second = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert second.returncode == 0, second.stderr
    assert "skip (resume)" in second.stdout
    assert "skipped" in second.stdout
    assert len(_launch_lines(launch_log)) == 1
    assert meta_path.read_text(encoding="utf-8") == meta_before


def test_dry_run_does_not_execute(tmp_path: Path):
    repo = _make_repo(tmp_path)
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(repo, [_base_run("A_dry")])

    proc = _run_batch(
        repo,
        plan,
        "--dry-run",
        env_extra={"FAKE_LAUNCH_LOG": str(launch_log)},
    )
    assert proc.returncode == 0, proc.stderr
    assert "[dry-run] A_dry:" in proc.stdout
    assert "scripts/rollout.py" in proc.stdout
    assert _launch_lines(launch_log) == []
    assert not (repo / "outputs" / "eval_batch").exists()
    assert not (repo / "outputs" / "rollout").exists()


def test_nonzero_exit_aborts_subsequent_runs(tmp_path: Path):
    repo = _make_repo(tmp_path)
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(
        repo,
        [
            _base_run("first_fail", task="eval/cup_stacking_eval.py"),
            _base_run("second_never", task="eval/cup_stacking_lighting_eval.py"),
        ],
    )

    proc = _run_batch(
        repo,
        plan,
        env_extra={"FAKE_MODE": "fail", "FAKE_LAUNCH_LOG": str(launch_log)},
    )
    assert proc.returncode == 1
    launches = _launch_lines(launch_log)
    assert len(launches) == 1
    assert launches[0][launches[0].index("--task") + 1] == "eval/cup_stacking_eval.py"

    out_root = repo / "outputs" / "eval_batch"
    meta = json.loads((out_root / "meta" / "first_fail.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert meta["returncode"] == 3
    assert "return code 3" in meta["error"]
    assert meta["jsonl_copy"] is None
    assert not (out_root / "meta" / "second_never.json").exists()
    assert "simulated failure output" in (repo / meta["log_path"]).read_text(encoding="utf-8")
    assert "simulated failure stderr" in (repo / meta["log_path"]).read_text(encoding="utf-8")
    assert "batch aborted after failed run first_fail" in proc.stderr
    assert "not_run" in proc.stdout


def test_no_new_jsonl_is_failure(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_nofile")])
    proc = _run_batch(repo, plan, env_extra={"FAKE_MODE": "nofile"})
    assert proc.returncode == 1
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_nofile.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert meta["returncode"] == 0
    assert "no new" in meta["error"]
    assert meta["jsonl_copy"] is None


def test_multiple_new_jsonl_is_failure(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_multi")])
    proc = _run_batch(repo, plan, env_extra={"FAKE_MODE": "multifile"})
    assert proc.returncode == 1
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_multi.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert "2 new JSONL" in meta["error"]
    assert meta["jsonl_copy"] is None


@pytest.mark.parametrize(
    ("mode", "error_fragment"),
    [
        ("short", "expected at least 4"),
        ("badjson", "invalid JSON"),
        ("aborted", "aborted episode"),
    ],
)
def test_bad_or_incomplete_jsonl_is_failure(tmp_path: Path, mode: str, error_fragment: str):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_badlog", rounds=4)])
    proc = _run_batch(repo, plan, env_extra={"FAKE_MODE": mode})
    assert proc.returncode == 1
    out_root = repo / "outputs" / "eval_batch"
    meta = json.loads((out_root / "meta" / "A_badlog.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert meta["returncode"] == 0
    assert error_fragment in meta["error"]
    assert meta["jsonl_copy"] is None
    assert not (out_root / "jsonl" / "A_badlog.jsonl").exists()


def test_argument_quoting_with_spaces_and_metacharacters(tmp_path: Path):
    repo = _make_repo(tmp_path)
    task = repo / "eval" / "my eval.py"
    task.write_text("# spaced eval\n", encoding="utf-8")
    ckpt = repo / "outputs" / "train" / "ckpt with space" / "pretrained_model"
    ckpt.mkdir(parents=True)
    weird_note = "a; touch pwned $(echo x) `id`"
    plan = _write_plan(
        repo,
        [
            _base_run(
                "A_quoted",
                script="scripts/ops/rollout_capture.py",
                task="eval/my eval.py",
                checkpoint="outputs/train/ckpt with space/pretrained_model",
                rounds=2,
                capture_dir="outputs/evidence/capture with spaces",
                extra_args=["--policy_language_instruction", "pick up the blue cup", "--fake_note", weird_note],
            )
        ],
    )
    launch_log = tmp_path / "launches.jsonl"
    proc = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    args = _launch_lines(launch_log)[0]

    def after(flag: str) -> str:
        return args[args.index(flag) + 1]

    assert after("--task") == "eval/my eval.py"
    assert after("--policy_checkpoint_path") == "outputs/train/ckpt with space/pretrained_model"
    assert after("--capture_dir") == "outputs/evidence/capture with spaces"
    assert after("--policy_language_instruction") == "pick up the blue cup"
    assert after("--fake_note") == weird_note
    assert not (repo / "pwned").exists()
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize(
    ("mutate", "error_fragment"),
    [
        (lambda runs: runs.append(dict(runs[0])), "duplicate tag"),
        (lambda runs: runs[0].pop("checkpoint"), "missing required field 'checkpoint'"),
        (
            lambda runs: runs[0].update(checkpoint="outputs/train/missing/pretrained_model"),
            "checkpoint",
        ),
        (lambda runs: runs[0].update(rounds=0), "must be > 0"),
        (lambda runs: runs[0].update(num_envs=0), "must be >= 1"),
        (lambda runs: runs[0].update(seed="42"), "must be an integer"),
        (lambda runs: runs[0].update(tag="../escape"), "tag"),
        (lambda runs: runs[0].update(extra_args=["--seed", "7"]), "may not override --seed"),
        (lambda runs: runs[0].update(task="eval/missing_eval.py"), "task"),
        (lambda runs: runs[0].update(script="/etc/passwd"), "relative"),
        (lambda runs: runs[0].update(unknown_field=1), "unknown field"),
    ],
)
def test_plan_schema_errors_rejected(tmp_path: Path, mutate, error_fragment: str):
    repo = _make_repo(tmp_path)
    runs = [_base_run("A_valid")]
    mutate(runs)
    plan = _write_plan(repo, runs)
    launch_log = tmp_path / "launches.jsonl"
    proc = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert proc.returncode == 2
    assert error_fragment in proc.stderr
    assert _launch_lines(launch_log) == []


def test_plan_version_and_only_errors(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_one")], version=2)
    proc = _run_batch(repo, plan)
    assert proc.returncode == 2
    assert "version" in proc.stderr

    plan = _write_plan(repo, [_base_run("A_one")], version=1)
    proc = _run_batch(repo, plan, "--only", "missing_tag")
    assert proc.returncode == 2
    assert "unknown tag" in proc.stderr


def test_compare_uses_three_specs_and_no_json(tmp_path: Path):
    repo = _make_repo(tmp_path, with_compare=True)
    capture = tmp_path / "compare_args.jsonl"
    plan = _write_plan(
        repo,
        [_base_run("A_compare", compare_store="stores/cup-stack-eval-v1")],
    )
    proc = _run_batch(
        repo,
        plan,
        env_extra={"FAKE_COMPARE_CAPTURE": str(capture), "FAKE_COMPARE_STDERR": "1"},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert capture.is_file()
    calls = _launch_lines(capture)
    assert len(calls) == 1
    args = calls[0]
    assert args[:4] == ["scripts/store.py", "compare", "--store", "stores/cup-stack-eval-v1"]
    assert args.count("--spec") == 3
    spec_values = [args[i + 1] for i, item in enumerate(args) if item == "--spec"]
    assert spec_values == [
        "my_specs/image_augmentation.ttl",
        "my_specs/object_pose.ttl",
        "my_specs/object_property.ttl",
    ]
    assert args[args.index("--rollout-log") + 1] == "outputs/eval_batch/jsonl/A_compare.jsonl"
    assert "--json" not in args

    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_compare.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "succeeded"
    assert meta["returncode"] == 0
    assert meta["compare_returncode"] == 0
    assert meta["compare_status"] == "ok"
    assert meta["compare_store"] == "stores/cup-stack-eval-v1"
    assert meta["compare_specs"] == spec_values
    compare_path = repo / meta["compare_output_path"]
    assert compare_path.is_file()
    compare_text = compare_path.read_text(encoding="utf-8")
    assert "FAKE_COMPARE_ARGS=" in compare_text
    assert "sample comparison output" in compare_text
    assert "fake compare stderr" in compare_text
    assert "FAKE_COMPARE_ARGS=" in meta["compare_stdout_tail"]


def test_compare_failure_keeps_rollout_success_and_continues(tmp_path: Path):
    repo = _make_repo(tmp_path, with_compare=True)
    capture = tmp_path / "compare_args.jsonl"
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(
        repo,
        [
            _base_run("A_cmp_fail", compare_store="stores/cup-stack-eval-v1", seed=42),
            _base_run("B_cmp_fail", compare_store="stores/cup-stack-eval-v1", seed=2026),
        ],
    )
    proc = _run_batch(
        repo,
        plan,
        env_extra={
            "FAKE_COMPARE_RC": "1",
            "FAKE_COMPARE_CAPTURE": str(capture),
            "FAKE_LAUNCH_LOG": str(launch_log),
        },
    )
    assert proc.returncode == 1
    assert len(_launch_lines(launch_log)) == 2
    assert len(_launch_lines(capture)) == 2
    out_root = repo / "outputs" / "eval_batch"
    for tag in ("A_cmp_fail", "B_cmp_fail"):
        meta = json.loads((out_root / "meta" / f"{tag}.json").read_text(encoding="utf-8"))
        assert meta["status"] == "succeeded"
        assert meta["returncode"] == 0
        assert meta["compare_returncode"] == 1
        assert meta["compare_status"] == "failed"
        assert meta["jsonl_copy"]
    assert "compare failed for" in proc.stderr
    assert "batch_result: FAILED" in proc.stdout
    assert "1" in proc.stdout


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--device", "cpu"],
        ["--device=cpu"],
        ["--task", "eval/other.py"],
        ["--task=eval/other.py"],
        ["--policy_type", "lerobot-diffusion"],
        ["--policy_type=lerobot-diffusion"],
        ["--policy_checkpoint_path", "other"],
        ["--policy_checkpoint_path=other"],
        ["--eval_rounds", "1"],
        ["--eval_rounds=1"],
        ["--seed", "1"],
        ["--seed=1"],
        ["--num_envs", "2"],
        ["--num_envs=2"],
        ["--enable_cameras"],
        ["--no-enable_cameras"],
        ["--headless"],
        ["--no-headless"],
        ["--capture_dir", "out"],
        ["--capture_dir=out"],
    ],
)
def test_extra_args_cannot_override_core_flags(tmp_path: Path, extra_args: list[str]):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_reserved", extra_args=extra_args)])
    launch_log = tmp_path / "launches.jsonl"
    proc = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert proc.returncode == 2
    assert "may not override" in proc.stderr
    assert _launch_lines(launch_log) == []


def test_extra_args_allows_non_core_capture_flags(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(
        repo,
        [
            _base_run(
                "A_capture_flags",
                script="scripts/ops/rollout_capture.py",
                capture_dir="outputs/evidence/cap",
                extra_args=["--capture_every", "2", "--capture_fps=15.0"],
            )
        ],
    )
    launch_log = tmp_path / "launches.jsonl"
    proc = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    args = _launch_lines(launch_log)[0]
    assert args[args.index("--capture_every") + 1] == "2"
    assert "--capture_fps=15.0" in args


def test_resume_compare_retry_when_compare_keeps_failing(tmp_path: Path):
    repo = _make_repo(tmp_path, with_compare=True)
    launch_log = tmp_path / "launches.jsonl"
    compare_capture = tmp_path / "compare_calls.jsonl"
    plan = _write_plan(
        repo,
        [_base_run("A_cmp_retry", compare_store="stores/cup-stack-eval-v1")],
    )
    env = {
        "FAKE_COMPARE_RC": "1",
        "FAKE_COMPARE_CAPTURE": str(compare_capture),
        "FAKE_LAUNCH_LOG": str(launch_log),
    }
    first = _run_batch(repo, plan, env_extra=env)
    assert first.returncode == 1
    assert len(_launch_lines(launch_log)) == 1
    assert len(_launch_lines(compare_capture)) == 1
    meta_path = repo / "outputs" / "eval_batch" / "meta" / "A_cmp_retry.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "succeeded"
    assert meta["compare_status"] == "failed"
    assert meta["compare_returncode"] == 1

    second = _run_batch(repo, plan, env_extra=env)
    assert second.returncode == 1
    assert len(_launch_lines(launch_log)) == 1  # rollout was not rerun
    assert len(_launch_lines(compare_capture)) == 2  # compare was retried
    assert "resume compare retry" in second.stdout
    meta2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta2["status"] == "succeeded"
    assert meta2["returncode"] == 0
    assert meta2["compare_status"] == "failed"
    assert meta2["compare_returncode"] == 1
    assert "batch_result: FAILED" in second.stdout


def test_resume_compare_retry_recovers_to_ok(tmp_path: Path):
    repo = _make_repo(tmp_path, with_compare=True)
    launch_log = tmp_path / "launches.jsonl"
    compare_capture = tmp_path / "compare_calls.jsonl"
    plan = _write_plan(
        repo,
        [_base_run("A_cmp_recover", compare_store="stores/cup-stack-eval-v1")],
    )
    base_env = {
        "FAKE_COMPARE_CAPTURE": str(compare_capture),
        "FAKE_LAUNCH_LOG": str(launch_log),
    }
    first = _run_batch(repo, plan, env_extra={**base_env, "FAKE_COMPARE_RC": "1"})
    assert first.returncode == 1
    meta_path = repo / "outputs" / "eval_batch" / "meta" / "A_cmp_recover.json"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["compare_status"] == "failed"

    second = _run_batch(repo, plan, env_extra={**base_env, "FAKE_COMPARE_RC": "0"})
    assert second.returncode == 0, second.stderr + second.stdout
    assert len(_launch_lines(launch_log)) == 1
    assert len(_launch_lines(compare_capture)) == 2
    assert "resume compare retry" in second.stdout
    meta2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta2["status"] == "succeeded"
    assert meta2["returncode"] == 0
    assert meta2["compare_status"] == "ok"
    assert meta2["compare_returncode"] == 0
    assert meta2["compare_store"] == "stores/cup-stack-eval-v1"
    assert "compare_error" not in meta2
    assert "batch_result: OK" in second.stdout

    third = _run_batch(repo, plan, env_extra={**base_env, "FAKE_COMPARE_RC": "0"})
    assert third.returncode == 0
    assert len(_launch_lines(launch_log)) == 1
    assert len(_launch_lines(compare_capture)) == 2  # now a normal resume skip
    assert "skip (resume)" in third.stdout


def test_only_and_list(tmp_path: Path):
    repo = _make_repo(tmp_path)
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(
        repo,
        [
            _base_run("tag_first", task="eval/cup_stacking_eval.py"),
            _base_run("tag_second", task="eval/cup_stacking_lighting_eval.py"),
        ],
    )

    listed = _run_batch(
        repo,
        plan,
        "--list",
        env_extra={"FAKE_LAUNCH_LOG": str(launch_log)},
    )
    assert listed.returncode == 0, listed.stderr
    assert listed.stdout.index("tag_first") < listed.stdout.index("tag_second")
    assert _launch_lines(launch_log) == []
    assert not (repo / "outputs" / "eval_batch").exists()

    proc = _run_batch(
        repo,
        plan,
        "--only",
        "tag_second",
        env_extra={"FAKE_LAUNCH_LOG": str(launch_log)},
    )
    assert proc.returncode == 0, proc.stderr
    launches = _launch_lines(launch_log)
    assert len(launches) == 1
    assert launches[0][launches[0].index("--task") + 1] == "eval/cup_stacking_lighting_eval.py"
    out_root = repo / "outputs" / "eval_batch"
    assert not (out_root / "meta" / "tag_first.json").exists()
    assert (out_root / "meta" / "tag_second.json").is_file()
    assert "tag_first" not in proc.stdout


def test_run_timeout_fails(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_timeout")])
    started = time.monotonic()
    proc = _run_batch(repo, plan, "--run-timeout", "0.5", env_extra={"FAKE_MODE": "sleep"})
    assert proc.returncode == 1
    assert time.monotonic() - started < 15
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_timeout.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert meta["timed_out"] is True
    assert "timed out" in meta["error"]
    assert meta["jsonl_copy"] is None


def test_copy_failure_writes_failed_meta(tmp_path: Path):
    repo = _make_repo(tmp_path)
    out_root = repo / "outputs" / "eval_batch"
    out_root.mkdir(parents=True)
    (out_root / "jsonl").write_text("not a directory\n", encoding="utf-8")
    plan = _write_plan(repo, [_base_run("A_copy_fail")])
    proc = _run_batch(repo, plan)
    assert proc.returncode == 1
    meta = json.loads((out_root / "meta" / "A_copy_fail.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"
    assert meta["returncode"] == 0
    assert "failed to copy rollout JSONL" in meta["error"]
    assert meta["jsonl_copy"] is None
    assert meta["source_jsonl"] is not None
    assert (repo / meta["source_jsonl"]).is_file()


def test_existing_rollout_file_modified_is_failure(tmp_path: Path):
    repo = _make_repo(tmp_path)
    old_log = repo / "outputs" / "rollout" / "20200101-000000.jsonl"
    old_log.parent.mkdir(parents=True)
    old_log.write_text('{"type":"header"}\n', encoding="utf-8")
    plan = _write_plan(repo, [_base_run("A_overwrite")])
    proc = _run_batch(
        repo,
        plan,
        env_extra={"FAKE_MODE": "modify_existing", "FAKE_MODIFY_EXISTING": str(old_log)},
    )
    assert proc.returncode == 1
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_overwrite.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert "pre-existing" in meta["error"]
    assert "timestamp collision" in meta["error"]
    assert meta["jsonl_copy"] is None
    assert "tampered" in old_log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("mode", "error_fragment"),
    [
        ("noheader", "first record must be a 'header'"),
        ("badstatus", "invalid episode status"),
    ],
)
def test_more_jsonl_boundary_failures(tmp_path: Path, mode: str, error_fragment: str):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_boundary", rounds=4)])
    proc = _run_batch(repo, plan, env_extra={"FAKE_MODE": mode})
    assert proc.returncode == 1
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_boundary.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "failed"
    assert error_fragment in meta["error"]
    assert meta["jsonl_copy"] is None


def test_extra_episodes_more_than_rounds_is_only_warning(tmp_path: Path):
    repo = _make_repo(tmp_path)
    plan = _write_plan(repo, [_base_run("A_extra", rounds=4)])
    proc = _run_batch(repo, plan, env_extra={"FAKE_MODE": "extra"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    meta = json.loads(
        (repo / "outputs" / "eval_batch" / "meta" / "A_extra.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "succeeded"
    assert meta["episode_count"] == 6
    assert meta["warnings"]
    assert "expected 4" in meta["warnings"][0]
    assert meta["jsonl_copy"]
    assert (repo / meta["jsonl_copy"]).is_file()


def test_resume_reruns_rollout_when_jsonl_copy_deleted(tmp_path: Path):
    repo = _make_repo(tmp_path)
    launch_log = tmp_path / "launches.jsonl"
    plan = _write_plan(repo, [_base_run("A_copy_deleted")])
    first = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert first.returncode == 0, first.stderr
    meta_path = repo / "outputs" / "eval_batch" / "meta" / "A_copy_deleted.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    copy_path = repo / meta["jsonl_copy"]
    assert copy_path.is_file()
    copy_path.unlink()

    second = _run_batch(repo, plan, env_extra={"FAKE_LAUNCH_LOG": str(launch_log)})
    assert second.returncode == 0, second.stderr + second.stdout
    assert len(_launch_lines(launch_log)) == 2
    assert "skip (resume)" not in second.stdout
    meta2 = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta2["status"] == "succeeded"
    assert copy_path.is_file()
    assert meta2["jsonl_sha256"] == hashlib.sha256(copy_path.read_bytes()).hexdigest()


def test_default_sources_sim_env_and_missing_sim_env_rejected(tmp_path: Path):
    repo = _make_repo(tmp_path, with_sim_env=False)
    plan = _write_plan(repo, [_base_run("A_simenv")])
    proc = _run_batch(repo, plan, no_sim_env=False)
    assert proc.returncode == 2
    assert "scripts/sim_env.sh" in proc.stderr

    repo2 = _make_repo(tmp_path / "second", with_sim_env=True)
    plan2 = _write_plan(repo2, [_base_run("A_simenv2")])
    proc2 = _run_batch(repo2, plan2, no_sim_env=False)
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    meta = json.loads(
        (repo2 / "outputs" / "eval_batch" / "meta" / "A_simenv2.json").read_text(encoding="utf-8")
    )
    assert meta["used_sim_env"] is True
    assert "source scripts/sim_env.sh && exec python -u" in meta["cmd"]
    log_text = (repo2 / meta["log_path"]).read_text(encoding="utf-8")
    assert "FAKE_SIM_ENV=1" in log_text


def test_build_commands_and_collision_wait(tmp_path: Path):
    run = _base_run(
        "A_build",
        rounds=3,
        capture_dir="outputs/evidence/capture dir",
        extra_args=["--policy_language_instruction", "pick up the blue cup"],
    )
    cmd = eb.build_rollout_command(run, use_sim_env=True, python_command="python")
    assert cmd[:4] == ["bash", "--noprofile", "--norc", "-c"]
    shell = cmd[4]
    assert "source scripts/sim_env.sh && exec python -u scripts/rollout.py" in shell
    assert "'pick up the blue cup'" in shell
    assert "'outputs/evidence/capture dir'" in shell
    assert "--eval_rounds 3" in shell
    assert "--device cuda" in shell
    assert "--enable_cameras" in shell
    assert "--headless" in shell

    compare_cmd = eb.build_compare_command(
        "stores/s",
        ["a.ttl", "b.ttl", "c.ttl"],
        "copied.jsonl",
    )
    assert compare_cmd == [
        ".venv/bin/python",
        "scripts/store.py",
        "compare",
        "--store",
        "stores/s",
        "--spec",
        "a.ttl",
        "--spec",
        "b.ttl",
        "--spec",
        "c.ttl",
        "--rollout-log",
        "copied.jsonl",
    ]
    assert "--json" not in compare_cmd

    rollout_dir = tmp_path / "rollout"
    rollout_dir.mkdir()
    epoch = time.mktime(time.strptime("20260101-000000", "%Y%m%d-%H%M%S"))
    (rollout_dir / "20260101-000000.jsonl").write_text("{}\n", encoding="utf-8")
    state = {"now": epoch + 0.2, "sleeps": []}

    def now_fn():
        return state["now"]

    def sleep_fn(seconds):
        state["sleeps"].append(seconds)
        state["now"] += seconds

    eb.wait_until_safe_timestamp(rollout_dir, now_fn=now_fn, sleep_fn=sleep_fn)
    assert state["sleeps"]
    assert state["now"] >= epoch + 1.0
