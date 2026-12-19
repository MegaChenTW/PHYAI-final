"""Synthetic tests for generate.py attempt logging and cup fall detection.

These tests stub out Isaac Sim / torch so they can run on a CPU-only machine
without importing the simulator stack. They cover:
- per-attempt control step counting (780-step completion and early fall abort)
- per-env object_fell attribution for multi-env rounds
- distinct run_id values across executions appending to the same attempt log
- CupStackingStateMachine.task_object_names and its 780-step phase timeline
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GENERATE_PATH = ROOT / "scripts" / "datagen" / "generate.py"
CUP_STACKING_PATH = (
    ROOT / "packages" / "simulator" / "src" / "simulator" / "datagen" / "state_machine" / "cup_stacking.py"
)


def _pkg(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    return module


def _install_common_stubs(monkeypatch) -> dict[str, types.ModuleType]:
    """Install minimal fake isaaclab/leisaac/simulator/torch modules in sys.modules."""
    stubs: dict[str, types.ModuleType] = {}

    # --- torch stub ---
    class FakeTensor:
        pass

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = FakeTensor
    torch_mod.bool = "bool"

    @contextlib.contextmanager
    def _inference_mode():
        yield

    torch_mod.inference_mode = _inference_mode
    torch_mod.full = lambda *args, **kwargs: None
    torch_mod.zeros = lambda *args, **kwargs: None
    stubs["torch"] = torch_mod

    # --- isaaclab stubs ---
    class _FakeApp:
        def is_running(self):
            return True

        def is_exiting(self):
            return False

        def close(self):
            pass

    class _FakeAppLauncher:
        def __init__(self, argv):
            self.app = _FakeApp()

        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", type=str, default="cpu")

    class _FakeDirectEnv:
        pass

    class _FakeManagerEnv:
        pass

    class _FakeTerminationTermCfg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _FakeExportMode:
        EXPORT_SUCCEEDED_ONLY = "EXPORT_SUCCEEDED_ONLY"
        EXPORT_ALL = "EXPORT_ALL"

    class _FakeEnhanceExportMode:
        EXPORT_SUCCEEDED_ONLY_RESUME = "EXPORT_SUCCEEDED_ONLY_RESUME"
        EXPORT_ALL_RESUME = "EXPORT_ALL_RESUME"

    for name in ("isaaclab", "isaaclab.app", "isaaclab.envs", "isaaclab.managers", "isaaclab_tasks", "isaaclab_tasks.utils",
                 "leisaac", "leisaac.enhance", "leisaac.enhance.managers",
                 "leisaac.datagen", "leisaac.datagen.state_machine", "leisaac.datagen.state_machine.base",
                 "simulator", "simulator.tasks", "simulator.datagen", "simulator.datagen.state_machine",
                 "simulator.utils", "simulator.utils.scene_factors", "gymnasium"):
        stubs[name] = _pkg(name)

    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = _FakeAppLauncher
    stubs["isaaclab.app"] = app_mod

    envs_mod = types.ModuleType("isaaclab.envs")
    envs_mod.DirectRLEnv = _FakeDirectEnv
    envs_mod.ManagerBasedRLEnv = _FakeManagerEnv
    stubs["isaaclab.envs"] = envs_mod

    managers_mod = types.ModuleType("isaaclab.managers")
    managers_mod.DatasetExportMode = _FakeExportMode
    managers_mod.TerminationTermCfg = _FakeTerminationTermCfg
    stubs["isaaclab.managers"] = managers_mod

    utils_mod = types.ModuleType("isaaclab_tasks.utils")
    utils_mod.parse_env_cfg = lambda *args, **kwargs: None
    stubs["isaaclab_tasks.utils"] = utils_mod

    enhance_mod = types.ModuleType("leisaac.enhance.managers")
    enhance_mod.EnhanceDatasetExportMode = _FakeEnhanceExportMode
    enhance_mod.StreamingRecorderManager = object
    stubs["leisaac.enhance.managers"] = enhance_mod

    math_mod = types.ModuleType("isaaclab.utils.math")
    for fn_name in (
        "axis_angle_from_quat",
        "matrix_from_quat",
        "quat_apply",
        "quat_from_euler_xyz",
        "quat_inv",
        "quat_mul",
    ):
        setattr(math_mod, fn_name, lambda *args, **kwargs: None)
    stubs["isaaclab.utils"] = _pkg("isaaclab.utils")
    stubs["isaaclab.utils.math"] = math_mod

    base_mod = types.ModuleType("leisaac.datagen.state_machine.base")
    base_mod.StateMachineBase = object
    stubs["leisaac.datagen.state_machine.base"] = base_mod

    for name in (
        "simulator.datagen.state_machine.cup_stacking",
        "simulator.datagen.state_machine.cutlery_arrangement",
        "simulator.datagen.state_machine.toy_blocks_collection",
    ):
        mod = types.ModuleType(name)
        mod.CupStackingStateMachine = object
        mod.CutleryArrangementStateMachine = object
        mod.ToyBlocksCollectionStateMachine = object
        stubs[name] = mod

    factors_mod = types.ModuleType("simulator.utils.scene_factors")
    factors_mod.light_values = lambda *args, **kwargs: [0.0, 0.0]
    stubs["simulator.utils.scene_factors"] = factors_mod

    gym_mod = types.ModuleType("gymnasium")
    gym_mod.make = lambda *args, **kwargs: None
    stubs["gymnasium"] = gym_mod

    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    return stubs


class _FakeBools:
    def __init__(self, values):
        self._values = list(values)

    def tolist(self):
        return list(self._values)


class _FakeColumn:
    def __init__(self, values):
        self._values = list(values)

    def __lt__(self, other):
        return _FakeBools(v < other for v in self._values)


class _FakePos:
    def __init__(self, rows):
        self._rows = rows

    def __getitem__(self, key):
        if key == (slice(None), 2):
            return _FakeColumn(row[2] for row in self._rows)
        raise KeyError(key)


class _FakeSuccess:
    def __init__(self, values):
        self._values = list(values)

    def bool(self):
        return self

    def tolist(self):
        return list(self._values)


class _FakeEnv:
    def __init__(self, scene_rows, on_step=None):
        self.num_envs = len(scene_rows["blue_cup"])
        self.device = "cpu"
        self.scene = {
            name: SimpleNamespace(data=SimpleNamespace(root_pos_w=_FakePos(rows)))
            for name, rows in scene_rows.items()
        }
        self.cfg = SimpleNamespace(
            tracked_object_names=[],
            recorded_light_names=[],
            task_text=lambda env, env_id: "task text",
            terminations=SimpleNamespace(time_out=object(), success=object()),
            use_teleop_device=lambda device: None,
            recorders=None,
        )
        self.step_calls = 0
        self.reset_calls = 0
        self._on_step = on_step

    def reset(self):
        self.reset_calls += 1

    def step(self, actions):
        self.step_calls += 1
        if self._on_step is not None:
            self._on_step(self.step_calls)

    def close(self):
        pass


def _load_generate(monkeypatch, tmp_path: Path, *, num_demos: int, attempt_log: Path):
    _install_common_stubs(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "--task",
            "FakeTask-v0",
            "--num_demos",
            str(num_demos),
            "--attempt_log",
            str(attempt_log),
        ],
    )
    spec = importlib.util.spec_from_file_location("generate_under_test", GENERATE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RateLimiter", lambda hz: None)
    return module


def _wire_fake_env(module, fake_env, fake_env_cfg, sm_cls):
    module.TASK_REGISTRY["FakeTask-v0"] = (sm_cls, "keyboard")
    module.parse_env_cfg = lambda *args, **kwargs: fake_env_cfg
    module.gym.make = lambda *args, **kwargs: SimpleNamespace(unwrapped=fake_env)


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _make_fake_sm_class(*, total_steps: int = 780, success_values=None, abortable: bool = False):
    class FakeSM:
        task_object_names = ("blue_cup", "pink_cup")

        def __init__(self):
            self._step_count = 0
            self._event = 0
            self._episode_done = False

        def setup(self, env):
            pass

        def reset(self):
            self._step_count = 0
            self._event = 0
            self._episode_done = False

        @property
        def is_episode_done(self):
            return self._episode_done

        def pre_step(self, env):
            pass

        def get_action(self, env):
            return None

        def advance(self):
            if self._episode_done:
                return
            self._step_count += 1
            if abortable:
                return
            if self._step_count >= total_steps:
                self._episode_done = True

        def success_mask(self, env):
            values = success_values if success_values is not None else [True] * env.num_envs
            return _FakeSuccess(values)

    return FakeSM


def test_normal_round_logs_780_steps_and_all_existing_fields(tmp_path, monkeypatch):
    log_path = tmp_path / "attempts.jsonl"
    module = _load_generate(monkeypatch, tmp_path, num_demos=1, attempt_log=log_path)
    env = _FakeEnv(
        {
            "blue_cup": [[9.0, 6.5, 0.05]],
            "pink_cup": [[9.0, 6.5, 0.05]],
        }
    )
    fake_cfg = SimpleNamespace(
        terminations=SimpleNamespace(time_out=object(), success=object()),
        use_teleop_device=lambda device: None,
        recorders=None,
    )
    _wire_fake_env(module, env, fake_cfg, _make_fake_sm_class(total_steps=780))

    module.main()

    rows = _read_rows(log_path)
    assert len(rows) == 1
    row = rows[0]
    assert env.step_calls == 780
    assert row["step_count"] == 780
    assert row["success"] is True and row["reason"] == "success"
    assert isinstance(row["run_id"], str) and row["run_id"]
    for key in (
        "task_id",
        "seed",
        "round_index",
        "env_id",
        "task_text",
        "object_position",
        "lighting",
        "timestamp",
        "success",
        "reason",
        "phase_at_end",
        "step_count",
        "recorded",
        "run_id",
    ):
        assert key in row, key


def test_fall_abort_logs_steps_and_only_fell_env_gets_object_fell(tmp_path, monkeypatch):
    log_path = tmp_path / "attempts.jsonl"
    module = _load_generate(monkeypatch, tmp_path, num_demos=2, attempt_log=log_path)

    def on_step(step_calls):
        if step_calls == 3:
            env.scene["blue_cup"].data.root_pos_w._rows[1][2] = -0.1

    env = _FakeEnv(
        {
            "blue_cup": [[9.0, 6.5, 0.05], [9.1, 6.5, 0.05]],
            "pink_cup": [[9.0, 6.5, 0.05], [9.1, 6.5, 0.05]],
        },
        on_step=on_step,
    )
    fake_cfg = SimpleNamespace(
        terminations=SimpleNamespace(time_out=object(), success=object()),
        use_teleop_device=lambda device: None,
        recorders=None,
    )
    _wire_fake_env(
        module,
        env,
        fake_cfg,
        _make_fake_sm_class(success_values=[False, False], abortable=True),
    )

    module.main()

    rows = _read_rows(log_path)
    assert len(rows) == 2
    by_env = {row["env_id"]: row for row in rows}
    assert env.step_calls == 3
    assert by_env[0]["reason"] == "failed" and by_env[0]["success"] is False
    assert by_env[1]["reason"] == "object_fell" and by_env[1]["success"] is False
    assert by_env[0]["step_count"] == 3 and by_env[1]["step_count"] == 3
    assert by_env[0]["run_id"] == by_env[1]["run_id"] != ""


def test_runs_appending_to_same_attempt_log_have_distinct_run_ids(tmp_path, monkeypatch):
    log_path = tmp_path / "attempts.jsonl"
    module = _load_generate(monkeypatch, tmp_path, num_demos=1, attempt_log=log_path)
    env = _FakeEnv(
        {
            "blue_cup": [[9.0, 6.5, 0.05]],
            "pink_cup": [[9.0, 6.5, 0.05]],
        }
    )
    fake_cfg = SimpleNamespace(
        terminations=SimpleNamespace(time_out=object(), success=object()),
        use_teleop_device=lambda device: None,
        recorders=None,
    )
    _wire_fake_env(module, env, fake_cfg, _make_fake_sm_class(total_steps=780))

    module.main()
    module.main()

    rows = _read_rows(log_path)
    assert len(rows) == 2
    assert rows[0]["round_index"] == rows[1]["round_index"] == 0
    assert rows[0]["run_id"] != rows[1]["run_id"]
    assert env.step_calls == 1560


def test_cup_stacking_state_machine_task_object_names_and_780_step_timeline(monkeypatch):
    _install_common_stubs(monkeypatch)
    spec = importlib.util.spec_from_file_location("cup_stacking_under_test", CUP_STACKING_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    sm = module.CupStackingStateMachine()
    assert sm.task_object_names == ("blue_cup", "pink_cup")
    assert sm.MAX_STEPS == 800

    sm.reset()
    for _ in range(779):
        sm.advance()
    assert not sm.is_episode_done
    assert sm._step_count == 79  # 779 of 780 steps: 79 into the final 80-step phase

    sm.advance()
    assert sm.is_episode_done
    assert sm._step_count == 0  # advance() resets it after the final phase
