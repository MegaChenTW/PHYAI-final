"""Pure-CPU checks for the EvalAlignedTopUpBlueCell branch profile.

The simulator stack is not importable on CPU-only machines, so the branch cfg
module and the package ``__init__`` are loaded with minimal stubs for IsaacLab
and the domain-randomization helpers.  ``generate.py`` is checked via AST.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRANCH_CFG = (
    ROOT
    / "packages"
    / "simulator"
    / "src"
    / "simulator"
    / "tasks"
    / "cup_stacking"
    / "cup_stacking_branch_env_cfg.py"
)
CUP_STACKING_INIT = BRANCH_CFG.with_name("__init__.py")
GENERATE_PATH = ROOT / "scripts" / "datagen" / "generate.py"

BLUE_INIT_XY = (8.95, 6.52)
PINK_INIT_XY = (9.07, 6.43)
TARGET_BLUE_CELL = (8.95, 9.00, 6.48, 6.53)
MIN_CELL_MARGIN = 0.001


def _make_pkg(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    return module


def _install_branch_stubs(monkeypatch) -> None:
    class FakeEnvCfg:
        def __post_init__(self) -> None:
            self.events = SimpleNamespace(
                domain_randomize_0=("base_positions",),
                domain_randomize_1=("base_light",),
                domain_randomize_2=("base_references",),
            )
            self.reference_weights = {"name": 0.99, "color": 0.01}

    def configclass(cls):
        if "__init__" not in cls.__dict__:

            def __init__(self, *args, **kwargs):
                self.__post_init__()

            cls.__init__ = __init__
        return cls

    def randomize_objects_apart(*, pose_ranges, min_distance, max_retries=5):
        return {
            "kind": "objects_apart",
            "pose_ranges": pose_ranges,
            "min_distance": min_distance,
            "max_retries": max_retries,
        }

    def randomize_light_conditions(
        asset_name,
        *,
        intensity_range,
        color_variation,
        textures,
        color_temperature_range=None,
    ):
        return {
            "kind": "light",
            "asset_name": asset_name,
            "intensity_range": intensity_range,
            "color_variation": color_variation,
            "textures": textures,
            "color_temperature_range": color_temperature_range,
        }

    def choose_object_reference_forms(weights):
        return {"kind": "references", "weights": dict(weights)}

    isaaclab = _make_pkg("isaaclab")
    isaaclab_utils = types.ModuleType("isaaclab.utils")
    isaaclab_utils.configclass = configclass

    simulator = _make_pkg("simulator")
    simulator_utils = _make_pkg("simulator.utils")
    domain_randomization = types.ModuleType("simulator.utils.domain_randomization")
    domain_randomization.randomize_objects_apart = randomize_objects_apart
    domain_randomization.randomize_light_conditions = randomize_light_conditions
    domain_randomization.choose_object_reference_forms = choose_object_reference_forms

    base_cfg = types.ModuleType("fake_cup_stacking.cup_stacking_env_cfg")
    base_cfg.CupStackingEnvCfg = FakeEnvCfg

    for name, module in {
        "isaaclab": isaaclab,
        "isaaclab.utils": isaaclab_utils,
        "simulator": simulator,
        "simulator.utils": simulator_utils,
        "simulator.utils.domain_randomization": domain_randomization,
        "fake_cup_stacking": _make_pkg("fake_cup_stacking"),
        "fake_cup_stacking.cup_stacking_env_cfg": base_cfg,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _load_branch_module(monkeypatch):
    _install_branch_stubs(monkeypatch)
    name = "fake_cup_stacking.cup_stacking_branch_env_cfg"
    spec = importlib.util.spec_from_file_location(name, BRANCH_CFG)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _load_init_registrations(monkeypatch, branch_module):
    registered: dict[str, dict] = {}
    gymnasium = types.ModuleType("gymnasium")

    def register(*, id, entry_point, disable_env_checker, kwargs):
        registered[id] = {
            "entry_point": entry_point,
            "disable_env_checker": disable_env_checker,
            "kwargs": kwargs,
        }

    gymnasium.register = register
    monkeypatch.setitem(sys.modules, "gymnasium", gymnasium)

    package_name = "fake_cup_stacking"
    pkg = _make_pkg(package_name)
    pkg.__path__ = [str(CUP_STACKING_INIT.parent)]
    monkeypatch.setitem(sys.modules, package_name, pkg)
    monkeypatch.setitem(
        sys.modules,
        f"{package_name}.cup_stacking_branch_env_cfg",
        branch_module,
    )
    init = types.ModuleType(package_name)
    init.__path__ = [str(CUP_STACKING_INIT.parent)]
    init.__package__ = package_name
    sys.modules[package_name] = init
    exec(compile(CUP_STACKING_INIT.read_text(), str(CUP_STACKING_INIT), "exec"), init.__dict__)
    return registered


def _generate_task_registry() -> dict[str, tuple[str, str]]:
    tree = ast.parse(GENERATE_PATH.read_text())
    registry_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "TASK_REGISTRY" for target in node.targets)
    )
    assert isinstance(registry_node.value, ast.Dict)
    registry: dict[str, tuple[str, str]] = {}
    for key, value in zip(registry_node.value.keys, registry_node.value.values):
        task_id = ast.literal_eval(key)
        assert isinstance(value, ast.Tuple) and len(value.elts) == 2
        sm_name = value.elts[0]
        assert isinstance(sm_name, ast.Name)
        registry[task_id] = (sm_name.id, ast.literal_eval(value.elts[1]))
    return registry


def _actual_box(init_xy, ranges):
    x_lo, x_hi = ranges["x"]
    y_lo, y_hi = ranges["y"]
    return (
        init_xy[0] + x_lo,
        init_xy[0] + x_hi,
        init_xy[1] + y_lo,
        init_xy[1] + y_hi,
    )


def test_topup_task_id_registered_in_init_and_generate(monkeypatch) -> None:
    branch = _load_branch_module(monkeypatch)
    task_id = branch.TASK_ID_EVAL_ALIGNED_TOPUP_BLUE_CELL
    assert task_id == "HCIS-CupStacking-EvalAlignedTopUpBlueCell-SingleArm-v0"
    assert branch.BRANCH_TASK_CFGS[task_id] is branch.CupStackingEvalAlignedTopUpBlueCellEnvCfg

    registered = _load_init_registrations(monkeypatch, branch)
    assert task_id in registered
    entry = registered[task_id]
    assert entry["entry_point"] == "isaaclab.envs:ManagerBasedRLEnv"
    assert entry["disable_env_checker"] is True
    assert entry["kwargs"]["env_cfg_entry_point"].endswith(
        ".cup_stacking_branch_env_cfg:CupStackingEvalAlignedTopUpBlueCellEnvCfg"
    )

    registry = _generate_task_registry()
    assert registry[task_id] == ("CupStackingStateMachine", "keyboard")
    task_ids = list(registry)
    eval_idx = task_ids.index(branch.TASK_ID_EVAL_ALIGNED)
    assert task_ids[eval_idx + 1] == task_id


def test_topup_blue_pose_stays_inside_target_cell_with_margin(monkeypatch) -> None:
    branch = _load_branch_module(monkeypatch)
    cfg = branch.CupStackingEvalAlignedTopUpBlueCellEnvCfg()
    positions = cfg.events.domain_randomize_0
    assert positions["kind"] == "objects_apart"
    assert positions["min_distance"] == 0.11

    blue = positions["pose_ranges"]["blue_cup"]
    assert blue["z"] == (0.0, 0.0)
    x_lo, x_hi, y_lo, y_hi = _actual_box(BLUE_INIT_XY, blue)
    cell_x_min, cell_x_max, cell_y_min, cell_y_max = TARGET_BLUE_CELL

    assert cell_x_min < x_lo < x_hi < cell_x_max
    assert cell_y_min < y_lo < y_hi < cell_y_max
    assert x_lo - cell_x_min >= MIN_CELL_MARGIN
    assert cell_x_max - x_hi >= MIN_CELL_MARGIN
    assert y_lo - cell_y_min >= MIN_CELL_MARGIN
    assert cell_y_max - y_hi >= MIN_CELL_MARGIN

    # Explicit intended range from the top-up spec: x 8.952-8.998, y 6.482-6.528.
    assert (x_lo, x_hi, y_lo, y_hi) == pytest.approx((8.952, 8.998, 6.482, 6.528))


def test_topup_pink_lighting_weights_match_eval_aligned(monkeypatch) -> None:
    branch = _load_branch_module(monkeypatch)
    eval_cfg = branch.CupStackingEvalAlignedEnvCfg()
    topup_cfg = branch.CupStackingEvalAlignedTopUpBlueCellEnvCfg()

    eval_positions = eval_cfg.events.domain_randomize_0
    topup_positions = topup_cfg.events.domain_randomize_0

    # Pink keeps the EvalAligned wide eval box (x 9.00-9.20, y 6.38-6.58).
    assert topup_positions["pose_ranges"]["pink_cup"] == eval_positions["pose_ranges"]["pink_cup"]
    assert _actual_box(PINK_INIT_XY, topup_positions["pose_ranges"]["pink_cup"]) == pytest.approx(
        (9.00, 9.20, 6.38, 6.58)
    )
    assert topup_positions["min_distance"] == eval_positions["min_distance"] == 0.11
    assert topup_positions["pose_ranges"]["blue_cup"] != eval_positions["pose_ranges"]["blue_cup"]

    # Full eval lighting range and eval reference weights.
    assert topup_cfg.events.domain_randomize_1 == eval_cfg.events.domain_randomize_1
    light = topup_cfg.events.domain_randomize_1
    assert light["intensity_range"] == (2500.0, 8000.0)
    assert light["color_temperature_range"] == (3000.0, 6500.0)
    assert light["color_variation"] == 0.0 and light["textures"] == []

    assert topup_cfg.reference_weights == {"name": 0.5, "color": 0.5}
    assert topup_cfg.events.domain_randomize_2 == eval_cfg.events.domain_randomize_2
    assert topup_cfg.events.domain_randomize_2["weights"] == {"name": 0.5, "color": 0.5}


def test_eval_aligned_profile_behavior_unchanged(monkeypatch) -> None:
    branch = _load_branch_module(monkeypatch)
    cfg = branch.CupStackingEvalAlignedEnvCfg()

    positions = cfg.events.domain_randomize_0
    assert positions["kind"] == "objects_apart"
    assert positions["min_distance"] == 0.11
    assert positions["pose_ranges"] == branch.WIDE_POSITION_POSE_RANGES
    assert _actual_box(BLUE_INIT_XY, positions["pose_ranges"]["blue_cup"]) == pytest.approx(
        (8.80, 9.00, 6.38, 6.58)
    )
    assert _actual_box(PINK_INIT_XY, positions["pose_ranges"]["pink_cup"]) == pytest.approx(
        (9.00, 9.20, 6.38, 6.58)
    )

    light = cfg.events.domain_randomize_1
    assert light["asset_name"] == "rect_light"
    assert light["intensity_range"] == (2500.0, 8000.0)
    assert light["color_temperature_range"] == (3000.0, 6500.0)
    assert cfg.reference_weights == {"name": 0.5, "color": 0.5}
    assert cfg.events.domain_randomize_2["weights"] == {"name": 0.5, "color": 0.5}
