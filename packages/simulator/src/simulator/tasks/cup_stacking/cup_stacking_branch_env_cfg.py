"""Branch-specific Cup Stacking **data-collection** profiles.

These task ids exist only to collect the lighting / wide-position datasets for
our Entry Level branch study; they do not change the default
``HCIS-CupStacking-SingleArm-v0`` task or any evaluation file.  All profiles
inherit the shared template, scene, observations, actions, success check and
rollout contract from :mod:`cup_stacking_env_cfg`.

Profiles
--------
Lighting extremes (positions and task-text forms stay at the recording defaults):
    * LightLowWarm  : intensity 2500-3500, color temperature 3000-4000 K
    * LightLowCool  : intensity 2500-3500, color temperature 5500-6500 K
    * LightHighWarm : intensity 6500-8000, color temperature 3000-4000 K
    * LightHighCool : intensity 6500-8000, color temperature 5500-6500 K

Wide positions (lighting and task-text forms stay at the recording defaults):
    * WidePosition  : cups start anywhere inside the public evaluation table
      boxes (blue x 8.80-9.00, y 6.38-6.58; pink x 9.00-9.20, y 6.38-6.58),
      i.e. offsets from the recording init poses reproduced below.

The four extreme corners are inside the public eval lighting range
(2500-8000, 3000-6500 K) but outside the PHYAI26-cs baseline lighting range
(4500-5500, 5300-5900 K).
"""

from isaaclab.utils import configclass

from simulator.utils.domain_randomization import (
    randomize_light_conditions,
    randomize_objects_apart,
)

from .cup_stacking_env_cfg import CupStackingEnvCfg

# Task ids registered in simulator/tasks/cup_stacking/__init__.py and mapped to
# CupStackingStateMachine in scripts/datagen/generate.py.
TASK_ID_LIGHT_LOW_WARM = "HCIS-CupStacking-LightLowWarm-SingleArm-v0"
TASK_ID_LIGHT_LOW_COOL = "HCIS-CupStacking-LightLowCool-SingleArm-v0"
TASK_ID_LIGHT_HIGH_WARM = "HCIS-CupStacking-LightHighWarm-SingleArm-v0"
TASK_ID_LIGHT_HIGH_COOL = "HCIS-CupStacking-LightHighCool-SingleArm-v0"
TASK_ID_WIDE_POSITION = "HCIS-CupStacking-WidePosition-SingleArm-v0"

# Offsets from the recording init poses in cup_stacking_env_cfg.py:
#   blue_cup init (8.95, 6.52) + x[-0.15, 0.05], y[-0.14, 0.06]
#       -> x 8.80-9.00, y 6.38-6.58  (public eval blue box)
#   pink_cup init (9.07, 6.43) + x[-0.07, 0.13], y[-0.05, 0.15]
#       -> x 9.00-9.20, y 6.38-6.58  (public eval pink box)
WIDE_POSITION_POSE_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "blue_cup": {
        "x": (-0.15, 0.05),
        "y": (-0.14, 0.06),
        "z": (0.0, 0.0),
    },
    "pink_cup": {
        "x": (-0.07, 0.13),
        "y": (-0.05, 0.15),
        "z": (0.0, 0.0),
    },
}


def _override_light(
    cfg: CupStackingEnvCfg,
    intensity_range: tuple[float, float],
    color_temperature_range: tuple[float, float],
) -> None:
    """Replace the base cfg's reset light event (``domain_randomize_1``).

    ``domain_randomization`` in LeIsaac attaches reset options in order:
    0 = ``randomize_objects_apart``, 1 = ``randomize_light_conditions``,
    2 = ``choose_object_reference_forms``.  We only swap term 1 so the
    positions and task-text forms remain the recording defaults.
    """
    cfg.events.domain_randomize_1 = randomize_light_conditions(
        "rect_light",
        intensity_range=intensity_range,
        color_variation=0.0,
        textures=[],
        color_temperature_range=color_temperature_range,
    )


@configclass
class CupStackingLightLowWarmEnvCfg(CupStackingEnvCfg):
    """Low intensity (2500-3500), warm (3000-4000 K); positions/references unchanged."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _override_light(self, (2500.0, 3500.0), (3000.0, 4000.0))


@configclass
class CupStackingLightLowCoolEnvCfg(CupStackingEnvCfg):
    """Low intensity (2500-3500), cool (5500-6500 K); positions/references unchanged."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _override_light(self, (2500.0, 3500.0), (5500.0, 6500.0))


@configclass
class CupStackingLightHighWarmEnvCfg(CupStackingEnvCfg):
    """High intensity (6500-8000), warm (3000-4000 K); positions/references unchanged."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _override_light(self, (6500.0, 8000.0), (3000.0, 4000.0))


@configclass
class CupStackingLightHighCoolEnvCfg(CupStackingEnvCfg):
    """High intensity (6500-8000), cool (5500-6500 K); positions/references unchanged."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _override_light(self, (6500.0, 8000.0), (5500.0, 6500.0))


@configclass
class CupStackingWidePositionEnvCfg(CupStackingEnvCfg):
    """Eval-box wide cup positions; lighting/references remain recording defaults."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.events.domain_randomize_0 = randomize_objects_apart(
            pose_ranges=WIDE_POSITION_POSE_RANGES,
            min_distance=0.11,
        )


BRANCH_TASK_CFGS = {
    TASK_ID_LIGHT_LOW_WARM: CupStackingLightLowWarmEnvCfg,
    TASK_ID_LIGHT_LOW_COOL: CupStackingLightLowCoolEnvCfg,
    TASK_ID_LIGHT_HIGH_WARM: CupStackingLightHighWarmEnvCfg,
    TASK_ID_LIGHT_HIGH_COOL: CupStackingLightHighCoolEnvCfg,
    TASK_ID_WIDE_POSITION: CupStackingWidePositionEnvCfg,
}
