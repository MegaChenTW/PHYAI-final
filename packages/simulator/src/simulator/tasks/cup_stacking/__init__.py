import gymnasium as gym

from .cup_stacking_branch_env_cfg import BRANCH_TASK_CFGS


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)

# Data-collection-only profiles for the lighting / wide-position branch study.
# See docs/branch_lighting_runbook.md; official evaluation uses eval/*_eval.py.
for _task_id, _cfg_cls in BRANCH_TASK_CFGS.items():
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.cup_stacking_branch_env_cfg:{_cfg_cls.__name__}",
        },
    )
