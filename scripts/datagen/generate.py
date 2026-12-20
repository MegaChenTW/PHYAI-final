"""
References: https://github.com/LightwheelAI/leisaac
Unified data generation script using state machines.

Selects the state machine for --task and runs --num_demos episodes. The task's
reset events randomize the object positions at the start of every episode.

With --num_envs N, the N envs run one episode each per round, in lockstep
(the state machine steps all envs together and the round ends when it is
done). Each env's episode is judged and recorded on its own: a round records
the envs that succeeded. --num_demos counts episodes over all envs and is
rounded up to whole rounds.

Usage:
    python scripts/datagen/generate.py \
        --task HCIS-CupStacking-SingleArm-v0 --num_demos 10 \
        --num_envs 1 --device cuda --enable_cameras \
        --record --use_lerobot_recorder --lerobot_dataset_repo_id <hf_user>/cup_stacking
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import os
import signal
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="State machine data generation for LeIsaac tasks.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed for the environment.")
parser.add_argument("--record", action="store_true", help="Whether to enable record function.")
parser.add_argument("--step_hz", type=int, default=60, help="Environment stepping rate in Hz.")
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/dataset.hdf5", help="File path to export recorded demos."
)
parser.add_argument("--resume", action="store_true", help="Whether to resume recording in the existing dataset file.")
parser.add_argument(
    "--num_demos",
    type=int,
    default=0,
    help="Number of episodes to run (successful or not).",
)
parser.add_argument("--quality", action="store_true", help="Whether to enable quality render mode.")
parser.add_argument("--use_lerobot_recorder", action="store_true", help="Whether to use lerobot recorder.")
parser.add_argument("--lerobot_dataset_repo_id", type=str, default=None, help="Lerobot Dataset repository ID.")
parser.add_argument("--lerobot_dataset_fps", type=int, default=60, help="Lerobot Dataset frames per second (one frame per env.step at 60 Hz).")

AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--cup_target", type=int, help="Stop after saving N demonstrations meeting the public final cup geometry (bounded by --num_demos).")
parser.add_argument("--cup_sampling", choices=("default", "random", "targeted", "balanced", "recovery"), default="default")
parser.add_argument("--cup_feedback", help="Frozen development regions.csv for the targeted or recovery modes")
parser.add_argument("--cup_probe", help="One batch of fixed starts for a non-training expert diagnostic")
parser.add_argument("--cup_early_descent", type=int, choices=(0, 15), default=0)
parser.add_argument("--cup_close_delay", type=int, choices=(0, 15), default=0)
args_cli = parser.parse_args()
if args_cli.cup_probe and (
    args_cli.task != "HCIS-CupStacking-SingleArm-v0" or args_cli.record or args_cli.cup_sampling != "default"
    or args_cli.num_demos != args_cli.num_envs
):
    parser.error("--cup_probe requires a single non-recording batch of Cup Stacking demonstrations")
if args_cli.cup_early_descent and (not args_cli.cup_probe or args_cli.cup_close_delay):
    parser.error("Earlier descent is an independent expert diagnostic only")
if args_cli.cup_close_delay and not args_cli.cup_probe and args_cli.cup_sampling not in ("balanced", "recovery"):
    parser.error("Delayed closure requires --cup_probe or an explicit extension profile")
if args_cli.cup_sampling != "default" and not args_cli.cup_target:
    parser.error("Additional sampling profiles require --cup_target")
if (args_cli.cup_sampling in ("targeted", "recovery")) != bool(args_cli.cup_feedback):
    parser.error("Specify --cup_feedback only and always with targeted or recovery sampling")
if args_cli.cup_target is not None and (
    args_cli.task != "HCIS-CupStacking-SingleArm-v0" or not args_cli.record or not args_cli.use_lerobot_recorder
    or args_cli.resume or not 0 < args_cli.cup_target <= args_cli.num_demos
):
    parser.error("--cup_target requires a new Cup Stacking LeRobot recording with sufficient attempts")

app_launcher_args = vars(args_cli)
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.managers import EnhanceDatasetExportMode, StreamingRecorderManager

from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
from simulator.datagen.state_machine.cutlery_arrangement import CutleryArrangementStateMachine
from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine
from simulator.utils.cup_capture import CupCapture

# Maps gym task id → (StateMachineClass, device_type)
TASK_REGISTRY = {
    "HCIS-CupStacking-SingleArm-v0": (CupStackingStateMachine, "keyboard"),
    "HCIS-ToyBlocksCollection-SingleArm-v0": (ToyBlocksCollectionStateMachine, "keyboard"),
    "HCIS-CutleryArrangement-SingleArm-v0": (CutleryArrangementStateMachine, "keyboard"),
}

class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        """Attempt to sleep at the specified rate in hz."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def auto_terminate(env: ManagerBasedRLEnv | DirectRLEnv, success: bool | torch.Tensor):
    """Set the success term the recorder reads at the next reset: one bool for every env, or a (num_envs,) mask."""
    if isinstance(success, torch.Tensor):
        mask = success.to(device=env.device, dtype=torch.bool).clone()
    else:
        mask = torch.full((env.num_envs,), bool(success), dtype=torch.bool, device=env.device)
    if hasattr(env, "termination_manager"):
        if "success" not in env.termination_manager.active_terms:
            return  # not recording: success term was removed in the env cfg
        env.termination_manager.set_term_cfg("success", TerminationTermCfg(func=lambda env: mask))
        env.termination_manager.compute()
    elif hasattr(env, "_get_dones"):
        env.cfg.return_success_status = bool(mask.all().item())


def _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name):
    """Configure termination and recorder settings on env_cfg."""
    if is_direct_env:
        env_cfg.never_time_out = True
        env_cfg.auto_terminate = True
    else:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None

    if args_cli.record:
        if args_cli.use_lerobot_recorder:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        else:
            if args_cli.resume:
                env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_ALL_RESUME
                assert os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file does not exist, please don't use '--resume' if you want to record a new dataset"
            else:
                env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
                assert not os.path.exists(
                    args_cli.dataset_file
                ), "the dataset file already exists, please use '--resume' to resume recording"
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_file_name
        if is_direct_env:
            env_cfg.return_success_status = False
        else:
            if not hasattr(env_cfg.terminations, "success"):
                setattr(env_cfg.terminations, "success", None)
            env_cfg.terminations.success = TerminationTermCfg(
                func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            )
    else:
        env_cfg.recorders = None


def _replace_recorder_manager(env, env_cfg, args_cli):
    """Replace the default recorder manager with streaming or lerobot recorder."""
    del env.recorder_manager
    if args_cli.use_lerobot_recorder:
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from simulator.utils.lerobot_recorder import LeRobotRecorderManager

        dataset_cfg = LeRobotDatasetCfg(
            repo_id=args_cli.lerobot_dataset_repo_id,
            fps=args_cli.lerobot_dataset_fps,
        )
        env.recorder_manager = LeRobotRecorderManager(env_cfg.recorders, dataset_cfg, env)
        if args_cli.cup_sampling != "default":
            # The additional sets use the same PNG and AV1 settings while overlapping PNG writes.
            dataset = env.recorder_manager._dataset_file_handler._lerobot_dataset
            dataset.start_image_writer(num_processes=0, num_threads=8)
    else:
        env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
        env.recorder_manager.flush_steps = 100
        env.recorder_manager.compression = "lzf"


# z below which a task object is considered to have fallen off the table.
# Objects sit at object_z ≈ 0.05; anything under the table surface trips this.
_FALL_THRESHOLD_Z: float = 0.0


def _any_object_fell(env, object_names, z_threshold: float) -> bool:
    """Return True if any named scene object has root_pos_w.z below z_threshold."""
    for name in object_names:
        try:
            obj = env.scene[name]
        except KeyError:
            continue
        if torch.any(obj.data.root_pos_w[:, 2] < z_threshold).item():
            return True
    return False


def _on_episode_done(
    env,
    sm,
    args_cli,
    episodes,
    next_episode_idx,
    resume_recorded_demo_count,
    current_recorded_demo_count,
    start_record_state,
    capture,
    end_reason,
):
    """Handle end-of-episode logic.

    Returns (next_episode_idx, current_recorded_demo_count, start_record_state, should_break,
    success per env as a list of bools).
    """
    total_episodes = len(episodes)

    try:
        success_mask = sm.success_mask(env).bool()
    except Exception as e:
        print("Success check failed:", e)
        success_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    reasons = [end_reason] * env.num_envs
    if args_cli.cup_target is not None:
        # Apply an additional quality screen only during collection.
        delta = env.scene["blue_cup"].data.root_pos_w - env.scene["pink_cup"].data.root_pos_w
        strict = (delta[:, :2].abs() <= 0.02).all(dim=1) & (delta[:, 2] >= 0.08) & (delta[:, 2] <= 0.10)
        remaining = args_cli.cup_target - current_recorded_demo_count
        for e, (passed, placed) in enumerate(zip(success_mask.tolist(), strict.tolist())):
            if not passed:
                reasons[e] = "script_check_failed" if end_reason == "state_machine_done" else end_reason
            elif not placed or remaining == 0:
                success_mask[e] = False
                reasons[e] = "final_geometry" if not placed else "quota_complete"
            else:
                remaining -= 1
    successes = success_mask.tolist()
    if args_cli.cup_sampling in ("targeted", "balanced"):
        for e, ok in enumerate(successes):
            if ok:
                env._cup_sampler.accept(env._cup_recorded_starts[e])
    success = any(successes)
    for env_id, ok in enumerate(successes):
        capture.finish(env_id, "succeeded" if ok else "failed", reasons[env_id])

    if env.num_envs == 1:
        print("Episode success!" if success else "Episode failed!")
    else:
        print(f"Round done: {sum(successes)}/{env.num_envs} envs succeeded "
              f"(envs {[i for i, ok in enumerate(successes) if ok]}).")

    if start_record_state:
        if args_cli.record:
            print("Stop Recording!!!")
        start_record_state = False

    if args_cli.record and success:
        auto_terminate(env, success_mask)
        current_recorded_demo_count += sum(successes)
    else:
        auto_terminate(env, False)

    if (
        args_cli.record
        and env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        > current_recorded_demo_count
    ):
        current_recorded_demo_count = (
            env.recorder_manager.exported_successful_episode_count + resume_recorded_demo_count
        )
        print(f"Recorded {current_recorded_demo_count} successful demonstrations.")

    # RecorderManager exports the episode from its pre-reset hook.  In
    # particular, LeRobotRecorderManager.finalize() only finalizes the dataset
    # writer; it does not export an episode that never reached reset.  Always
    # reset here, including after the final attempt, so the final successful
    # episode is flushed to parquet/video before leaving the loop.
    if args_cli.cup_sampling != "default":
        # Wait before the recorder can discard or rename any parallel slot's frame directory.
        env.recorder_manager._dataset_file_handler._lerobot_dataset._wait_image_writer()
    env.reset()
    sm.reset()
    auto_terminate(env, False)

    # This round ran episodes next_episode_idx .. next_episode_idx + num_envs - 1.
    if args_cli.cup_target and current_recorded_demo_count >= args_cli.cup_target:
        print(f"Reached {args_cli.cup_target} accepted demonstrations.")
        return next_episode_idx, current_recorded_demo_count, start_record_state, True, successes
    if next_episode_idx + env.num_envs - 1 >= total_episodes:
        print(f"Completed all {total_episodes} episodes. Exiting the app.")
        return next_episode_idx, current_recorded_demo_count, start_record_state, True, successes

    next_episode_idx += env.num_envs

    return next_episode_idx, current_recorded_demo_count, start_record_state, False, successes


def main():
    """Run a state machine in a LeIsaac manipulation environment."""
    task_name = args_cli.task
    if task_name not in TASK_REGISTRY:
        raise ValueError(
            f"Task '{task_name}' is not registered in TASK_REGISTRY.\nAvailable tasks: {list(TASK_REGISTRY.keys())}"
        )
    SMClass, device = TASK_REGISTRY[task_name]

    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    env_cfg = parse_env_cfg(task_name, device=args_cli.device, num_envs=args_cli.num_envs)
    # Same action space, gravity and gripper settings as scripts/rollout.py.
    env_cfg.use_teleop_device(device)
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int(time.time())
    if args_cli.cup_sampling != "default" or args_cli.cup_probe:
        from simulator.utils.cup_sampling import place_cups, recovery_delay

        event = env_cfg.events.domain_randomize_0
        if event.func.__name__ != "reset_objects_apart":
            raise ValueError("Expected the cup position reset event")
        event.func = place_cups
        event.params = {"feedback": args_cli.cup_feedback or ""}
        if args_cli.cup_sampling in ("balanced", "recovery"):
            event.params[args_cli.cup_sampling] = True
            light = env_cfg.events.domain_randomize_1
            if light.func.__name__ != "randomize_light" or light.params["asset_cfg"].name != "rect_light":
                raise ValueError("Expected the existing RectLight event")
            light.params.update(intensity_range=(2500.0, 8000.0), color_temperature_range=(3000.0, 6500.0))
            print(f"[{args_cli.cup_sampling}] RectLight 2500–8000, 3000–6500 K", flush=True)
        if args_cli.cup_probe:
            event.params["probe"] = args_cli.cup_probe

    if args_cli.num_demos <= 0:
        raise ValueError("--num_demos must be greater than 0.")
    episodes = list(range(args_cli.num_demos))

    is_direct_env = "Direct" in task_name
    _configure_env_cfg(env_cfg, args_cli, is_direct_env, output_dir, output_file_name)

    env: ManagerBasedRLEnv | DirectRLEnv = gym.make(task_name, cfg=env_cfg).unwrapped

    if args_cli.record:
        _replace_recorder_manager(env, env_cfg, args_cli)

    rate_limiter = RateLimiter(args_cli.step_hz)

    if hasattr(env, "initialize"):
        env.initialize()

    # one-time state machine setup (e.g. FK calibration)
    sm = SMClass()
    if args_cli.cup_probe or args_cli.cup_sampling in ("balanced", "recovery"):
        if sm._events_dt != [160, 80, 20, 100, 120, 40, 80]:
            raise ValueError("Unrecognized expert phase durations")
    if args_cli.cup_probe or args_cli.cup_sampling == "balanced":
        sm._events_dt[0] -= args_cli.cup_early_descent
        sm._events_dt[1] += args_cli.cup_early_descent + args_cli.cup_close_delay
        sm._events_dt[6] -= args_cli.cup_close_delay
        profile = "expert diagnostic" if args_cli.cup_probe else "balanced"
        print(f"[{profile}] phase durations {sm._events_dt}", flush=True)
    sm.setup(env)
    env.reset()
    sm.reset()

    fall_check_object_names = tuple(getattr(sm, "task_object_names", ()))

    resume_recorded_demo_count = 0
    if args_cli.record and args_cli.resume:
        resume_recorded_demo_count = env.recorder_manager._dataset_file_handler.get_num_episodes()
        print(f"Resume recording from existing dataset file with {resume_recorded_demo_count} demonstrations.")
    current_recorded_demo_count = resume_recorded_demo_count

    next_episode_idx = min(resume_recorded_demo_count, len(episodes))
    if next_episode_idx >= len(episodes):
        print(f"Resume count {next_episode_idx} ≥ total episodes {len(episodes)}; nothing to do.")
        env.close()
        simulation_app.close()
        return
    next_episode_idx += 1

    capture = CupCapture(env, args_cli)
    end_reason = "state_machine_done"
    start_record_state = False
    interrupted = False

    def signal_handler(signum, frame):
        """Handle SIGINT (Ctrl+C) signal."""
        nonlocal interrupted
        interrupted = True
        print("\n[INFO] KeyboardInterrupt (Ctrl+C) detected. Cleaning up resources...")

    original_sigint_handler = signal.signal(signal.SIGINT, signal_handler)
    cnt = 1
    success_ID = []
    try:
        while simulation_app.is_running() and not simulation_app.is_exiting() and not interrupted:
            with torch.inference_mode():
                if sm.is_episode_done:
                    (
                        next_episode_idx,
                        current_recorded_demo_count,
                        start_record_state,
                        should_break,
                        successes,
                    ) = _on_episode_done(
                        env,
                        sm,
                        args_cli,
                        episodes,
                        next_episode_idx,
                        resume_recorded_demo_count,
                        current_recorded_demo_count,
                        start_record_state,
                        capture,
                        end_reason,
                    )
                    for success in successes:
                        if success:
                            print(f"\033[92m[Data Usage]{cnt}/{len(episodes)} success.\033[0m")
                            success_ID.append(cnt)
                        else:
                            print(f"\033[91m[Data Usage]{cnt}/{len(episodes)} fail.\033[0m")
                        cnt += 1
                    if should_break:
                        break
                else:
                    if not start_record_state:
                        if args_cli.cup_sampling == "recovery":
                            from simulator.utils.scene_factors import light_values

                            batch = (next_episode_idx - 1) // env.num_envs
                            if env._cup_sampler.batch_index != batch + 1:
                                raise ValueError("Unexpected implicit sampling before an expert batch")
                            delay = recovery_delay(batch, args_cli.cup_close_delay)
                            sm._events_dt[1] = 80 + delay
                            sm._events_dt[6] = 80 - delay
                            print(f"[recovery] batch {batch} phase durations {sm._events_dt}", flush=True)
                            if os.environ.get("CUP_AUDIT"):
                                # Include rejected starts, whose frames never enter the dataset.
                                journal = Path(os.environ["CUP_AUDIT"]).with_name("recovery.jsonl")
                                values = light_values(env.scene, "rect_light", range(env.num_envs))
                                row = {"batch": batch, "durations": sm._events_dt, "lights": values}
                                with journal.open("a" if batch else "x") as file:
                                    file.write(json.dumps(row, allow_nan=False) + "\n")
                        capture.start_round(next_episode_idx - 1, env.num_envs)
                        end_reason = "state_machine_done"
                        if args_cli.record:
                            print("Start Recording!!!")
                        start_record_state = True
                        round_step = 0

                    sm.pre_step(env)
                    actions = sm.get_action(env)
                    env.step(actions)
                    round_step += 1
                    if args_cli.cup_sampling in ("targeted", "balanced") and round_step == env.recorder_manager._skip_frames + 1:
                        starts = {
                            k: (env.scene[k].data.root_pos_w - env.scene.env_origins)[:, :2].tolist()
                            for k in ("blue_cup", "pink_cup")
                        }
                        env._cup_recorded_starts = [
                            {k: values[i] for k, values in starts.items()} for i in range(env.num_envs)
                        ]
                    capture.step(phase=getattr(sm, "_event", None))
                    sm.advance()

                    if fall_check_object_names and _any_object_fell(
                        env, fall_check_object_names, _FALL_THRESHOLD_Z
                    ):
                        print(
                            "[INFO] Task object fell off the table; aborting this "
                            "episode and skipping to next."
                        )
                        end_reason = "object_fell"
                        sm._episode_done = True

                if rate_limiter:
                    rate_limiter.sleep(env)

            if interrupted:
                break
    except Exception as e:
        import traceback

        print(f"\n[ERROR] An error occurred: {e}\n")
        traceback.print_exc()
        print("[INFO] Cleaning up resources...")
    finally:
        signal.signal(signal.SIGINT, original_sigint_handler)
        capture.close()
        if args_cli.cup_sampling != "default":
            env.recorder_manager._dataset_file_handler._lerobot_dataset.stop_image_writer()
        if args_cli.record and hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        env.close()
        simulation_app.close()

    print(f"Successful episodes: {success_ID}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
