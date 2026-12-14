import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

import src.tasks

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


parser = argparse.ArgumentParser(description="Export deploy.yaml for a G1 policy.")
parser.add_argument("--task", required=True)
parser.add_argument("--motion-file", type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--device", default="cuda:0")
args = parser.parse_args()

# 学習時の環境と方策設定をロード
cfg = load_env_cfg(args.task, play=True)
cfg.scene.num_envs = 1

is_tracking = "motion" in cfg.commands
is_velocity = "twist" in cfg.commands
if is_tracking:
    if args.motion_file is None or not args.motion_file.is_file():
        parser.error("--motion-file must be an existing NPZ for tracking tasks")
    cfg.commands["motion"].motion_file = str(args.motion_file.resolve())
elif not is_velocity:
    parser.error("Unsupported task: expected a motion or twist command")
elif args.motion_file is not None:
    parser.error("--motion-file is only used by tracking tasks")

agent_cfg = load_rl_cfg(args.task)

assert agent_cfg.clip_actions is None
assert list(cfg.actions) == ["joint_pos"]
assert cfg.actions["joint_pos"].clip is None

env = ManagerBasedRlEnv(
    cfg=cfg,
    device=args.device,
)

robot = env.scene["robot"]
action = env.action_manager.get_term("joint_pos")

joint_names = list(robot.joint_names)

assert len(joint_names) == 29
assert list(action.target_names) == joint_names

# Unitree G1のモータ順序
motor_names = []

for side in ("left", "right"):
    motor_names.extend(
        f"{side}_{name}_joint"
        for name in (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
    )

motor_names.extend(
    f"waist_{name}_joint"
    for name in ("yaw", "roll", "pitch")
)

for side in ("left", "right"):
    motor_names.extend(
        f"{side}_{name}_joint"
        for name in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    )

assert joint_names == motor_names

model = env.sim.mj_model

# 学習環境のアクチュエータからPDゲインを取得
kp = []
kd = []

for name in joint_names:
    joint_id = model.joint(f"robot/{name}").id

    ids = np.flatnonzero(
        (model.actuator_trnid[:, 0] == joint_id)
        & (
            model.actuator_trntype
            == mujoco.mjtTrn.mjTRN_JOINT
        )
    )

    assert len(ids) == 1

    actuator_id = ids[0]

    kp.append(
        float(model.actuator_gainprm[actuator_id, 0])
    )
    kd.append(
        float(-model.actuator_biasprm[actuator_id, 2])
    )


def to_vector(value, size):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    vector = np.asarray(value, dtype=float).reshape(-1)
    if vector.size == 1:
        vector = np.repeat(vector, size)
    assert vector.size == size
    return vector.tolist()


# C++実装が利用する観測名と引数に変換する。
if is_tracking:
    commands = {}
    command_name = "motion"
    command_obs = "motion_command"
else:
    ranges = cfg.commands["twist"].ranges
    commands = {
        "base_velocity": {
            "ranges": {
                "lin_vel_x": list(ranges.lin_vel_x),
                "lin_vel_y": list(ranges.lin_vel_y),
                "ang_vel_z": list(ranges.ang_vel_z),
                "heading": None,
            },
        },
    }
    command_name = "base_velocity"
    command_obs = "velocity_commands"

obs_terms = {
    "command": (command_obs, 58 if is_tracking else 3),
    "base_ang_vel": ("base_ang_vel", 3),
    "joint_pos": ("joint_pos_rel", 29),
    "joint_vel": ("joint_vel_rel", 29),
    "actions": ("last_action", 29),
}
if is_tracking:
    obs_terms["motion_anchor_ori_b"] = ("motion_anchor_ori_b", 6)
else:
    obs_terms["projected_gravity"] = ("projected_gravity", 3)
    obs_terms["phase"] = ("gait_phase", 2)

observations = {}
manager = env.observation_manager
assert manager.group_obs_concatenate["actor"]
for name, shape in zip(
    manager.active_terms["actor"],
    manager.group_obs_term_dim["actor"],
    strict=True,
):
    if name not in obs_terms:
        raise ValueError(f"Unsupported deployment observation: {name}")
    deploy_name, expected_dim = obs_terms[name]
    term = manager.get_term_cfg("actor", name)
    history = max(1, term.history_length)
    assert len(shape) == 1 and shape[0] % history == 0
    assert term.delay_max_lag == 0
    dim = shape[0] // history
    if dim != expected_dim:
        raise ValueError(
            f"Unsupported deployment observation dimension: {name}={dim}, "
            f"expected {expected_dim}"
        )

    params = {}
    if name == "command":
        params["command_name"] = command_name
    elif name == "motion_anchor_ori_b":
        params["command_name"] = "motion"
    elif name == "phase":
        params["period"] = term.params["period"]

    observations[deploy_name] = {
        "params": params,
        "clip": list(term.clip) if term.clip is not None else None,
        "scale": to_vector(term.scale if term.scale is not None else 1.0, dim),
        "history_length": history,
    }

deploy_cfg = {
    "joint_ids_map": list(range(29)),
    "step_dt": float(env.step_dt),
    "stiffness": kp,
    "damping": kd,
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "commands": commands,
    "actions": {
        "JointPositionAction": {
            "clip": None,
            "joint_names": [".*"],
            "scale": to_vector(action.scale, 29),
            "offset": to_vector(action.offset, 29),
            "joint_ids": None,
        },
    },
    "observations": observations,
}

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w") as f:
    yaml.safe_dump(deploy_cfg, f, sort_keys=False)

print("Export completed:", args.output)

env.close()
