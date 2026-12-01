"""WBOT 20-DoF PACE task: fixed-base (hung) robot, PD gains from deployment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.viewer import ViewerConfig

from pace_sim2real.tasks.manager_based.pace.pace_sim2real_env_cfg import (
    PaceCfg,
    PaceSim2realEnvCfg,
    PaceSim2realSceneCfg,
    _default_pace_manager_terms,
)

from .command_delay_motor import CommandDelayPaceMotorCfg

TASK_ID = "Pace-Wbot-20DoF-v0"

ASSET_DIR = Path(__file__).parent / "assets" / "wbot_20dof"
WBOT_20DOF_XML = ASSET_DIR / "wbot_20dof.xml"
# Optional overrides for H5 (or other clones with the same 20-DoF joint names):
#   PACE_ROBOT_XML=/path/to/h5_20dof.xml PACE_ROBOT_NAME=h5_20dof
PACE_ROBOT_XML = Path(os.environ["PACE_ROBOT_XML"]) if os.environ.get("PACE_ROBOT_XML") else WBOT_20DOF_XML
PACE_ROBOT_NAME = os.environ.get("PACE_ROBOT_NAME", "wbot_20dof")

# Height of the fixed pelvis [m]; the standing pelvis is at 0.595 m, so the feet
# hang ~0.4 m above the floor.
HANG_HEIGHT = 1.0

# Deployment joint order (params/deployment_alignment.yaml).
JOINT_ORDER = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
)

MAX_DELAY_STEPS = 10


@dataclass(frozen=True)
class MotorGroup:
  joints: tuple[str, ...]
  kp: float
  kd: float
  effort_limit: float
  armature: float


# kp / kd from deployment_alignment; armature is the training nominal (PACE fits its own).
# effort_limit: WBOT nameplate by default; H5 uses higher URDF ceilings when
# PACE_ROBOT_NAME starts with "h5".
_H5 = PACE_ROBOT_NAME.lower().startswith("h5")
MOTOR_GROUPS = {
  "E4315": MotorGroup(
    (".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_knee_joint"),
    20.832, 2.487, 75.0 if _H5 else 65.0, 0.03298,
  ),
  # hip_yaw / ankle_pitch: armature-recipe 4 Hz (15.3/1.826). Optional override:
  #   PACE_ANKLE_PITCH_KP / PACE_ANKLE_PITCH_KD
  "E4310_YAW": MotorGroup(
    (".*_hip_yaw_joint",),
    15.3, 1.826, 36.0 if _H5 else 28.0, 0.02422,
  ),
  "E4310_ANKLE_PITCH": MotorGroup(
    (".*_ankle_pitch_joint",),
    float(os.environ["PACE_ANKLE_PITCH_KP"])
    if os.environ.get("PACE_ANKLE_PITCH_KP")
    else 15.3,
    float(os.environ["PACE_ANKLE_PITCH_KD"])
    if os.environ.get("PACE_ANKLE_PITCH_KD")
    else 1.826,
    36.0 if _H5 else 28.0,
    0.02422,
  ),
  "E2806": MotorGroup((".*_ankle_roll_joint",), 3.542, 0.423, 12.0 if _H5 else 8.0, 0.005608),
  "RS00": MotorGroup(
    (".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
    3.948, 0.251, 14.0 if _H5 else 10.0, 0.001,
  ),
  "EL05": MotorGroup(
    (".*_shoulder_yaw_joint", ".*_elbow_joint"),
    2.763, 0.176, 5.0 if _H5 else 4.0, 0.0007,
  ),
}


def motor_groups() -> list[MotorGroup]:
  """Motor group per JOINT_ORDER entry."""
  import re

  return [
    next(g for g in MOTOR_GROUPS.values() if any(re.fullmatch(p, name) for p in g.joints))
    for name in JOINT_ORDER
  ]


def nominal_armature() -> torch.Tensor:
  """Training armature per JOINT_ORDER entry."""
  return torch.tensor([g.armature for g in motor_groups()], dtype=torch.float32)


def get_spec() -> mujoco.MjSpec:
  """20-DoF robot with the free joint removed, so the pelvis is welded to the world."""
  spec = mujoco.MjSpec.from_file(str(PACE_ROBOT_XML))
  free = next((j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE), None)
  if free is not None:
    spec.delete(free)
  else:
    # Older WBOT asset names the free joint explicitly.
    try:
      spec.delete(spec.joint("floating_base_joint"))
    except Exception:
      pass
  spec.modelname = f"{PACE_ROBOT_NAME}_pace"
  return spec


def get_pace_spec() -> mujoco.MjSpec:
  """Fitting model: the excitation is contact-free, so self-collisions are disabled."""
  spec = get_spec()
  for geom in spec.geoms:
    geom.contype = 0
    geom.conaffinity = 0
  return spec


def _actuators() -> tuple[CommandDelayPaceMotorCfg, ...]:
  # Training uses a pure effort clip (no torque-speed curve), so the DC-motor
  # curve is pushed out of reach: saturation = effort, no-load speed 1e3 rad/s.
  # Optional linkage transmission: PACE_ANKLE_PITCH_FORCE_SCALE multiplies the
  # post-PD torque on ankle_pitch every physics step (default 1.0).
  ankle_force_scale = float(os.environ.get("PACE_ANKLE_PITCH_FORCE_SCALE", "1.0"))
  out = []
  for name, g in MOTOR_GROUPS.items():
    out.append(
      CommandDelayPaceMotorCfg(
        joint_names_expr=g.joints,
        saturation_effort=g.effort_limit,
        effort_limit=g.effort_limit,
        velocity_limit=1.0e3,
        stiffness=g.kp,
        damping=g.kd,
        encoder_bias=0.0,
        armature=g.armature,
        friction=0.0,
        viscous_friction=0.0,
        max_delay=MAX_DELAY_STEPS,
        force_scale=ankle_force_scale if name == "E4310_ANKLE_PITCH" else 1.0,
      )
    )
  return tuple(out)


def get_wbot_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_pace_spec,
    articulation=EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=1.0),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, HANG_HEIGHT), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
    ),
  )


def _wbot_bounds() -> torch.Tensor:
  """[armature | viscous damping | Coulomb friction | encoder bias] x 20, then delay."""
  n = len(JOINT_ORDER)
  legs = torch.tensor([i < 12 for i in range(n)])
  bounds = torch.zeros((4 * n + 1, 2), dtype=torch.float32)
  # PD torques are explicit: kd * dt / (I_link + armature) must stay below 2.
  # hip_yaw / ankle links are light enough to violate that near zero armature.
  bounds[:n, 0] = 0.3 * nominal_armature()
  # Arm armature / bias fits approached 0.02 / 0.1 in the 20-joint fit.
  bounds[:n, 1] = torch.where(legs, 0.1, 0.05)
  bounds[n : 2 * n, 1] = torch.where(legs, 2.0, 0.5)
  bounds[2 * n : 3 * n, 1] = torch.where(legs, 1.0, 0.3)
  bounds[3 * n : 4 * n, 1] = torch.where(legs, 0.1, 0.2)
  bounds[3 * n : 4 * n, 0] = -bounds[3 * n : 4 * n, 1]
  bounds[4 * n, 1] = float(MAX_DELAY_STEPS - 2)
  return bounds


@dataclass(kw_only=True)
class WbotPaceCfg(PaceCfg):
  robot_name: str = field(default_factory=lambda: PACE_ROBOT_NAME)
  data_dir: str = "wbot_20dof_sim/chirp_data.pt"
  joint_order: list[str] = field(default_factory=lambda: list(JOINT_ORDER))
  bounds_params: torch.Tensor = field(default_factory=_wbot_bounds)


@dataclass(kw_only=True)
class WbotPaceSceneCfg(PaceSim2realSceneCfg):
  robot: EntityCfg = field(default_factory=get_wbot_robot_cfg)


@dataclass(kw_only=True)
class WbotPaceEnvCfg(PaceSim2realEnvCfg):
  scene: WbotPaceSceneCfg = field(default_factory=WbotPaceSceneCfg)
  sim2real: WbotPaceCfg = field(default_factory=WbotPaceCfg)
  viewer: ViewerConfig = field(
    default_factory=lambda: ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="pelvis",
      distance=1.6,
      elevation=-10.0,
      azimuth=135.0,
    )
  )

  def __post_init__(self) -> None:
    super().__post_init__()
    observations, _, rewards, _ = _default_pace_manager_terms(tuple(self.sim2real.joint_order))
    self.observations = observations
    self.rewards = rewards
    # Same physics step as WBOT training (dt_sim = 0.005 s); PACE needs real
    # data resampled to this rate.
    self.sim.dt = 0.005
    self.sim.njmax = 64


def wbot_pace_env_cfg(play: bool = False, num_envs: int = 1) -> WbotPaceEnvCfg:
  cfg = WbotPaceEnvCfg(scene=WbotPaceSceneCfg(num_envs=num_envs))
  if play:
    cfg.episode_length_s = 1.0e9
  return cfg
