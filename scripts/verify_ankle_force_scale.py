#!/usr/bin/env python3
"""Verify ankle_pitch post-PD torque is scaled every physics step."""

from __future__ import annotations

import os

os.environ.setdefault("PACE_ROBOT_NAME", "h5_20dof")
os.environ.setdefault(
  "PACE_ROBOT_XML",
  "/home/songhat/code_workspace/unitree_rl_mjlab/src/assets/robots/H5/xmls/h5_20dof.xml",
)
os.environ["PACE_ANKLE_PITCH_FORCE_SCALE"] = "0.75"

from dataclasses import replace

import numpy as np
import torch
from mjlab.actuator import DcMotorActuator

from pace_sim2real.scripts._common import (
  make_env,
  pace_joint_ids,
  pace_position_action,
  prepare_pace_model,
  resolve_device,
)
from wbot_pace.excitation import wbot_chirp
from wbot_pace.wbot_pace_env_cfg import JOINT_ORDER, TASK_ID, nominal_armature

RECS: list[tuple[float, float, float]] = []


def main() -> None:
  device = resolve_device("cuda:0")
  env = make_env(TASK_ID, 1, device, task_module="wbot_pace")
  robot = env.scene["robot"]
  act = next(a for a in robot.actuators if "ankle_pitch" in str(a.cfg.joint_names_expr))
  print("ankle force_scale=", act.cfg.force_scale)
  assert abs(float(act.cfg.force_scale) - 0.75) < 1e-12

  def logged_compute(cmd):
    c = cmd
    if act._torque_delay_buffer is not None:
      act._torque_delay_buffer.append(cmd.position_target)
      c = replace(cmd, position_target=act._torque_delay_buffer.compute())
    raw = DcMotorActuator.control_law(
      {
        "stiffness": act.stiffness,
        "damping": act.damping,
        "force_limit": act.force_limit,
        "saturation_effort": act.saturation_effort,
        "velocity_limit_motor": act.velocity_limit_motor,
      },
      c,
    )
    scale = float(act.cfg.force_scale)
    out = raw * scale
    mask = raw.abs() > 1e-8
    if mask.any():
      ratio = (out / raw)[mask]
      RECS.append((float(ratio.min()), float(ratio.max()), float(ratio.mean())))
    return out

  act.compute = logged_compute
  joint_ids = pace_joint_ids(robot, list(JOINT_ORDER), device)
  env.reset()
  n = len(joint_ids)
  zeros = torch.zeros((1, n), device=device)
  time, target = wbot_chirp(
    duration=3.0,
    dt=env.physics_dt,
    min_frequency=0.15,
    max_frequency=0.6,
    amp_scale=1.0,
    excite="ankle_pitch",
    hold_steps=4,
    device=device,
  )
  prepare_pace_model(
    env,
    robot,
    joint_ids,
    armature=nominal_armature().to(device).unsqueeze(0),
    damping=zeros,
    friction=zeros,
    bias=zeros,
    delay=torch.zeros((1, 1), device=device),
    initial_encoder_position=target[:1],
  )
  for step in range(len(time)):
    env.step(pace_position_action(env, robot, joint_ids, target[step : step + 1]))

  R = np.array(RECS)
  print(f"nonzero-torque compute calls: {len(R)}")
  print(f"out/raw min={R[:, 0].min():.6f} max={R[:, 1].max():.6f} mean={R[:, 2].mean():.6f}")
  ok = bool(np.allclose(R[:, 0], 0.75) and np.allclose(R[:, 1], 0.75))
  print(f"exactly 0.75 every element every step: {ok}")
  env.close()
  if not ok:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
