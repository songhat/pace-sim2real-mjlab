"""Run the WBOT chirp in mjlab and save PACE excitation data.

  PYTHONPATH=. .venv/bin/python -m wbot_pace.collect --duration 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pace_sim2real.scripts._common import (
  data_path,
  make_env,
  pace_joint_ids,
  pace_position_action,
  prepare_pace_model,
  resolve_device,
)

from .excitation import JOINT_GROUPS, wbot_chirp
from .wbot_pace_env_cfg import TASK_ID, nominal_armature


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--duration", type=float, default=30.0)
  p.add_argument("--min_frequency", type=float, default=0.1)
  p.add_argument("--max_frequency", type=float, default=6.0)
  p.add_argument("--amp_scale", type=float, default=1.0)
  p.add_argument("--excite", choices=sorted(JOINT_GROUPS), default="all")
  p.add_argument("--publish_hz", type=float, default=50.0, help="target update rate (zero-order hold)")
  p.add_argument("--device", type=str, default=None)
  p.add_argument("--output", type=str, default=None)
  return p


def run(args: argparse.Namespace) -> Path:
  device = resolve_device(args.device)
  env = make_env(TASK_ID, 1, device, task_module="wbot_pace")
  try:
    robot = env.scene["robot"]
    joint_ids = pace_joint_ids(robot, env.cfg.sim2real.joint_order, device)
    n = len(joint_ids)
    hold_steps = max(1, round(1.0 / (args.publish_hz * env.physics_dt)))
    time, target = wbot_chirp(
      duration=args.duration,
      dt=env.physics_dt,
      min_frequency=args.min_frequency,
      max_frequency=args.max_frequency,
      amp_scale=args.amp_scale,
      excite=args.excite,
    hold_steps=hold_steps,
      device=device,
    )
    env.reset()
    zeros = torch.zeros((1, n), device=device)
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
    positions = torch.zeros_like(target)
    torques = torch.zeros_like(target)
    for step in range(len(time)):
      positions[step] = robot.data.joint_pos_biased[0, joint_ids]
      env.step(pace_position_action(env, robot, joint_ids, target[step : step + 1]))
      torques[step] = robot.data.qfrc_actuator[0, joint_ids]
      if (step + 1) % int(round(1.0 / env.physics_dt)) == 0:
        print(f"[INFO] {(step + 1) * env.physics_dt:.0f} / {args.duration:.0f} s")

    path = data_path(env.cfg.sim2real.data_dir) if args.output is None else Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
      {"time": time.cpu(), "dof_pos": positions.cpu(), "des_dof_pos": target.cpu()}, path
    )
    torch.save({"torque": torques.cpu()}, path.with_name(path.stem + "_torque.pt"))
    meta = {
      "task": TASK_ID,
      "joint_order": list(env.cfg.sim2real.joint_order),
      "physics_dt": env.physics_dt,
      **{k: getattr(args, k) for k in ("duration", "min_frequency", "max_frequency", "amp_scale", "excite", "publish_hz")},
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[INFO] Saved excitation data to {path}")
    return path
  finally:
    env.close()


def main() -> None:
  run(build_parser().parse_args())


if __name__ == "__main__":
  main()
