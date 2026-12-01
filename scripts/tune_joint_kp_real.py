#!/usr/bin/env python3
"""Export a single-group chirp traj with overridden kp/kd for real-robot tuning."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from wbot_pace.excitation import JOINT_GROUPS, wbot_chirp
from wbot_pace.wbot_pace_env_cfg import JOINT_ORDER, motor_groups

PHYSICS_DT = 0.005


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--excite", required=True, choices=sorted(JOINT_GROUPS))
  p.add_argument("--kp", type=float, required=True, help="kp for excited joints")
  p.add_argument("--kd", type=float, required=True, help="kd for excited joints")
  p.add_argument("--duration", type=float, default=12.0)
  p.add_argument("--min_frequency", type=float, default=0.15)
  p.add_argument("--max_frequency", type=float, default=0.6)
  p.add_argument("--amp_scale", type=float, default=1.0)
  p.add_argument("--publish_hz", type=float, default=50.0)
  p.add_argument("--output", type=str, required=True)
  p.add_argument(
    "--hold_kp_ankle_pitch",
    type=float,
    default=150.0,
    help="hold ankle_pitch at tuned kp (0=keep default)",
  )
  p.add_argument("--hold_kd_ankle_pitch", type=float, default=2.0)
  args = p.parse_args()

  hold_steps = max(1, round(1.0 / (args.publish_hz * PHYSICS_DT)))
  time, target = wbot_chirp(
    duration=args.duration,
    dt=PHYSICS_DT,
    min_frequency=args.min_frequency,
    max_frequency=args.max_frequency,
    amp_scale=args.amp_scale,
    excite=args.excite,
    hold_steps=hold_steps,
  )
  groups = motor_groups()
  kp = np.array([g.kp for g in groups], dtype=np.float64)
  kd = np.array([g.kd for g in groups], dtype=np.float64)
  excited = set(JOINT_GROUPS[args.excite])
  for i, name in enumerate(JOINT_ORDER):
    if name in excited:
      kp[i], kd[i] = args.kp, args.kd
    elif args.hold_kp_ankle_pitch > 0 and "ankle_pitch" in name:
      kp[i], kd[i] = args.hold_kp_ankle_pitch, args.hold_kd_ankle_pitch
  meta = {
    "joint_order": list(JOINT_ORDER),
    "dt": PHYSICS_DT,
    "publish_stride": hold_steps,
    "duration": args.duration,
    "min_frequency": args.min_frequency,
    "max_frequency": args.max_frequency,
    "amp_scale": args.amp_scale,
    "excite": args.excite,
    "publish_hz": args.publish_hz,
    "kp_kd_override": {
      "excited": {"kp": args.kp, "kd": args.kd},
      "ankle_pitch_hold": {
        "kp": args.hold_kp_ankle_pitch,
        "kd": args.hold_kd_ankle_pitch,
      },
    },
  }
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out,
    time=time.numpy().astype(np.float64),
    target=target.numpy().astype(np.float64),
    kp=kp,
    kd=kd,
    meta=np.array(json.dumps(meta)),
  )
  print(f"[INFO] {out}: excite={args.excite} kp={args.kp} kd={args.kd}")
  for i, name in enumerate(JOINT_ORDER):
    if name in excited or "ankle_pitch" in name:
      print(f"  {name:28s} kp={kp[i]:.3f} kd={kd[i]:.3f}")


if __name__ == "__main__":
  main()
