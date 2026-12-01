"""Export the WBOT chirp (same signal as wbot_pace.collect) for the real-robot player.

  PYTHONPATH=. .venv/bin/python -m wbot_pace.export_real_traj --duration 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .excitation import JOINT_GROUPS, wbot_chirp
from .wbot_pace_env_cfg import JOINT_ORDER, motor_groups

PHYSICS_DT = 0.005


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--duration", type=float, default=30.0)
  p.add_argument("--min_frequency", type=float, default=0.1)
  p.add_argument("--max_frequency", type=float, default=6.0)
  p.add_argument("--amp_scale", type=float, default=1.0)
  p.add_argument("--excite", choices=sorted(JOINT_GROUPS), default="all")
  p.add_argument("--publish_hz", type=float, default=50.0, help="target update rate (zero-order hold)")
  p.add_argument("--output", type=str, default="data/wbot_20dof_real/traj.npz")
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
  meta = {
    "joint_order": list(JOINT_ORDER),
    "dt": PHYSICS_DT,
    "publish_stride": hold_steps,
    **{k: getattr(args, k) for k in ("duration", "min_frequency", "max_frequency", "amp_scale", "excite", "publish_hz")},
  }
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out,
    time=time.numpy().astype(np.float64),
    target=target.numpy().astype(np.float64),
    kp=np.array([g.kp for g in groups]),
    kd=np.array([g.kd for g in groups]),
    meta=np.array(json.dumps(meta)),
  )
  print(f"[INFO] {out}: {len(time)} samples @ {1 / PHYSICS_DT:.0f} Hz, {meta}")


if __name__ == "__main__":
  main()
