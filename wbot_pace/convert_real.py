"""Convert a real-robot chirp log into PACE's chirp_data.pt (200 Hz grid).

  PYTHONPATH=. .venv/bin/python -m wbot_pace.convert_real --log data/wbot_20dof_real/chirp_real.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PHASE_CHIRP = 2


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--log", required=True)
  p.add_argument("--output", default="data/wbot_20dof_real/chirp_data.pt")
  p.add_argument("--sim", default="data/wbot_20dof_sim/chirp_data.pt", help="nominal sim run to compare")
  args = p.parse_args()

  log = np.load(args.log)
  meta = json.loads(str(log["meta"]))
  joint_order = meta["joint_order"]
  traj_time, traj_target = log["traj_time"], log["traj_target"]
  cmd_t, cmd_phase = log["cmd_t"], log["cmd_phase"]
  js_t, js_pos = log["js_t"], log["js_pos"]
  t0 = float(log["chirp_t0"])
  if not np.isfinite(t0):
    raise SystemExit("log has no chirp samples")

  stride = int(meta.get("publish_stride", 1))
  chirp_cmd_t = cmd_t[cmd_phase == PHASE_CHIRP]
  n = min(len(chirp_cmd_t) * stride, len(traj_time))
  if meta.get("aborted"):
    print(f"[WARN] run aborted ({meta['aborted']}); keeping the first {n} chirp samples")
  grid = t0 + traj_time[:n]
  inside = (grid >= js_t[0]) & (grid <= js_t[-1])
  n = int(np.argmin(inside)) if not inside.all() else n
  grid = grid[:n]

  publish_grid = grid[::stride]
  jitter = (chirp_cmd_t[: len(publish_grid)] - publish_grid) * 1e3
  window = (js_t >= grid[0] - 0.05) & (js_t <= grid[-1] + 0.05)
  gaps = np.diff(js_t[window]) * 1e3
  stats = {
    "samples": n,
    "duration_s": float(n * meta["dt"]),
    "cmd_jitter_ms": {"mean": float(jitter.mean()), "p99": float(np.percentile(jitter, 99)), "max": float(jitter.max())},
    "joint_state_hz": float(1e3 / np.median(gaps)),
    "joint_state_max_gap_ms": float(gaps.max()),
  }
  print(json.dumps(stats, indent=2))
  if stats["cmd_jitter_ms"]["p99"] > 2.0:
    print("[WARN] command publishing lagged its schedule; check robot CPU load")

  dof_pos = np.stack([np.interp(grid, js_t, js_pos[:, j]) for j in range(len(joint_order))], axis=1)
  # wbot_deploy holds the latest received target, so late publishes shift what the
  # motor actually tracked; sample that held command at the middle of each step.
  held = np.clip(np.searchsorted(cmd_t, grid + 0.5 * meta["dt"], "right") - 1, 0, None)
  des = log["cmd_target"][held]
  off_plan = np.abs(des - traj_target[:n]).max(axis=1) > 0.01
  stats["held_target_off_plan_pct"] = float(off_plan.mean() * 100)
  print(f"[INFO] held target deviates from the planned chirp on {stats['held_target_off_plan_pct']:.1f}% of samples")
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "time": torch.tensor(traj_time[:n], dtype=torch.float32),
      "dof_pos": torch.tensor(dof_pos, dtype=torch.float32),
      "des_dof_pos": torch.tensor(des, dtype=torch.float32),
    },
    out,
  )
  out.with_suffix(".json").write_text(json.dumps({**meta, **stats, "source_log": str(args.log)}, indent=2))
  print(f"[INFO] wrote {out}")

  sim = None
  if Path(args.sim).exists():
    s = torch.load(args.sim)
    if s["des_dof_pos"].shape[0] >= n and np.allclose(s["des_dof_pos"][:n].numpy(), traj_target[:n], atol=1e-4):
      sim = s["dof_pos"][:n].numpy()
  t = traj_time[:n]
  fig, axes = plt.subplots(5, 4, figsize=(20, 16), sharex=True)
  for j, name in enumerate(joint_order):
    ax = axes.flat[j]
    ax.plot(t, des[:, j], lw=0.5, color="0.6", label="target")
    if sim is not None:
      ax.plot(t, sim[:, j], lw=0.7, label="sim (nominal)")
    ax.plot(t, dof_pos[:, j], lw=0.7, label="real")
    rms = np.sqrt(np.mean((dof_pos[:, j] - (sim[:, j] if sim is not None else des[:, j])) ** 2))
    ax.set_title(f"{name.removesuffix('_joint')}  rms(real-{'sim' if sim is not None else 'tgt'})={rms:.3f}", fontsize=8)
    ax.grid(alpha=0.3)
  axes.flat[0].legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(out.with_name("real_vs_sim.png"), dpi=80)
  print(f"[INFO] wrote {out.with_name('real_vs_sim.png')}")


if __name__ == "__main__":
  main()
