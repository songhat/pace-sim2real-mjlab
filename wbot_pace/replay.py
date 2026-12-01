"""Replay a PACE fit against the real trajectory, next to the training nominal.

World 0 uses the fitted mean, world 1 the training actuator model (nominal
armature, no joint damping / friction / bias, command delay in the middle of the
training 2-8 step range).

  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m wbot_pace.replay \
    --run logs/pace/wbot_20dof/legs/<run> --data data/wbot_20dof_real_30s_6hz/chirp_data.pt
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

from pace_sim2real.scripts._common import make_env, pace_joint_ids
from pace_sim2real.utils import load_pace_artifact
from pace_sim2real.utils.model import apply_pace_parameters

from .fit import action_sequence, lean_step
from .wbot_pace_env_cfg import JOINT_ORDER, TASK_ID, nominal_armature

NOMINAL_DELAY_STEPS = 5


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--run", type=str, required=True, help="PACE run dir with config.pt and mean_*.pt")
  p.add_argument("--mean", type=str, default=None, help="Default: latest mean_*.pt in --run.")
  p.add_argument("--data", type=str, required=True)
  p.add_argument("--device", type=str, default="cuda:0")
  p.add_argument("--zoom", type=float, nargs=2, default=(24.0, 27.0), help="Zoom window [s].")
  p.add_argument(
    "--tag",
    type=str,
    default=None,
    help="Output prefix under --run (default: replay). Writes {tag}_full.png / {tag}_zoom.png "
    "and {tag}_summary.json.",
  )
  args = p.parse_args()

  run = Path(args.run)
  mean_file = Path(args.mean) if args.mean else sorted(run.glob("mean_*.pt"))[-1]
  mean = torch.load(mean_file).float()
  joint_order = list(torch.load(run / "config.pt")["joint_order"])
  n = len(joint_order)
  cols = [JOINT_ORDER.index(name) for name in joint_order]
  fitted = {
    "armature": mean[:n],
    "damping": mean[n : 2 * n],
    "friction": mean[2 * n : 3 * n],
    "bias": mean[3 * n : 4 * n],
    "delay": mean[4 * n],
  }

  device = args.device
  data = load_pace_artifact(Path(args.data), map_location="cpu")
  measured = data["dof_pos"][:, cols].float()
  target = data["des_dof_pos"][:, cols].float()
  time = data["time"].float().reshape(-1)

  env = make_env(TASK_ID, 2, device, task_module="wbot_pace")
  try:
    robot = env.scene["robot"]
    joint_ids = pace_joint_ids(robot, joint_order, device)
    zeros = torch.zeros(n)
    params = {
      "armature": torch.stack([fitted["armature"], nominal_armature()[cols]]),
      "damping": torch.stack([fitted["damping"], zeros]),
      "friction": torch.stack([fitted["friction"], zeros]),
      "bias": torch.stack([fitted["bias"], zeros]),
      "delay": torch.tensor([float(fitted["delay"]), float(NOMINAL_DELAY_STEPS)]),
    }
    env.reset()
    apply_pace_parameters(
      env,
      robot,
      joint_ids,
      **{k: v.to(device) for k, v in params.items()},
      initial_encoder_position=measured[0].to(device).expand(2, -1),
    )
    actions = action_sequence(env, robot, joint_ids, target.to(device))
    sim = torch.empty((len(measured), 2, n))
    for step in range(len(measured)):
      sim[step] = robot.data.joint_pos[:, joint_ids].cpu()
      lean_step(env, actions[step].expand(2, -1))
  finally:
    env.close()

  # PACE residual: sim - real - bias, so the fitted encoder reading is sim - bias.
  fit_pred = (sim[:, 0] - fitted["bias"]).numpy()
  nom_pred = sim[:, 1].numpy()
  real = measured.numpy()
  rms_fit = np.sqrt(np.mean((fit_pred - real) ** 2, axis=0))
  rms_nom = np.sqrt(np.mean((nom_pred - real) ** 2, axis=0))
  score_fit = float(np.mean(np.sum((fit_pred - real) ** 2, axis=1)))
  score_nom = float(np.mean(np.sum((nom_pred - real) ** 2, axis=1)))

  nominal_arm = nominal_armature()[cols]
  print(f"{mean_file}  delay {float(fitted['delay']):.2f} steps ({float(fitted['delay']) * 5:.1f} ms)")
  print(f"score  fitted {score_fit:.5f}   nominal {score_nom:.5f}")
  print(f"{'joint':<26}{'arm':>8}{'nom':>8}{'ratio':>7}{'damp':>8}{'fric':>8}{'bias':>8}{'rms_fit':>9}{'rms_nom':>9}")
  rows = []
  for j, name in enumerate(joint_order):
    row = {
      "joint": name,
      "armature": float(fitted["armature"][j]),
      "nominal_armature": float(nominal_arm[j]),
      "damping": float(fitted["damping"][j]),
      "friction": float(fitted["friction"][j]),
      "bias": float(fitted["bias"][j]),
      "rms_fit": float(rms_fit[j]),
      "rms_nominal": float(rms_nom[j]),
    }
    rows.append(row)
    print(
      f"{name:<26}{row['armature']:8.4f}{row['nominal_armature']:8.4f}"
      f"{row['armature'] / row['nominal_armature']:7.2f}{row['damping']:8.3f}{row['friction']:8.3f}"
      f"{row['bias']:8.3f}{row['rms_fit']:9.4f}{row['rms_nominal']:9.4f}"
    )
  prefix = args.tag or "replay"
  summary = {
    "mean_file": str(mean_file),
    "data": str(Path(args.data)),
    "delay_steps": float(fitted["delay"]),
    "score_fitted": score_fit,
    "score_nominal": score_nom,
    "nominal_delay_steps": NOMINAL_DELAY_STEPS,
    "joints": rows,
  }
  summary_path = run / f"{prefix}_summary.json"
  summary_path.write_text(json.dumps(summary, indent=2))
  print("saved", summary_path)

  t = time.numpy()
  for window_tag, window in (("full", None), ("zoom", args.zoom)):
    fig, axes = plt.subplots(4, 3, figsize=(18, 13), sharex=True)
    mask = slice(None) if window is None else (t >= window[0]) & (t <= window[1])
    for j, ax in enumerate(axes.T.ravel()[:n]):
      ax.plot(t[mask], target.numpy()[mask, j], color="0.7", lw=0.8, label="target")
      ax.plot(t[mask], real[mask, j], color="k", lw=1.2, label="real")
      ax.plot(t[mask], nom_pred[mask, j], color="tab:blue", lw=0.9, alpha=0.8, label="nominal sim")
      ax.plot(t[mask], fit_pred[mask, j], color="tab:red", lw=0.9, label="PACE fit")
      ax.set_title(f"{joint_order[j]}  rms fit {rms_fit[j]:.3f} / nom {rms_nom[j]:.3f}", fontsize=9)
      ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    for ax in axes[-1]:
      ax.set_xlabel("t [s]")
    fig.suptitle(
      f"{run.name} {mean_file.name} | {Path(args.data).parent.parent.name}/{Path(args.data).parent.name}: "
      f"score fit {score_fit:.4f} vs nominal {score_nom:.4f}"
    )
    fig.tight_layout()
    out = run / f"{prefix}_{window_tag}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
  main()
