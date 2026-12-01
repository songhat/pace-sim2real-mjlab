#!/usr/bin/env python3
"""Paired real+sim ankle_pitch chirp for each kp; pick smallest real↔sim gap."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = "/home/songhat/code_workspace/unitree_rl_mjlab/src/assets/robots/H5/xmls/h5_20dof.xml"
REMOTE = "Wbot-H5"
REMOTE_DIR = "/home/cat/songhat_workspace/pace_real/h5"
PHASE_CHIRP = 2
DURATION = 12.0
F0, F1 = 0.15, 0.6
JOINT = "left_ankle_pitch_joint"
# candidates (kd fixed at 2)
KPS = [60.0, 80.0, 100.0, 120.0, 150.0]
KD = 2.0


def sh(cmd: str, check=True):
  print(f"$ {cmd}", flush=True)
  return subprocess.run(cmd, shell=True, check=check, cwd=ROOT)


def make_traj(kp: float, out: Path):
  env = os.environ.copy()
  env["PACE_ROBOT_NAME"] = "h5_20dof"
  env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}"
  subprocess.run(
    [
      str(ROOT / ".venv/bin/python"),
      "-m",
      "wbot_pace.export_real_traj",
      "--duration",
      str(DURATION),
      "--min_frequency",
      str(F0),
      "--max_frequency",
      str(F1),
      "--excite",
      "ankle_pitch",
      "--publish_hz",
      "50",
      "--output",
      str(out),
    ],
    cwd=ROOT,
    env=env,
    check=True,
  )
  d = np.load(out, allow_pickle=True)
  meta = json.loads(str(d["meta"]))
  order = meta["joint_order"]
  kpa = np.array(d["kp"], dtype=np.float64)
  kda = np.array(d["kd"], dtype=np.float64)
  for i, name in enumerate(order):
    if "ankle_pitch" in name:
      kpa[i], kda[i] = kp, KD
  meta["kp_kd_override"] = {"ankle_pitch": {"kp": kp, "kd": KD}}
  np.savez(out, time=d["time"], target=d["target"], kp=kpa, kd=kda, meta=np.array(json.dumps(meta)))
  print(f"[TRAJ] {out} ankle kp={kp} kd={KD}", flush=True)


def run_real(traj: Path, out_name: str) -> Path:
  sh(f"scp {traj} {REMOTE}:{REMOTE_DIR}/")
  remote_out = out_name
  remote_sh = (
    "set +u; "
    "if [ -f \"\$HOME/wbot_ros_env.sh\" ]; then source \"\$HOME/wbot_ros_env.sh\"; "
    "else source /opt/ros/foxy/setup.bash; source /opt/wbot/setup.bash; fi; "
    f"cd {REMOTE_DIR} && "
    f"python3 wbot_pace_chirp_real.py --traj {traj.name} --out {remote_out} "
    f"--ramp 3 --settle 1.5 --yes && ls -lah {remote_out} && echo DONE={remote_out}"
  )
  subprocess.run(["ssh", REMOTE, remote_sh], check=True)
  local = ROOT / "data/h5_20dof_real" / remote_out
  sh(f"scp {REMOTE}:{REMOTE_DIR}/{remote_out} {local}")
  return local


def run_sim(kp: float, out: Path):
  env = os.environ.copy()
  env["PACE_ROBOT_XML"] = XML
  env["PACE_ROBOT_NAME"] = "h5_20dof"
  env["PACE_ANKLE_PITCH_KP"] = str(kp)
  env["PACE_ANKLE_PITCH_KD"] = str(KD)
  env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
  out.parent.mkdir(parents=True, exist_ok=True)
  if out.exists():
    out.unlink()
  print(f"[SIM] kp={kp} -> {out}", flush=True)
  subprocess.run(
    [
      str(ROOT / ".venv/bin/python"),
      "-m",
      "wbot_pace.collect",
      "--duration",
      str(DURATION),
      "--min_frequency",
      str(F0),
      "--max_frequency",
      str(F1),
      "--excite",
      "ankle_pitch",
      "--publish_hz",
      "50",
      "--device",
      "cuda:0",
      "--output",
      str(out),
    ],
    cwd=ROOT,
    env=env,
    check=True,
  )


def score(real_path: Path, sim_path: Path):
  import torch

  log = np.load(real_path, allow_pickle=True)
  meta = json.loads(str(log["meta"]))
  order = meta["joint_order"]
  i = order.index(JOINT)
  mask = log["cmd_phase"] == PHASE_CHIRP
  tc = log["cmd_t"][mask]
  qc = log["cmd_target"][mask, i]
  qs = np.interp(tc, log["js_t"], log["js_pos"][:, i])
  s = torch.load(sim_path, map_location="cpu", weights_only=False)
  sim_t = s["time"].numpy()
  sim_pos = s["dof_pos"][:, i].numpy()
  sim_des = s["des_dof_pos"][:, i].numpy()
  t0 = float(tc[0])
  sim_on = np.interp(tc - t0, sim_t, sim_pos)
  rms = float(np.sqrt(np.mean((qs - sim_on) ** 2)))

  def track(des, act):
    A = np.vstack([np.ones_like(des), des]).T
    _, b = np.linalg.lstsq(A, act, rcond=None)[0]
    return float(b), float(np.ptp(act) / max(np.ptp(des), 1e-9))

  br, rr = track(qc, qs)
  bs, rs = track(sim_des, sim_pos)
  return {
    "rms": rms,
    "real_b": br,
    "sim_b": bs,
    "db": abs(br - bs),
    "real_ratio": rr,
    "sim_ratio": rs,
    "dratio": abs(rr - rs),
  }


def main():
  out_dir = ROOT / "data/h5_20dof_paired_ankle_kp"
  out_dir.mkdir(parents=True, exist_ok=True)
  rows = []
  stamp = time.strftime("%H%M%S")
  for kp in KPS:
    tag = f"kp{int(kp)}"
    traj = out_dir / f"traj_{tag}.npz"
    make_traj(kp, traj)
    # REAL first
    real = run_real(traj, f"paired_ankle_{tag}_{stamp}.npz")
    # SIM with same kp (always re-run)
    sim = out_dir / f"sim_{tag}.pt"
    run_sim(kp, sim)
    m = score(real, sim)
    row = {"kp": kp, "kd": KD, "real": str(real), "sim": str(sim), **m}
    rows.append(row)
    print(
      f"[PAIR] kp={kp:.0f}  real_b={m['real_b']:+.3f} sim_b={m['sim_b']:+.3f} "
      f"|Δb|={m['db']:.3f}  rms={m['rms']:.4f}  |Δratio|={m['dratio']:.3f}",
      flush=True,
    )

  rows.sort(key=lambda r: (r["rms"], r["db"], r["dratio"]))
  print("\n=== ranking (paired real+sim, same kp) ===")
  for r in rows:
    print(
      f"  kp={r['kp']:6.1f}  rms={r['rms']:.4f}  |Δb|={r['db']:.3f}  |Δratio|={r['dratio']:.3f}"
    )
  best = rows[0]
  print(f"\nBEST kp={best['kp']} kd={best['kd']} rms={best['rms']:.4f}")
  (out_dir / "paired_summary.json").write_text(json.dumps(rows, indent=2))
  print(f"wrote {out_dir / 'paired_summary.json'}")


if __name__ == "__main__":
  main()
