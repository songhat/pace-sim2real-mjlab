#!/usr/bin/env python3
"""For each real ankle_pitch log, re-sim with the same kp/kd and score real↔sim match."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE_CHIRP = 2
XML = "/home/songhat/code_workspace/unitree_rl_mjlab/src/assets/robots/H5/xmls/h5_20dof.xml"


def chirp_stats(cmd_t, cmd_q, js_t, js_q, phase):
  mask = phase == PHASE_CHIRP
  if mask.sum() < 10:
    mask = np.ones(len(phase), dtype=bool)
  tc, qc = cmd_t[mask], cmd_q[mask]
  qs = np.interp(tc, js_t, js_q)
  A = np.vstack([np.ones_like(qc), qc]).T
  _, b = np.linalg.lstsq(A, qs, rcond=None)[0]
  corr = float(np.corrcoef(qc, qs)[0, 1])
  ratio = float(np.ptp(qs) / max(np.ptp(qc), 1e-9))
  return dict(b=float(b), corr=corr, ratio=ratio, qs=qs, qc=qc, tc=tc)


def load_real(path: Path, joint: str):
  log = np.load(path, allow_pickle=True)
  meta = json.loads(str(log["meta"]))
  order = meta["joint_order"]
  i = order.index(joint)
  kp = float(np.asarray(meta["kp"])[i])
  kd = float(np.asarray(meta["kd"])[i])
  return {
    "meta": meta,
    "kp": kp,
    "kd": kd,
    "order": order,
    "cmd_t": log["cmd_t"],
    "cmd_target": log["cmd_target"],
    "cmd_phase": log["cmd_phase"],
    "js_t": log["js_t"],
    "js_pos": log["js_pos"],
    "i": i,
  }


def run_sim(kp: float, kd: float, duration: float, f0: float, f1: float, out: Path) -> Path:
  env = os.environ.copy()
  env["PACE_ROBOT_XML"] = XML
  env["PACE_ROBOT_NAME"] = "h5_20dof"
  env["PACE_ANKLE_PITCH_KP"] = str(kp)
  env["PACE_ANKLE_PITCH_KD"] = str(kd)
  env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
  out.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
    str(ROOT / ".venv/bin/python"),
    "-m",
    "wbot_pace.collect",
    "--duration",
    str(duration),
    "--min_frequency",
    str(f0),
    "--max_frequency",
    str(f1),
    "--excite",
    "ankle_pitch",
    "--publish_hz",
    "50",
    "--device",
    "cuda:0",
    "--output",
    str(out),
  ]
  print(f"[SIM] kp={kp} kd={kd} -> {out}", flush=True)
  subprocess.run(cmd, cwd=ROOT, env=env, check=True)
  return out


def compare(real, sim_pt: Path, joint: str):
  import torch

  s = torch.load(sim_pt, map_location="cpu", weights_only=False)
  order = real["order"]
  i = order.index(joint)
  # sim is on traj grid; align real chirp act onto sim time via cmd
  st = chirp_stats(
    real["cmd_t"],
    real["cmd_target"][:, i],
    real["js_t"],
    real["js_pos"][:, i],
    real["cmd_phase"],
  )
  # sim des/dof at 200 Hz; take chirp portion = full file for ankle-only collect
  sim_des = s["des_dof_pos"][:, i].numpy()
  sim_pos = s["dof_pos"][:, i].numpy()
  sim_t = s["time"].numpy()
  # interpolate sim onto real chirp cmd times (relative)
  t0 = float(real["cmd_t"][real["cmd_phase"] == PHASE_CHIRP][0])
  tc = st["tc"] - t0
  # sim time starts at 0
  sim_on_real = np.interp(tc, sim_t, sim_pos)
  rms = float(np.sqrt(np.mean((st["qs"] - sim_on_real) ** 2)))
  A = np.vstack([np.ones_like(sim_des), sim_des]).T
  # sim tracking vs its own des
  _, b_sim = np.linalg.lstsq(A, sim_pos, rcond=None)[0]
  corr_sim = float(np.corrcoef(sim_des, sim_pos)[0, 1])
  ratio_sim = float(np.ptp(sim_pos) / max(np.ptp(sim_des), 1e-9))
  return {
    "rms_real_sim": rms,
    "real": {k: st[k] for k in ("b", "corr", "ratio")},
    "sim": {"b": float(b_sim), "corr": corr_sim, "ratio": ratio_sim},
    "db": abs(st["b"] - b_sim),
    "dratio": abs(st["ratio"] - ratio_sim),
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--reals",
    nargs="+",
    default=[
      "data/h5_20dof_real/ankle_pitch_only_163345.npz",
      "data/h5_20dof_real/ankle_pitch_only_kp30_164705.npz",
      "data/h5_20dof_real/ankle_pitch_only_kp60_164946.npz",
      "data/h5_20dof_real/ankle_pitch_only_kp80_165059.npz",
      "data/h5_20dof_real/ankle_pitch_only_kp150_165216.npz",
    ],
  )
  ap.add_argument("--joint", default="left_ankle_pitch_joint")
  args = ap.parse_args()

  rows = []
  for rel in args.reals:
    path = ROOT / rel
    real = load_real(path, args.joint)
    meta = real["meta"]
    kp, kd = real["kp"], real["kd"]
    tag = f"kp{kp:g}_kd{kd:g}".replace(".", "p")
    sim_out = ROOT / "data/h5_20dof_sim_ankle_match" / f"chirp_{tag}.pt"
    # always re-sim
    if sim_out.exists():
      sim_out.unlink()
    run_sim(
      kp,
      kd,
      float(meta["duration"]),
      float(meta["min_frequency"]),
      float(meta["max_frequency"]),
      sim_out,
    )
    m = compare(real, sim_out, args.joint)
    row = {"file": path.name, "kp": kp, "kd": kd, **m}
    rows.append(row)
    print(
      f"[CMP] kp={kp:6.1f}  real b={m['real']['b']:+.3f} ratio={m['real']['ratio']:.2f}  "
      f"sim b={m['sim']['b']:+.3f} ratio={m['sim']['ratio']:.2f}  "
      f"rms(real-sim)={m['rms_real_sim']:.4f}  |Δb|={m['db']:.3f} |Δratio|={m['dratio']:.3f}",
      flush=True,
    )

  # pick best by rms, then |Δb|
  rows.sort(key=lambda r: (r["rms_real_sim"], r["db"], r["dratio"]))
  best = rows[0]
  print("\n=== ranking by rms(real-sim) ===")
  for r in rows:
    print(
      f"  kp={r['kp']:6.1f}  rms={r['rms_real_sim']:.4f}  |Δb|={r['db']:.3f}  "
      f"|Δratio|={r['dratio']:.3f}  ({r['file']})"
    )
  print(
    f"\nBEST kp={best['kp']} kd={best['kd']}  "
    f"rms={best['rms_real_sim']:.4f} Δb={best['db']:.3f}"
  )
  out = ROOT / "data/h5_20dof_sim_ankle_match/match_summary.json"
  out.write_text(json.dumps(rows, indent=2, default=float))
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
