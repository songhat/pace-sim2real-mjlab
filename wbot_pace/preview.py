"""Replay a WBOT excitation: contact/clearance report, two-view video, joint plots.

  PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python -m wbot_pace.preview \
      --data data/wbot_20dof_sim/chirp_data.pt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy
import mujoco
import numpy as np
import torch

from .excitation import chirp_phase
from .wbot_pace_env_cfg import HANG_HEIGHT, JOINT_ORDER, MOTOR_GROUPS, get_spec

NEAR_MISS = 0.01  # [m] clearance reported as a near miss
COLLISION_GROUP = 3
VISUAL_GROUP = 2


def build_model(xml: Path | None = None, hang_height: float = HANG_HEIGHT) -> mujoco.MjModel:
  if xml is None:
    spec = get_spec()
  else:
    # Same hang setup as WBOT: drop free joint, weld pelvis at hang_height.
    spec = mujoco.MjSpec.from_file(str(xml))
    free = next((j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE), None)
    if free is not None:
      spec.delete(free)
    spec.modelname = f"{xml.stem}_pace"
  spec.body("pelvis").pos = [0.0, 0.0, hang_height]
  floor = spec.worldbody.add_geom()
  floor.name = "floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [3.0, 3.0, 0.05]
  floor.rgba = [0.35, 0.4, 0.45, 1.0]
  light = spec.worldbody.add_light()
  light.pos = [0.0, -1.0, 3.0]
  light.dir = [0.0, 0.3, -1.0]
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  return spec.compile()


def collision_pairs(m: mujoco.MjModel) -> list[tuple[int, int]]:
  """Geom pairs MuJoCo would collide (same filters as the simulator)."""
  geoms = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
  excluded = {int(s) for s in m.exclude_signature[: m.nexclude]}
  pairs = []
  for i, g1 in enumerate(geoms):
    for g2 in geoms[i + 1 :]:
      b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
      if b1 == b2:
        continue
      if not (m.geom_contype[g1] & m.geom_conaffinity[g2] or m.geom_contype[g2] & m.geom_conaffinity[g1]):
        continue
      lo, hi = min(b1, b2), max(b1, b2)
      if (lo << 16) + hi in excluded:
        continue
      w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
      if w1 == w2:
        continue
      p1, p2 = int(m.body_weldid[m.body_parentid[w1]]), int(m.body_weldid[m.body_parentid[w2]])
      if (p1 == w2 or p2 == w1) and w1 != 0 and w2 != 0:
        continue
      pairs.append((g1, g2))
  return pairs


def geom_label(m: mujoco.MjModel, g: int) -> str:
  name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
  return name or f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])}#geom{g}"


def make_camera(
  azimuth: float, elevation: float, distance: float, hang_height: float = HANG_HEIGHT
) -> mujoco.MjvCamera:
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.0, 0.0, hang_height - 0.25]
  cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
  return cam


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=str, default="data/wbot_20dof_sim/chirp_data.pt")
  p.add_argument("--out", type=str, default=None, help="Output directory (default: next to data).")
  p.add_argument(
    "--xml",
    type=str,
    default=None,
    help="Optional robot MJCF (e.g. H5 h5_20dof.xml). Default: WBOT pace asset.",
  )
  p.add_argument("--hang-height", type=float, default=HANG_HEIGHT, help="Fixed pelvis height [m].")
  p.add_argument(
    "--use-target",
    action="store_true",
    help="Sweep des_dof_pos (commanded chirp) instead of tracked dof_pos.",
  )
  p.add_argument("--fps", type=int, default=50)
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=520)
  args = p.parse_args()

  data_file = Path(args.data)
  meta = json.loads(data_file.with_suffix(".json").read_text())
  raw = torch.load(data_file, weights_only=True)
  time = raw["time"].numpy()
  q = raw["dof_pos"].numpy()
  q_des = raw["des_dof_pos"].numpy()
  q_sweep = q_des if args.use_target else q
  torque_file = data_file.with_name(data_file.stem + "_torque.pt")
  tau = torch.load(torque_file, weights_only=True)["torque"].numpy() if torque_file.exists() else None
  dt = float(meta["physics_dt"])
  out = Path(args.out) if args.out else data_file.parent / "preview"
  out.mkdir(parents=True, exist_ok=True)

  xml = Path(args.xml).resolve() if args.xml else None
  hang_height = float(args.hang_height)
  m = build_model(xml=xml, hang_height=hang_height)
  d = mujoco.MjData(m)
  qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in JOINT_ORDER])
  floor_id = m.geom("floor").id
  pairs = collision_pairs(m)
  collision_geoms = sorted({g for pair in pairs for g in pair} - {floor_id})

  # ---- clearance / contact sweep over every physics step -------------------
  fromto = np.zeros(6)
  clearance = np.full((len(time), len(pairs)), np.inf)
  for k in range(len(time)):
    d.qpos[qadr] = q_sweep[k]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)  # also updates geom poses for mj_geomDistance
    for j, (g1, g2) in enumerate(pairs):
      clearance[k, j] = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto)
  min_per_pair = clearance.min(axis=0)
  order = np.argsort(min_per_pair)
  phase_freq = meta["min_frequency"] + (meta["max_frequency"] - meta["min_frequency"]) * time / meta["duration"]

  events = []
  for j in order:
    if min_per_pair[j] > NEAR_MISS:
      break
    g1, g2 = pairs[j]
    hit = np.where(clearance[:, j] <= 0.0)[0]
    near = np.where(clearance[:, j] <= NEAR_MISS)[0]
    first = int(hit[0] if len(hit) else near[0])
    events.append({
      "pair": f"{geom_label(m, g1)} <-> {geom_label(m, g2)}",
      "kind": "collision" if len(hit) else "near_miss",
      "min_clearance_mm": round(float(min_per_pair[j]) * 1e3, 2),
      "steps_in_contact": int(len(hit)),
      "contact_time_s": round(len(hit) * dt, 3),
      "first_time_s": round(float(time[first]), 3),
      "first_freq_hz": round(float(phase_freq[first]), 2),
    })
  closest = [
    {"pair": f"{geom_label(m, pairs[j][0])} <-> {geom_label(m, pairs[j][1])}",
     "min_clearance_mm": round(float(min_per_pair[j]) * 1e3, 1)}
    for j in order[:10]
  ]
  floor_cols = [j for j, (g1, g2) in enumerate(pairs) if floor_id in (g1, g2)]
  floor_clearance = float(clearance[:, floor_cols].min()) if floor_cols else float("nan")

  # ---- joint usage, tracking and torque ------------------------------------
  joints = []
  import re
  for i, name in enumerate(JOINT_ORDER):
    lo, hi = m.jnt_range[m.joint(name).id]
    effort = next(g.effort_limit for g in MOTOR_GROUPS.values() if any(re.fullmatch(p_, name) for p_ in g.joints))
    row = {
      "joint": name,
      "target": [round(float(q_des[:, i].min()), 3), round(float(q_des[:, i].max()), 3)],
      "actual": [round(float(q[:, i].min()), 3), round(float(q[:, i].max()), 3)],
      "limit": [round(float(lo), 3), round(float(hi), 3)],
      "limit_margin": round(float(min(q[:, i].min() - lo, hi - q[:, i].max())), 3),
      "rms_track_err": round(float(np.sqrt(np.mean((q[:, i] - q_des[:, i]) ** 2))), 4),
    }
    if tau is not None:
      row["peak_torque"] = round(float(np.abs(tau[:, i]).max()), 2)
      row["effort_limit"] = effort
      row["saturated_time_s"] = round(float((np.abs(tau[:, i]) >= 0.99 * effort).sum() * dt), 3)
    joints.append(row)

  report = {
    "meta": meta,
    "xml": str(xml) if xml is not None else "wbot_pace/assets/wbot_20dof/wbot_20dof.xml",
    "hang_height_m": hang_height,
    "pose_source": "des_dof_pos" if args.use_target else "dof_pos",
    "pairs_checked": len(pairs),
    "collisions": [e for e in events if e["kind"] == "collision"],
    "near_misses_under_10mm": [e for e in events if e["kind"] == "near_miss"],
    "closest_pairs": closest,
    "min_floor_clearance_mm": round(floor_clearance * 1e3, 1),
    "joints": joints,
  }
  (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

  # ---- plots ---------------------------------------------------------------
  fig, axes = plt.subplots(5, 4, figsize=(20, 16), sharex=True)
  for i, (ax, name) in enumerate(zip(axes.T.flat, JOINT_ORDER)):
    lo, hi = m.jnt_range[m.joint(name).id]
    ax.plot(time, q_des[:, i], "--", lw=0.8, label="target")
    ax.plot(time, q[:, i], lw=0.8, label="sim")
    ax.axhline(lo, color="r", lw=0.6)
    ax.axhline(hi, color="r", lw=0.6)
    ax.set_ylim(min(lo, q[:, i].min()) - 0.1, max(hi, q[:, i].max()) + 0.1)
    ax.set_title(name.removesuffix("_joint"), fontsize=9)
    ax.grid(alpha=0.3)
  axes[0, 0].legend(fontsize=8)
  robot_tag = xml.stem if xml is not None else "wbot"
  fig.suptitle(
    f"{robot_tag} chirp {meta['min_frequency']}-{meta['max_frequency']} Hz, "
    f"{meta['duration']} s (red = joint limits)"
  )
  fig.tight_layout()
  fig.savefig(out / "joints.png", dpi=90)
  plt.close(fig)

  fig, ax = plt.subplots(figsize=(14, 5))
  for j in order[:8]:
    ax.plot(time, np.minimum(clearance[:, j], 0.05) * 1e3, lw=0.9,
            label=f"{geom_label(m, pairs[j][0])} / {geom_label(m, pairs[j][1])}")
  ax.axhline(0.0, color="r", lw=1.0)
  ax.axhline(NEAR_MISS * 1e3, color="orange", lw=0.8, ls="--")
  ax.set_xlabel("time [s]")
  ax.set_ylabel("clearance [mm] (clipped at 50)")
  ax.set_title("8 closest collision-geom pairs (red: contact, orange: 10 mm)")
  ax.legend(fontsize=7, ncol=2)
  ax.grid(alpha=0.3)
  fig.tight_layout()
  fig.savefig(out / "clearance.png", dpi=90)
  plt.close(fig)

  # ---- video ---------------------------------------------------------------
  base_rgba = m.geom_rgba.copy()
  for g in collision_geoms:
    m.geom_rgba[g] = [0.1, 0.8, 0.2, 0.35]
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = 0
  opt.geomgroup[0] = opt.geomgroup[VISUAL_GROUP] = opt.geomgroup[COLLISION_GROUP] = 1
  opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
  m.vis.scale.contactwidth, m.vis.scale.contactheight = 0.03, 0.01
  cams = [
    make_camera(150.0, -12.0, 1.45, hang_height),
    make_camera(90.0, -5.0, 1.45, hang_height),
  ]
  stride = max(1, int(round(1.0 / (args.fps * dt))))
  frames = []
  with mujoco.Renderer(m, args.height, args.width) as renderer:
    for k in range(0, len(time), stride):
      d.qpos[qadr] = q_sweep[k]
      mujoco.mj_forward(m, d)
      bad = clearance[k] <= NEAR_MISS
      m.geom_rgba[collision_geoms] = [0.1, 0.8, 0.2, 0.35]
      labels = []
      for j in np.where(bad)[0]:
        g1, g2 = pairs[j]
        color = [1.0, 0.0, 0.0, 0.9] if clearance[k, j] <= 0 else [1.0, 0.6, 0.0, 0.8]
        for g in (g1, g2):
          if g != floor_id:
            m.geom_rgba[g] = color
        labels.append((clearance[k, j], f"{geom_label(m, g1)} / {geom_label(m, g2)}"))
      views = []
      for cam in cams:
        renderer.update_scene(d, camera=cam, scene_option=opt)
        views.append(renderer.render())
      img = np.ascontiguousarray(np.concatenate(views, axis=1))
      freq = phase_freq[k]
      cv2.putText(img, f"t={time[k]:5.2f}s  f={freq:5.2f}Hz", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
      status, color = ("no contact", (80, 230, 80))
      if labels:
        worst = min(labels)[0]
        status, color = (("CONTACT", (255, 50, 50)) if worst <= 0 else ("NEAR <10mm", (255, 170, 0)))
      cv2.putText(img, status, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
      for row, (dist, text) in enumerate(sorted(labels)[:4]):
        cv2.putText(img, f"{text}  {dist * 1e3:+.1f}mm", (12, 86 + 24 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
      frames.append(img)
  m.geom_rgba[:] = base_rgba
  mediapy.write_video(out / "excitation.mp4", frames, fps=args.fps)

  print(json.dumps({k: report[k] for k in ("collisions", "near_misses_under_10mm", "closest_pairs", "min_floor_clearance_mm")}, indent=2, ensure_ascii=False))
  print(f"[INFO] wrote {out}/report.json, joints.png, clearance.png, excitation.mp4")


if __name__ == "__main__":
  main()
