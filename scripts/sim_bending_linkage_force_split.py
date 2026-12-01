#!/usr/bin/env python3
"""Planar parallel ankle pushrod with mid-link bending — force-path split.

Geometry ≈ H5 shin (L=0.20 m) + offset rod (d=0.035 m). The coupler is two
rigid halves joined by a torsional spring (Euler-beam bending proxy).

  PYTHONPATH=. .venv/bin/python scripts/sim_bending_linkage_force_split.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data/h5_20dof_real/linkage_bend_force_split"
L = 0.20
D = 0.035
HALF = L / 2
CRANK = 0.035


def make_model(k_bend: float, damp_bend: float = 0.2) -> mujoco.MjModel:
  xml = f"""
<mujoco model="ankle_bend_linkage">
  <option timestep="0.0002" gravity="0 0 0" integrator="implicitfast" cone="elliptic"/>
  <default>
    <geom condim="3" friction="0.8 0.05 0.01" rgba="0.3 0.3 0.35 1"/>
    <joint damping="0.05" armature="0.0002"/>
  </default>
  <worldbody>
    <body name="shin" pos="0 0 0">
      <geom type="box" size="0.012 0.006 {L/2}" pos="0 0 {-L/2}" rgba="0.15 0.15 0.18 1" mass="0.8"/>

      <!-- motor crank -->
      <body name="crank" pos="0 {D} 0">
        <joint name="motor" type="hinge" axis="0 1 0" range="-1.0 1.0"/>
        <geom type="capsule" fromto="0 0 0  {CRANK} 0 0" size="0.005" rgba="0.75 0.25 0.2 1" mass="0.08"/>
        <!-- upper rod -->
        <body name="rod_u" pos="{CRANK} 0 0">
          <joint name="rod_u" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0  0 0 {-HALF}" size="0.0035" rgba="0.2 0.45 0.9 1" mass="0.04"/>
          <!-- bend hinge -->
          <body name="rod_l" pos="0 0 {-HALF}">
            <joint name="bend" type="hinge" axis="0 1 0"
                   stiffness="{k_bend}" springref="0" damping="{damp_bend}"/>
            <geom type="capsule" fromto="0 0 0  0 0 {-HALF}" size="0.0035" rgba="0.2 0.7 0.95 1" mass="0.04"/>
            <site name="rod_end" pos="0 0 {-HALF}" size="0.003"/>
          </body>
        </body>
      </body>

      <!-- ankle + foot lever -->
      <body name="ankle" pos="0 0 {-L}">
        <joint name="ankle_pitch" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
        <geom type="box" size="0.045 0.025 0.01" pos="0.02 0 -0.01" mass="0.35" rgba="0.5 0.5 0.55 1"/>
        <body name="foot_lever" pos="0 {D} 0">
          <geom type="capsule" fromto="0 0 0  {CRANK} 0 0" size="0.0045" rgba="0.85 0.65 0.2 1" mass="0.05"/>
          <site name="foot_tip" pos="{CRANK} 0 0" size="0.003"/>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <connect name="rod_to_foot" site1="rod_end" site2="foot_tip"
             solref="0.002 1" solimp="0.98 0.99 0.0005"/>
  </equality>

  <actuator>
    <motor name="motor_tau" joint="motor" gear="1" ctrllimited="true" ctrlrange="-25 25"/>
  </actuator>
</mujoco>
"""
  return mujoco.MjModel.from_xml_string(xml)


def ids(model):
  return {
    "motor": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "motor"),
    "ankle": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_pitch"),
    "bend": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bend"),
  }


def static_split(k_bend: float, tau_cmd: float = 4.0) -> dict:
  model = make_model(k_bend)
  data = mujoco.MjData(model)
  j = ids(model)
  qa, qb, qm = model.jnt_qposadr[j["ankle"]], model.jnt_qposadr[j["bend"]], model.jnt_qposadr[j["motor"]]
  da, db, dm = model.jnt_dofadr[j["ankle"]], model.jnt_dofadr[j["bend"]], model.jnt_dofadr[j["motor"]]

  mujoco.mj_resetData(model, data)
  data.qpos[qm] = 0.12
  data.qpos[qa] = -0.12  # parallelogram-ish
  mujoco.mj_forward(model, data)

  kp_a, kd_a = 80.0, 2.0
  for _ in range(15000):
    if not np.isfinite(data.qacc).all():
      break
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[da] = -kp_a * data.qpos[qa] - kd_a * data.qvel[da]
    data.ctrl[0] = tau_cmd
    mujoco.mj_step(model, data)

  q_bend = float(data.qpos[qb])
  tau_bend = -k_bend * q_bend
  tau_ankle = float(data.qfrc_applied[da])
  tau_m = float(data.actuator_force[0]) if data.actuator_force.size else tau_cmd
  # constraint force (connect)
  efc = float(np.linalg.norm(data.efc_force)) if data.efc_force.size else 0.0

  den = abs(tau_bend) + abs(tau_ankle) + 1e-12
  return {
    "k_bend": k_bend,
    "stable": bool(np.isfinite(data.qacc).all()),
    "tau_motor": tau_m,
    "q_bend_deg": float(np.degrees(q_bend)),
    "tau_bend": float(tau_bend),
    "tau_ankle_hold": float(tau_ankle),
    "efc_force_norm": efc,
    "frac_to_bend": float(abs(tau_bend) / den),
    "frac_to_ankle": float(abs(tau_ankle) / den),
  }


def tracking_ratio(k_bend: float, amp: float = 0.2, f_hz: float = 0.4, T: float = 5.0) -> dict:
  model = make_model(k_bend)
  data = mujoco.MjData(model)
  j = ids(model)
  qa, qm = model.jnt_qposadr[j["ankle"]], model.jnt_qposadr[j["motor"]]
  dm = model.jnt_dofadr[j["motor"]]
  mujoco.mj_resetData(model, data)
  mujoco.mj_forward(model, data)
  n = int(T / model.opt.timestep)
  ankle = np.zeros(n)
  kp_m, kd_m = 30.0, 1.2
  for i in range(n):
    t = i * model.opt.timestep
    des = amp * np.sin(2 * np.pi * f_hz * t)
    data.ctrl[0] = kp_m * (des - data.qpos[qm]) - kd_m * data.qvel[dm]
    if not np.isfinite(data.qacc).all():
      break
    mujoco.mj_step(model, data)
    ankle[i] = data.qpos[qa]
  # parallelogram: ankle ≈ -motor; ratio of peak-to-peak
  return {
    "k_bend": k_bend,
    "ratio": float(np.ptp(ankle[: i + 1]) / max(2 * amp, 1e-9)),
    "amp_ankle": float(np.ptp(ankle[: i + 1]) / 2),
  }


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  ks = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
  static_rows, track_rows = [], []
  for k in ks:
    s = static_split(k)
    t = tracking_ratio(k)
    static_rows.append(s)
    track_rows.append(t)
    print(
      f"k={k:7.1f}  stable={s['stable']}  bend={s['q_bend_deg']:+6.2f}°  "
      f"split bend/ankle={s['frac_to_bend']:.1%}/{s['frac_to_ankle']:.1%}  "
      f"track={t['ratio']:.3f}",
      flush=True,
    )

  summary = {
    "geometry_m": {"L_shin": L, "offset": D, "crank": CRANK},
    "method": "mid-rod torsional spring; ankle locked with PD; motor constant torque",
    "static": static_rows,
    "tracking": track_rows,
  }
  (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

  fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
  ks_a = [r["k_bend"] for r in static_rows]
  axes[0].plot(ks_a, [100 * r["frac_to_bend"] for r in static_rows], "o-", label="absorbed by bend")
  axes[0].plot(ks_a, [100 * r["frac_to_ankle"] for r in static_rows], "s-", label="to ankle hold")
  axes[0].set_xscale("log")
  axes[0].set_xlabel(r"$k_{bend}$ [N·m/rad]")
  axes[0].set_ylabel("torque-path share [%]")
  axes[0].set_title("Static load: where motor torque goes")
  axes[0].grid(True, which="both", alpha=0.3)
  axes[0].legend()

  axes[1].plot(ks_a, [r["ratio"] for r in track_rows], "o-", color="tab:green")
  axes[1].axhline(1.0, color="0.5", ls="--", lw=0.8)
  axes[1].set_xscale("log")
  axes[1].set_xlabel(r"$k_{bend}$ [N·m/rad]")
  axes[1].set_ylabel("ankle amp / motor amp")
  axes[1].set_title("Free parallelogram tracking")
  axes[1].set_ylim(0, 1.2)
  axes[1].grid(True, which="both", alpha=0.3)

  fig.suptitle("H5-like parallel pushrod with bending compliance")
  fig.tight_layout()
  fig.savefig(OUT / "force_split.png", dpi=140)
  print("wrote", OUT / "force_split.png")

  soft = min(static_rows, key=lambda r: abs(r["k_bend"] - 2))
  mid = min(static_rows, key=lambda r: abs(r["k_bend"] - 20))
  stiff = min(static_rows, key=lambda r: abs(r["k_bend"] - 200))
  print(
    f"\nSoft plate  k≈{soft['k_bend']}: {soft['frac_to_bend']:.0%}→bend, {soft['frac_to_ankle']:.0%}→ankle"
  )
  print(
    f"Medium     k≈{mid['k_bend']}: {mid['frac_to_bend']:.0%}→bend, {mid['frac_to_ankle']:.0%}→ankle"
  )
  print(
    f"Stiff rod  k≈{stiff['k_bend']}: {stiff['frac_to_bend']:.0%}→bend, {stiff['frac_to_ankle']:.0%}→ankle"
  )


if __name__ == "__main__":
  main()
