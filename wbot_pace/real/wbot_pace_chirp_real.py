#!/usr/bin/env python3
"""Play the PACE chirp on the real WBOT and log joint states (runs on the robot, Foxy).

The robot must hang freely with nothing touching the legs or arms, and wbot_deploy
must be running. Targets go to /wbot/joint_commands every publish_stride trajectory
samples (50 Hz, like the policy) with the deployment Kp/Kd stored in the trajectory file.

Sequence: ramp from the current pose to the chirp start pose -> settle -> chirp ->
ramp back to the start pose -> ramp back to the initial pose -> stop publishing
(wbot_deploy's watchdog then sets Kp=0 and keeps Kd, i.e. damping mode).

  source ~/wbot_ros_env.sh
  python3 wbot_pace_chirp_real.py --traj traj.npz --dry_run   # check feedback only
  python3 wbot_pace_chirp_real.py --traj traj.npz --out chirp_real.npz
"""

from __future__ import print_function

import argparse
import json
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from wbot_deploy.msg import JointCommand

ALIASES = {"left_knee_pitch_joint": "left_knee_joint", "right_knee_pitch_joint": "right_knee_joint"}
PHASE_RAMP_IN, PHASE_SETTLE, PHASE_CHIRP, PHASE_RAMP_OUT, PHASE_ABORT = range(5)


class Abort(Exception):
  pass


class JointLog(object):
  def __init__(self, joint_order):
    self.joint_order = list(joint_order)
    self.perm = None
    self.lock = threading.Lock()
    self.t, self.stamp, self.pos, self.vel, self.eff = [], [], [], [], []
    self.q = None
    self.v = None
    self.t_last = None

  def on_msg(self, msg):
    t = time.monotonic()
    if self.perm is None:
      names = [ALIASES.get(n, n) for n in msg.name]
      self.perm = [names.index(j) for j in self.joint_order]
    q = np.asarray(msg.position, dtype=np.float64)[self.perm]
    v = np.asarray(msg.velocity, dtype=np.float64)[self.perm]
    e = np.asarray(msg.effort, dtype=np.float64)[self.perm] if len(msg.effort) else np.zeros_like(q)
    with self.lock:
      self.t.append(t)
      self.stamp.append(msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec)
      self.pos.append(q)
      self.vel.append(v)
      self.eff.append(e)
      self.q, self.v, self.t_last = q, v, t

  def latest(self):
    with self.lock:
      return self.q, self.v, self.t_last


def sleep_until(t_next):
  remaining = t_next - time.monotonic()
  if remaining > 0.001:
    time.sleep(remaining - 0.001)
  while time.monotonic() < t_next:
    pass


def cosine_ramp(q_from, q_to, n):
  for k in range(1, n + 1):
    s = 0.5 - 0.5 * np.cos(np.pi * k / n)
    yield q_from + s * (q_to - q_from)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--traj", required=True)
  ap.add_argument("--out", default="/tmp/wbot_pace_chirp_real.npz")
  ap.add_argument("--ramp", type=float, default=4.0, help="ramp time to/from the start pose [s]")
  ap.add_argument("--settle", type=float, default=2.0)
  ap.add_argument("--leg_vel_max", type=float, default=12.0)
  ap.add_argument("--arm_vel_max", type=float, default=20.0)
  ap.add_argument("--feedback_timeout", type=float, default=0.1)
  ap.add_argument("--dry_run", action="store_true", help="only read joint states, never publish")
  ap.add_argument("--yes", action="store_true", help="skip the interactive confirmation")
  args = ap.parse_args()

  traj = np.load(args.traj)
  meta = json.loads(str(traj["meta"]))
  joint_order = meta["joint_order"]
  stride = int(meta.get("publish_stride", 1))
  dt = float(meta["dt"]) * stride
  target = np.asarray(traj["target"], dtype=np.float64)[::stride]
  kp = [float(x) for x in traj["kp"]]
  kd = [float(x) for x in traj["kd"]]
  n_joint = len(joint_order)
  vel_max = np.array([args.leg_vel_max if i < 12 else args.arm_vel_max for i in range(n_joint)])

  rclpy.init()
  node = Node("wbot_pace_chirp_real")
  log = JointLog(joint_order)
  node.create_subscription(
    JointState, "/wbot/joint_states", log.on_msg,
    QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10,
               durability=DurabilityPolicy.VOLATILE))
  pub = node.create_publisher(
    JointCommand, "/wbot/joint_commands",
    QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1,
               durability=DurabilityPolicy.VOLATILE))
  executor = SingleThreadedExecutor()
  executor.add_node(node)
  spin_thread = threading.Thread(target=executor.spin, daemon=True)
  spin_thread.start()

  t_wait = time.monotonic() + 3.0
  while log.latest()[0] is None and time.monotonic() < t_wait:
    time.sleep(0.01)
  if log.latest()[0] is None:
    raise SystemExit("没有收到 /wbot/joint_states，wbot_deploy 是否在运行？")
  time.sleep(1.0)
  q_init = log.latest()[0].copy()
  # Hold non-excited joints at the live pose so partial chirps (e.g. ankle_pitch
  # only) do not ramp the rest of the body to the exported zeros/centers.
  held = []
  for i in range(n_joint):
    if float(np.ptp(target[:, i])) < 1e-9:
      target[:, i] = q_init[i]
      held.append(joint_order[i])
  with log.lock:
    ts = np.array(log.t)
  rate = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)
  print("joint_states %.0f Hz; current q -> chirp start pose (rad):" % rate)
  if held:
    print("holding %d non-excited joint(s) at current pose" % len(held))
  for i, name in enumerate(joint_order):
    print("  %-28s q=%+.3f start=%+.3f delta=%+.3f  chirp range [%+.2f, %+.2f]" % (
      name, q_init[i], target[0, i], target[0, i] - q_init[i], target[:, i].min(), target[:, i].max()))
  print("chirp: %.1f s, %.2f-%.1f Hz, amp_scale %.2f, excite %s" % (
    meta["duration"], meta["min_frequency"], meta["max_frequency"], meta["amp_scale"], meta["excite"]))

  if args.dry_run:
    print("dry run: nothing published")
    executor.shutdown()
    rclpy.shutdown()
    return
  if pub.get_subscription_count() == 0:
    raise SystemExit("/wbot/joint_commands 没有订阅者，wbot_deploy 是否在运行？")
  if not args.yes:
    answer = input("机器人已吊起、四肢悬空无接触、急停在手边？输入 yes 开始: ")
    if answer.strip().lower() != "yes":
      raise SystemExit("cancelled")

  cmd_t, cmd_target, cmd_phase = [], [], []
  state = {"t_next": time.monotonic(), "chirp_t0": None, "abort": None}

  def send(tgt, phase):
    msg = JointCommand()
    msg.target = [float(x) for x in tgt]
    msg.kp = kp
    msg.kd = kd
    pub.publish(msg)
    t = time.monotonic()
    cmd_t.append(t)
    cmd_target.append(np.array(tgt, dtype=np.float64))
    cmd_phase.append(phase)
    return t

  def check(tgt):
    q, v, t_last = log.latest()
    now = time.monotonic()
    if now - t_last > args.feedback_timeout:
      raise Abort("joint_states 中断 %.0f ms" % ((now - t_last) * 1e3))
    over = np.abs(v) > vel_max
    if over.any():
      i = int(np.argmax(np.abs(v) - vel_max))
      raise Abort("%s 速度 %.1f rad/s 超过 %.1f" % (joint_order[i], v[i], vel_max[i]))

  def play(targets, phase):
    for tgt in targets:
      check(tgt)
      t = send(tgt, phase)
      if phase == PHASE_CHIRP and state["chirp_t0"] is None:
        state["chirp_t0"] = t
      state["t_next"] += dt
      sleep_until(state["t_next"])

  n_ramp = max(1, int(round(args.ramp / dt)))
  start = target[0]
  try:
    try:
      state["t_next"] = time.monotonic()
      print("ramp in %.1f s" % args.ramp)
      play(cosine_ramp(log.latest()[0].copy(), start, n_ramp), PHASE_RAMP_IN)
      print("settle %.1f s" % args.settle)
      play([start] * int(round(args.settle / dt)), PHASE_SETTLE)
      print("chirp %.1f s" % meta["duration"])
      play(target, PHASE_CHIRP)
      play([target[-1]] * int(round(0.3 / dt)), PHASE_RAMP_OUT)
      print("ramp out")
      play(cosine_ramp(target[-1], start, n_ramp), PHASE_RAMP_OUT)
      play(cosine_ramp(start, q_init, n_ramp), PHASE_RAMP_OUT)
      play([q_init] * int(round(0.5 / dt)), PHASE_RAMP_OUT)
    except KeyboardInterrupt:
      raise Abort("Ctrl-C")
  except Abort as e:
    state["abort"] = str(e)
    print("ABORT: %s -> 保持当前位置 1 s 后停止发布（阻尼模式）" % e)
    hold = log.latest()[0].copy()
    for _ in range(int(round(1.0 / dt))):
      send(hold, PHASE_ABORT)
      time.sleep(dt)
  finally:
    with log.lock:
      js = {k: np.array(getattr(log, k)) for k in ("t", "stamp", "pos", "vel", "eff")}
    meta.update({"aborted": state["abort"], "kp": kp, "kd": kd, "ramp": args.ramp, "settle": args.settle})
    np.savez(
      args.out,
      cmd_t=np.array(cmd_t), cmd_target=np.array(cmd_target), cmd_phase=np.array(cmd_phase),
      chirp_t0=np.array(state["chirp_t0"] if state["chirp_t0"] is not None else np.nan),
      js_t=js["t"], js_stamp=js["stamp"], js_pos=js["pos"], js_vel=js["vel"], js_eff=js["eff"],
      traj_time=np.asarray(traj["time"]), traj_target=np.asarray(traj["target"]), meta=np.array(json.dumps(meta)))
    print("wrote %s (%d commands, %d joint_states, aborted=%s)" % (
      args.out, len(cmd_t), len(js["t"]), state["abort"]))
    executor.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
  main()
