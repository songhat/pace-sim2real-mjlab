"""PACE CMA-ES fit for WBOT with a lean physics loop.

Same optimizer, model and scoring as scripts/pace/fit.py, but each step only runs
action -> actuator -> mj_step -> entity update. The PACE task has no terminations,
events or observations that change state, so ManagerBasedRlEnv.step's manager
work is pure overhead (about 70% of the step at 4096 worlds). Diverged candidate
worlds score badly instead of aborting the run, without a per-step host sync.

One trajectory file: every generation rolls out that full trajectory for all
candidates (same as before).

Multiple files: ``--sample_ratio`` partitions ``num_envs`` across trajectories
each generation (largest-remainder). Every candidate still sees one full
trajectory; slow bands can take more envs even if they are easier. Scores are
mean per-step MSE within each candidate's assigned trajectory.

  PYTHONPATH=. .venv/bin/python -m wbot_pace.fit --data data/a/chirp_data.pt
  PYTHONPATH=. .venv/bin/python -m wbot_pace.fit \\
    --data data/slow/train1.pt data/mid/train1.pt data/fast/train1.pt \\
    --sample_ratio 3 2 1 \\
    --eval_data data/slow/holdout.pt data/mid/holdout.pt data/fast/holdout.pt \\
    --eval_interval 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pace_sim2real import CMAESOptimizer
from pace_sim2real.scripts._common import (
  make_env,
  pace_joint_ids,
  pace_position_action,
  resolve_device,
  validate_pace_trajectory_data,
)
from pace_sim2real.utils import load_pace_artifact, project_root

from .wbot_pace_env_cfg import TASK_ID

DIVERGED_POSITION = 10.0


def ask_population(cma, count: int, chunk_rows: int = 65536) -> np.ndarray:
  """`count` sequential cmaes.CMA.ask() calls, vectorized.

  ask() draws up to n_max_resampling single samples until one is in bounds, then
  clips one more. With the mean on a bound almost every candidate exhausts the
  retries (~100 matrix-vector products each, ~10 s per generation at 4096). Here
  the normal draws are generated in blocks and assigned in the same order, and
  the RNG is then advanced by exactly the number of draws ask() would consume.
  """
  B, D = cma._eigen_decomposition()
  transform = (B * D).T
  lower, upper = cma._bounds[:, 0], cma._bounds[:, 1]
  retries, n = cma._n_max_resampling, cma._n_dim
  state = cma._rng.get_state()
  out = np.empty((count, n))
  rows = np.empty((0, n))
  feasible = np.empty(0, dtype=bool)
  base = pos = 0
  for i in range(count):
    while len(rows) - pos < retries + 1:
      z = cma._rng.randn(chunk_rows, n)
      x = cma._mean + cma._sigma * (z @ transform)
      rows = np.concatenate([rows[pos:], x])
      feasible = np.concatenate([feasible[pos:], np.all((x >= lower) & (x <= upper), axis=1)])
      base += pos
      pos = 0
    hits = np.flatnonzero(feasible[pos : pos + retries])
    if len(hits):
      out[i] = rows[pos + hits[0]]
      pos += hits[0] + 1
    else:
      out[i] = np.clip(rows[pos + retries], lower, upper)
      pos += retries + 1
  remaining = base + pos
  cma._rng.set_state(state)
  while remaining > 0:
    step = min(remaining, chunk_rows)
    cma._rng.randn(step, n)
    remaining -= step
  return out


class BatchedCMAESOptimizer(CMAESOptimizer):
  """Same sampling and update as CMAESOptimizer, with vectorized ask() and one
  host/device copy per generation instead of one per candidate."""

  def _reset_population(self) -> None:
    samples = ask_population(self.optimizer, self.optimizer.population_size)
    self.params.copy_(torch.as_tensor(samples, device=self.device))
    self.sim_params = self._params_to_sim_params(self.params)

  def evolve(self) -> None:
    if self.scores_counter == 0:
      raise RuntimeError("cannot evolve before at least one call to tell()")
    if self.iteration_counter >= self.max_iteration:
      raise RuntimeError("optimizer has already completed its configured iterations")
    weights = getattr(self, "_score_weights", None)
    if weights is None or not torch.is_tensor(weights):
      denom = float(self.scores_counter) if self.scores_counter else 1.0
      self.scores /= denom
    else:
      self.scores /= weights.clamp_min(1.0)
    self.scores_buffer[self.iteration_counter] = self.scores
    if self.save_optimization_process:
      self.sim_params_buffer[self.iteration_counter] = self.sim_params
    params = self.params.detach().cpu().numpy()
    scores = self.scores.detach().cpu().numpy()
    self.optimizer.tell([(params[i], float(scores[i])) for i in range(len(scores))])
    if self.save_interval > 0 and self.iteration_counter % self.save_interval == 0:
      mean = torch.tensor(self.optimizer._mean, device=self.device)
      self.save_checkpoint(self._params_to_sim_params(mean), self.iteration_counter)
    self._print_iteration()
    self._reset_population()
    self.scores.zero_()
    self.scores_counter = 0
    if weights is not None and torch.is_tensor(weights):
      weights.zero_()
    self._score_weights = weights
    self.iteration_counter += 1
    print("CMA-ES optimizer iteration:", self.iteration_counter)


def tell_finite(
  optimizer: CMAESOptimizer,
  sim_dof_pos: torch.Tensor,
  real_dof_pos: torch.Tensor,
  *,
  active: torch.Tensor | None = None,
) -> None:
  """CMAESOptimizer.tell without validation syncs; NaN/Inf worlds get a large residual.

  ``active`` (bool [N]) skips finished trajectory slices so shorter chirps do not
  keep accumulating after they end. Per-env step counts live in ``_score_weights``.
  """
  sim_dof_pos = torch.nan_to_num(
    sim_dof_pos, nan=DIVERGED_POSITION, posinf=DIVERGED_POSITION, neginf=-DIVERGED_POSITION
  ).clamp(-DIVERGED_POSITION, DIVERGED_POSITION)
  residual = sim_dof_pos - real_dof_pos - optimizer.sim_params[:, optimizer.bias_idx]
  sample = torch.sum(torch.square(residual), dim=1)
  if active is None:
    optimizer.sim_dof_pos_buffer[:, optimizer.scores_counter, :].copy_(sim_dof_pos)
    optimizer.scores.add_(sample)
    optimizer.scores_counter += 1
    if not hasattr(optimizer, "_score_weights") or optimizer._score_weights is None:
      optimizer._score_weights = torch.zeros_like(optimizer.scores)
    optimizer._score_weights += 1.0
    return
  mask = active.to(dtype=optimizer.scores.dtype)
  optimizer.sim_dof_pos_buffer[:, optimizer.scores_counter, :].copy_(sim_dof_pos)
  optimizer.scores.add_(sample * mask)
  if not hasattr(optimizer, "_score_weights") or optimizer._score_weights is None:
    optimizer._score_weights = torch.zeros_like(optimizer.scores)
  optimizer._score_weights.add_(mask)
  optimizer.scores_counter += 1


def trajectory_sample_ratios(n_traj: int, sample_ratio: list[float] | None) -> np.ndarray:
  """Positive weights over trajectories (normalized later by env allocation)."""
  if sample_ratio is None:
    ratios = np.ones(n_traj, dtype=np.float64)
  else:
    if len(sample_ratio) != n_traj:
      raise ValueError(f"--sample_ratio length {len(sample_ratio)} must match --data length {n_traj}")
    if any(r <= 0 for r in sample_ratio):
      raise ValueError(f"--sample_ratio values must be positive, got {sample_ratio}")
    ratios = np.asarray(sample_ratio, dtype=np.float64)
  return ratios


def allocate_env_counts(n_envs: int, ratios: np.ndarray) -> np.ndarray:
  """Partition ``n_envs`` across trajectories by ratio (largest remainder)."""
  if n_envs < 1:
    raise ValueError(f"n_envs must be positive, got {n_envs}")
  if len(ratios) < 1:
    raise ValueError("ratios must be non-empty")
  weights = ratios.astype(np.float64)
  if np.any(weights <= 0):
    raise ValueError(f"ratios must be positive, got {ratios}")
  raw = weights / weights.sum() * n_envs
  counts = np.floor(raw).astype(np.int64)
  # Prefer giving the leftover seats to the largest fractional parts.
  leftover = int(n_envs - counts.sum())
  if leftover:
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:leftover]] += 1
  # If flooring zeroed a positive-ratio traj while we still have seats, steal
  # one from the largest bucket so every traj with weight > 0 gets >=1 when
  # n_envs >= n_traj.
  if n_envs >= len(counts):
    for i in range(len(counts)):
      if counts[i] == 0:
        donor = int(np.argmax(counts))
        if counts[donor] <= 1:
          break
        counts[donor] -= 1
        counts[i] = 1
  assert int(counts.sum()) == n_envs
  return counts


def is_leg_joint(name: str) -> bool:
  return any(part in name for part in ("hip", "knee", "ankle"))


def select_joints(
  joint_order: list[str], bounds: torch.Tensor, data: dict, keep: list[int]
) -> tuple[list[str], torch.Tensor, dict]:
  """Restrict a PACE problem to joint_order[keep]: bounds rows per block, data columns."""
  n = len(joint_order)
  rows = [block * n + j for block in range(4) for j in keep] + [4 * n]
  data = dict(data)
  for key in ("dof_pos", "des_dof_pos"):
    data[key] = data[key][:, keep]
  return [joint_order[j] for j in keep], bounds[rows], data


def action_sequence(env, robot, joint_ids: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """[samples, action_dim] actions, using the same column mapping as pace_position_action."""
  probe = torch.arange(1, len(joint_ids) + 1, device=env.device, dtype=torch.float32)
  row = pace_position_action(env, robot, joint_ids, probe.unsqueeze(0).repeat(env.num_envs, 1))[0]
  actions = torch.zeros((len(target), row.numel()), device=env.device)
  for j in range(len(joint_ids)):
    actions[:, int(torch.nonzero(row == j + 1))] = target[:, j]
  return actions


def lean_step(env, action: torch.Tensor) -> None:
  env.action_manager.process_action(action)
  for _ in range(env.cfg.decimation):
    env.action_manager.apply_action()
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(dt=env.physics_dt)


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--num_envs", type=int, default=4096, help="CMA-ES population size.")
  p.add_argument("--device", type=str, default=None)
  p.add_argument(
    "--data",
    type=str,
    nargs="+",
    required=True,
    help="One or more chirp_data.pt paths. With multiple files, num_envs is "
    "partitioned across them each generation by --sample_ratio.",
  )
  p.add_argument(
    "--sample_ratio",
    type=float,
    nargs="+",
    default=None,
    help="Per --data file weights for env allocation (default: equal). "
    "Example slow/mid/fast: --sample_ratio 3 2 1 → ~50%%/33%%/17%% of envs. "
    "Each candidate still rolls out one full assigned trajectory.",
  )
  p.add_argument("--seed", type=int, default=0, help="Reserved RNG seed (env allocation is deterministic).")
  p.add_argument(
    "--eval_data",
    type=str,
    nargs="+",
    default=None,
    help="Hold-out chirp_data.pt paths. Every --eval_interval generations the CMA mean "
    "is rolled out on each file; prints mean per-step MSE (same residual as training).",
  )
  p.add_argument("--eval_interval", type=int, default=50, help="Evaluate every N generations (default 50).")
  p.add_argument("--max_iterations", type=int, default=None)
  p.add_argument(
    "--joints",
    choices=("all", "legs", "arms"),
    default="all",
    help="legs / arms: fit only that limb; the other keeps nominal parameters and a zero "
    "target (the base is fixed, so the limbs do not affect each other).",
  )
  return p


def load_fit_trajectories(
  paths: list[str],
  *,
  env,
  robot,
  joint_order: list[str],
  bounds: torch.Tensor,
  joints: str,
  device: str,
) -> tuple[list[str], torch.Tensor, list[dict], dict]:
  """Load / validate each trajectory; buffer sized to the longest full trajectory."""
  keep = None
  if joints != "all":
    keep = [j for j, name in enumerate(joint_order) if is_leg_joint(name) == (joints == "legs")]

  trajs: list[dict] = []
  order_full = list(joint_order)
  order_use = order_full
  bounds_out = bounds
  joint_ids = None
  for path in paths:
    data = load_pace_artifact(Path(path), map_location=device)
    if keep is not None:
      order_use, bounds_out, data = select_joints(order_full, bounds, data, keep)
    _, measured, target = validate_pace_trajectory_data(
      data, physics_dt=env.physics_dt, joint_count=len(order_use)
    )
    if joint_ids is None:
      joint_ids = pace_joint_ids(robot, order_use, device)
    measured = measured.to(device)
    actions = action_sequence(env, robot, joint_ids, target.to(device))
    trajs.append(
      {
        "path": str(Path(path).resolve()),
        "measured": measured,
        "actions": actions,
        "dof_pos": data["dof_pos"].cpu(),
        "des_dof_pos": data["des_dof_pos"].cpu(),
      }
    )
    print(f"[INFO] loaded {path}: {len(measured)} samples ({len(measured) * env.physics_dt:.2f}s)")

  # Optimizer buffer must cover the longest full rollout used in any generation.
  longest = max(trajs, key=lambda t: len(t["measured"]))
  concat = {
    "dof_pos": longest["dof_pos"],
    "des_dof_pos": longest["des_dof_pos"],
    "time": torch.arange(len(longest["measured"]), dtype=torch.float32) * float(env.physics_dt),
  }
  return order_use, bounds_out, trajs, concat


def evaluate_mean_mse(
  optimizer: CMAESOptimizer,
  *,
  env,
  robot,
  joint_ids: torch.Tensor,
  eval_trajs: list[dict],
  n_envs: int,
) -> tuple[float, list[tuple[str, float]]]:
  """Roll out the current CMA mean on each eval traj; return overall and per-file MSE."""
  mean = torch.as_tensor(optimizer.optimizer._mean, device=optimizer.device, dtype=torch.float32)
  mean_sim = optimizer._params_to_sim_params(mean).unsqueeze(0).expand(n_envs, -1).contiguous()
  saved = optimizer.sim_params
  optimizer.sim_params = mean_sim
  bias = mean_sim[0, optimizer.bias_idx]
  total_sse = 0.0
  total_steps = 0
  per_file: list[tuple[str, float]] = []
  try:
    for traj in eval_trajs:
      env.reset()
      initial = traj["measured"][0].unsqueeze(0).repeat(n_envs, 1)
      optimizer.update_simulator(env, robot, joint_ids, initial)
      sse = 0.0
      measured, actions = traj["measured"], traj["actions"]
      for step in range(len(measured)):
        q = robot.data.joint_pos[0, joint_ids]
        residual = torch.nan_to_num(
          q - measured[step] - bias,
          nan=DIVERGED_POSITION,
          posinf=DIVERGED_POSITION,
          neginf=-DIVERGED_POSITION,
        ).clamp(-DIVERGED_POSITION, DIVERGED_POSITION)
        sse += float(torch.sum(torch.square(residual)))
        lean_step(env, actions[step].expand(n_envs, -1))
      mse = sse / max(len(measured), 1)
      per_file.append((Path(traj["path"]).name, mse))
      total_sse += sse
      total_steps += len(measured)
  finally:
    optimizer.sim_params = saved
  overall = total_sse / max(total_steps, 1)
  return overall, per_file


def run(args: argparse.Namespace) -> torch.Tensor:
  device = resolve_device(args.device)
  env = make_env(TASK_ID, args.num_envs, device, task_module="wbot_pace")
  optimizer: BatchedCMAESOptimizer | None = None
  try:
    robot = env.scene["robot"]
    sim2real = env.cfg.sim2real
    joint_order, bounds, trajs, concat = load_fit_trajectories(
      args.data,
      env=env,
      robot=robot,
      joint_order=list(sim2real.joint_order),
      bounds=sim2real.bounds_params,
      joints=args.joints,
      device=device,
    )
    eval_trajs: list[dict] = []
    if args.eval_data:
      if args.eval_interval <= 0:
        raise ValueError("--eval_interval must be positive when --eval_data is set")
      _, _, eval_trajs, _ = load_fit_trajectories(
        args.eval_data,
        env=env,
        robot=robot,
        joint_order=list(sim2real.joint_order),
        bounds=sim2real.bounds_params,
        joints=args.joints,
        device=device,
      )
      print(f"[INFO] eval every {args.eval_interval} gens on {len(eval_trajs)} hold-out trajs")
    ratios = trajectory_sample_ratios(len(trajs), args.sample_ratio)
    log_dir = project_root() / "logs" / "pace" / sim2real.robot_name
    if args.joints != "all":
      log_dir = log_dir / args.joints
    joint_ids = pace_joint_ids(robot, joint_order, device)
    n = env.num_envs
    counts = allocate_env_counts(n, ratios)
    slices: list[slice] = []
    start = 0
    for c in counts:
      slices.append(slice(start, start + int(c)))
      start += int(c)
    print(
      "[INFO] per-generation env partition: "
      + ", ".join(
        f"{Path(t['path']).name}={int(c)} ({int(c) / n:.1%})" for t, c in zip(trajs, counts)
      )
    )
    max_steps = max(len(t["measured"]) for t, c in zip(trajs, counts) if int(c) > 0)
    action_dim = trajs[0]["actions"].shape[1]
    n_joints = trajs[0]["measured"].shape[1]
    optimizer = BatchedCMAESOptimizer(
      bounds=bounds,
      population_size=n,
      log_dir=log_dir,
      joint_order=joint_order,
      max_iteration=sim2real.cmaes.max_iteration if args.max_iterations is None else args.max_iterations,
      data=concat,
      device=device,
      epsilon=sim2real.cmaes.epsilon,
      sigma=sim2real.cmaes.sigma,
      save_interval=sim2real.cmaes.save_interval,
      save_optimization_process=sim2real.cmaes.save_optimization_process,
    )
    optimizer._score_weights = torch.zeros(n, device=device, dtype=torch.float32)

    def maybe_eval(tag: str) -> None:
      if not eval_trajs:
        return
      overall, per_file = evaluate_mean_mse(
        optimizer, env=env, robot=robot, joint_ids=joint_ids, eval_trajs=eval_trajs, n_envs=n
      )
      detail = ", ".join(f"{name}={mse:.6g}" for name, mse in per_file)
      print(f"[EVAL] {tag} mean_MSE={overall:.6g} ({detail})")
      if getattr(optimizer, "writer", None) is not None:
        optimizer.writer.add_scalar("eval/mean_MSE", overall, optimizer.iteration_counter)
        for name, mse in per_file:
          optimizer.writer.add_scalar(f"eval/MSE/{name}", mse, optimizer.iteration_counter)

    measured_step = torch.zeros(n, n_joints, device=device)
    action_step = torch.zeros(n, action_dim, device=device)
    active = torch.zeros(n, dtype=torch.bool, device=device)
    initial = torch.zeros(n, n_joints, device=device)
    for traj, sl in zip(trajs, slices):
      if sl.start == sl.stop:
        continue
      initial[sl] = traj["measured"][0]

    while True:
      print(
        f"[INFO] generation {optimizer.iteration_counter}: "
        f"env-partitioned rollout max_steps={max_steps} "
        + "["
        + ", ".join(f"{Path(t['path']).name}:{int(c)}" for t, c in zip(trajs, counts))
        + "]"
      )
      env.reset()
      optimizer.update_simulator(env, robot, joint_ids, initial)
      for step in range(max_steps):
        measured_step.zero_()
        action_step.zero_()
        active.zero_()
        for traj, sl in zip(trajs, slices):
          if sl.start == sl.stop or step >= len(traj["measured"]):
            continue
          measured_step[sl] = traj["measured"][step]
          action_step[sl] = traj["actions"][step]
          active[sl] = True
        tell_finite(
          optimizer,
          robot.data.joint_pos[:, joint_ids],
          measured_step,
          active=active,
        )
        lean_step(env, action_step)
      optimizer.evolve()
      if eval_trajs and optimizer.iteration_counter % args.eval_interval == 0:
        maybe_eval(f"gen {optimizer.iteration_counter}")
      if optimizer.finished():
        break
    if eval_trajs:
      maybe_eval("final")
    best = optimizer.get_best_sim_params()
    print("[INFO] Best PACE parameters:", best.tolist())
    return best
  finally:
    if optimizer is not None:
      optimizer.close()
    env.close()


def main() -> None:
  run(build_parser().parse_args())


if __name__ == "__main__":
  main()
