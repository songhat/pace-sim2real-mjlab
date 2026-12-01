"""Registers the WBOT 20-DoF PACE task (use with --task-module wbot_pace)."""

from mjlab.tasks.registry import register_mjlab_task

from pace_sim2real.tasks.manager_based.pace.agents.rsl_rl_ppo_cfg import ppo_runner_cfg

from .wbot_pace_env_cfg import TASK_ID, wbot_pace_env_cfg

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=wbot_pace_env_cfg(),
  play_env_cfg=wbot_pace_env_cfg(play=True),
  rl_cfg=ppo_runner_cfg(),
)

__all__ = ["TASK_ID"]
