"""PACE motor that delays the position target instead of the computed torque.

WBOT drives run the PD loop in firmware (MIT mode) on the current joint state;
latency only affects the position target, and WBOT training models it the same
way (mjlab command delay). Delaying the whole PD torque also puts the damping
term on stale velocity, which destabilizes the light hip_yaw / ankle / arm
links for a few steps of lag.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from mjlab.actuator import DcMotorActuator
from mjlab.actuator.actuator import ActuatorCmd

from pace_sim2real.utils.pace_actuator import PaceDCMotor
from pace_sim2real.utils.pace_actuator_cfg import PaceDCMotorCfg


class CommandDelayPaceMotor(PaceDCMotor):
  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    if self._torque_delay_buffer is not None:
      self._torque_delay_buffer.append(cmd.position_target)
      cmd = replace(cmd, position_target=self._torque_delay_buffer.compute())
    torque = DcMotorActuator.control_law(
      {
        "stiffness": self.stiffness,
        "damping": self.damping,
        "force_limit": self.force_limit,
        "saturation_effort": self.saturation_effort,
        "velocity_limit_motor": self.velocity_limit_motor,
      },
      cmd,
    )
    # Post-PD transmission scale (e.g. linkage force path η). Applied every step
    # on the torque that actually goes into the plant.
    scale = float(getattr(self.cfg, "force_scale", 1.0))
    if scale != 1.0:
      torque = torque * scale
    return torque


class CommandDelayPaceMotorCfg(PaceDCMotorCfg):
  def __init__(self, *args, force_scale: float = 1.0, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.class_type = CommandDelayPaceMotor
    self.force_scale = float(force_scale)

  def build(self, entity, target_ids: list[int], target_names: list[str]) -> CommandDelayPaceMotor:
    return CommandDelayPaceMotor(self, entity, target_ids, target_names)
