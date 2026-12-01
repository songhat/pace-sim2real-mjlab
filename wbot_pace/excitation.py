"""WBOT chirp excitation: one shared sweep, per-joint center and amplitude.

q_j(t) = center_j + amp_j * sin(2*pi*(f0*t + (f1 - f0) / (2T) * t^2))

Values are for the left side; roll/yaw joints are mirrored on the right. With a
shared sine, s = +1 folds every leg (hip flex, knee bend, ankle dorsiflex) while
the hips spread outward, and s = -1 straightens the legs with the hips neutral.
"""

from __future__ import annotations

import torch

from .wbot_pace_env_cfg import JOINT_ORDER

# (center, amplitude) for the left joint; amplitude sign sets the phase.
LEFT_PROFILE: dict[str, tuple[float, float]] = {
  "hip_pitch": (-0.35, -0.45),  # [-0.80, 0.10]
  "hip_roll": (0.12, 0.12),  # [0.00, 0.24] outward
  "hip_yaw": (0.0, -0.25),  # toe-in only while the hips are spread
  "knee": (0.80, 0.55),  # [0.25, 1.35]
  "ankle_pitch": (-0.15, -0.35),  # [-0.50, 0.20]
  "ankle_roll": (0.0, 0.20),
  "shoulder_pitch": (0.0, 0.50),  # arm swings back while the thigh lifts
  "shoulder_roll": (0.45, 0.25),  # [0.20, 0.70] outward
  "shoulder_yaw": (0.0, 0.40),
  "elbow": (0.90, 0.45),  # [0.45, 1.35]
}

MIRRORED = ("hip_roll", "hip_yaw", "ankle_roll", "shoulder_roll", "shoulder_yaw")

JOINT_GROUPS = {
  "all": JOINT_ORDER,
  "legs": JOINT_ORDER[:12],
  "arms": JOINT_ORDER[12:],
  "ankle_pitch": tuple(j for j in JOINT_ORDER if "ankle_pitch" in j),
  "ankle_roll": tuple(j for j in JOINT_ORDER if "ankle_roll" in j),
  "ankles": tuple(j for j in JOINT_ORDER if "ankle_" in j),
  "hip_pitch": tuple(j for j in JOINT_ORDER if "hip_pitch" in j),
  "hip_roll": tuple(j for j in JOINT_ORDER if "hip_roll" in j),
  "shoulder_pitch": tuple(j for j in JOINT_ORDER if "shoulder_pitch" in j),
  "shoulder_roll": tuple(j for j in JOINT_ORDER if "shoulder_roll" in j),
  "left_shoulder_pitch": ("left_shoulder_pitch_joint",),
}


def _key(joint: str) -> str:
  return joint.removeprefix("left_").removeprefix("right_").removesuffix("_joint")


def profile(
  amp_scale: float = 1.0, excite: str = "all"
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-joint (center, amplitude) in JOINT_ORDER.

  Non-excited joints hold 0 (do not snap to the full-body chirp pose).
  """
  excited = set(JOINT_GROUPS[excite])
  centers, amps = [], []
  for joint in JOINT_ORDER:
    center, amp = LEFT_PROFILE[_key(joint)]
    if joint.startswith("right_") and _key(joint) in MIRRORED:
      center, amp = -center, -amp
    if joint in excited:
      centers.append(center)
      amps.append(amp * amp_scale)
    else:
      centers.append(0.0)
      amps.append(0.0)
  return torch.tensor(centers), torch.tensor(amps)


def chirp_phase(time: torch.Tensor, duration: float, f0: float, f1: float) -> torch.Tensor:
  return 2 * torch.pi * (f0 * time + (f1 - f0) / (2 * duration) * torch.square(time))


def wbot_chirp(
  *,
  duration: float,
  dt: float,
  min_frequency: float,
  max_frequency: float,
  amp_scale: float = 1.0,
  excite: str = "all",
  hold_steps: int = 1,
  device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (time [N], target [N, 20]) sampled at the simulator step.

  ``hold_steps`` > 1 zero-order-holds the target like a policy running every
  ``hold_steps`` physics steps (4 for 50 Hz at dt = 5 ms).
  """
  if duration <= 0.0 or min_frequency <= 0.0 or max_frequency <= 0.0:
    raise ValueError("duration and chirp frequencies must be positive")
  num_steps = max(1, int(round(duration / dt)))
  time = torch.arange(num_steps, dtype=torch.float32, device=device) * dt
  held_time = torch.div(torch.arange(num_steps, device=device), hold_steps, rounding_mode="floor") * hold_steps * dt
  s = torch.sin(chirp_phase(held_time, duration, min_frequency, max_frequency))
  centers, amps = profile(amp_scale, excite)
  target = centers.to(device) + amps.to(device) * s.unsqueeze(-1)
  return time, target
