"""
Motion Control Agent using Pydantic AI.

This agent directly manipulates skeleton joint positions to create motions,
giving full control and interpretability over the motion generation process.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

from .skeleton import (
    JOINT_INFO_FOR_AGENT, JOINT_NAMES, SKELETON_PARENTS, SkeletonPose,
    create_motion_sequence, get_neutral_standing_pose
)

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

# ============================================================================
# Output Models
# ============================================================================


class ArmPoseSpec(BaseModel):
    """Specification for arm pose using angles (more intuitive than XYZ)."""
    shoulder_abduction_deg: float = Field(
        default=0.0,
        description=
        "Shoulder abduction angle (0=arm at side, 90=arm horizontal to side, 180=arm overhead)"
    )
    shoulder_flexion_deg: float = Field(
        default=0.0,
        description=
        "Shoulder flexion angle (0=arm at side, 90=arm forward horizontal, 180=arm overhead)"
    )
    elbow_flexion_deg: float = Field(
        default=0.0,
        description=
        "Elbow flexion angle (0=straight arm, 90=right angle, 145=max bend)"
    )


class KeyframeSpec(BaseModel):
    """Specification for a single keyframe in the motion."""
    time: float = Field(
        description="Time in seconds when this keyframe occurs"
    )
    right_arm: Optional[ArmPoseSpec] = Field(
        default=None, description="Right arm pose using angles"
    )
    left_arm: Optional[ArmPoseSpec] = Field(
        default=None, description="Left arm pose using angles"
    )
    raw_movements: Optional[Dict[str, List[float]]] = Field(
        default=None,
        description=
        "Optional raw joint offsets {joint_name: [dx, dy, dz]} for fine control"
    )
    description: str = Field(description="What's happening at this keyframe")


class MotionPlan(BaseModel):
    """Complete motion plan with keyframes."""
    name: str = Field(description="Name of the motion")
    description: str = Field(description="Description of what the motion does")
    duration: float = Field(description="Total duration in seconds")
    keyframes: List[KeyframeSpec] = Field(
        description="Ordered list of keyframes"
    )
    noise_level: float = Field(
        default=0.003,
        description=
        "Micro-movement noise amplitude in meters (0.002-0.01 typical, makes motion human-like)"
    )
    smoothness: float = Field(
        default=0.8,
        description="Motion smoothness factor (0.5=jerky, 0.95=very smooth)"
    )
    reasoning: str = Field(
        description="Biomechanical reasoning for this motion"
    )


# ============================================================================
# Dependencies
# ============================================================================


@dataclass
class MotionDependencies:
    """Dependencies for the motion agent."""

    fps: int = 20
    neutral_pose: SkeletonPose = None

    def __post_init__(self):
        if self.neutral_pose is None:
            self.neutral_pose = get_neutral_standing_pose()


# ============================================================================
# Biomechanical Helper Functions
# ============================================================================


def compute_arm_positions_from_angles(
    shoulder_pos: np.ndarray,
    shoulder_abduction_deg: float,
    shoulder_flexion_deg: float,
    elbow_flexion_deg: float,
    upper_arm_length: float = 0.27,
    forearm_length: float = 0.27,
    side: str = "right"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute shoulder, elbow, wrist positions from joint angles.
    
    Uses proper rotation around shoulder joint to create arc motion.
    This is the key function that makes arm movements look natural.
    """
    # Convert to radians
    abd_rad = np.radians(shoulder_abduction_deg)
    flex_rad = np.radians(shoulder_flexion_deg)
    elbow_rad = np.radians(elbow_flexion_deg)

    # Direction multiplier for left vs right
    side_mult = -1.0 if side == "right" else 1.0

    # Upper arm direction based on shoulder angles
    # Key insight: abduction rotates arm in frontal plane (XY)
    # The arm forms an ARC, not a straight line translation

    if abs(shoulder_flexion_deg) < 1.0:
        # Pure abduction - arm moves in arc in frontal plane (X-Y)
        upper_arm_dir = np.array(
            [
                side_mult * np.sin(abd_rad),  # X: outward
                -np.cos(abd_rad),  # Y: starts down, goes horizontal at 90°
                0.0  # Z: no forward/back
            ]
        )
    elif abs(shoulder_abduction_deg) < 1.0:
        # Pure flexion - arm moves in arc in sagittal plane (Y-Z)
        upper_arm_dir = np.array(
            [
                0.0,  # X: no left/right
                -np.cos(flex_rad),  # Y: starts down, goes horizontal at 90°
                np.sin(flex_rad)  # Z: forward
            ]
        )
    else:
        # Combined motion - spherical coordinates
        upper_arm_dir = np.array(
            [
                side_mult * np.sin(abd_rad) * np.cos(flex_rad),
                -np.cos(abd_rad) * np.cos(flex_rad),
                np.sin(flex_rad)
            ]
        )

    # Normalize and scale by upper arm length
    norm = np.linalg.norm(upper_arm_dir)
    if norm > 1e-6:
        upper_arm_dir = upper_arm_dir / norm
    elbow_pos = shoulder_pos + upper_arm_dir * upper_arm_length

    # Forearm direction - affected by elbow flexion
    if elbow_flexion_deg > 1.0:
        # Bend toward body center
        bend_axis = np.cross(upper_arm_dir, np.array([0, 0, 1]))
        if np.linalg.norm(bend_axis) < 0.1:
            bend_axis = np.cross(upper_arm_dir, np.array([1, 0, 0]))
        bend_axis = bend_axis / (np.linalg.norm(bend_axis) + 1e-8)

        # Rodrigues rotation
        forearm_dir = (
            upper_arm_dir * np.cos(elbow_rad) +
            np.cross(bend_axis, upper_arm_dir) * np.sin(elbow_rad) +
            bend_axis * np.dot(bend_axis, upper_arm_dir) *
            (1 - np.cos(elbow_rad))
        )
    else:
        forearm_dir = upper_arm_dir

    forearm_dir = forearm_dir / (np.linalg.norm(forearm_dir) + 1e-8)
    wrist_pos = elbow_pos + forearm_dir * forearm_length

    return shoulder_pos.copy(), elbow_pos, wrist_pos


def add_human_noise(
    motion: np.ndarray,
    noise_level: float = 0.003,
    smoothness: float = 0.8,
    fps: int = 20
) -> np.ndarray:
    """
    Add natural human micro-movements to motion.
    
    Real human motion has subtle tremor and postural sway even when
    "holding still". This makes motion look more natural and alive.
    """
    if noise_level <= 0:
        return motion

    T, n_joints, _ = motion.shape

    # Generate temporally correlated noise (not white noise)
    raw_noise = np.random.randn(T, n_joints, 3) * noise_level

    # Apply temporal smoothing with exponential moving average
    alpha = 1.0 - smoothness
    smoothed_noise = np.zeros_like(raw_noise)
    smoothed_noise[0] = raw_noise[0]
    for t in range(1, T):
        smoothed_noise[
            t] = alpha * raw_noise[t] + (1 - alpha) * smoothed_noise[t - 1]

    # Reduce noise for stable joints (spine, head)
    stable_joints = [0, 3, 6, 9, 12, 15]
    for j in stable_joints:
        smoothed_noise[:, j, :] *= 0.3

    # Feet should have minimal noise when standing
    feet_joints = [7, 8, 10, 11]
    for j in feet_joints:
        smoothed_noise[:, j, :] *= 0.1

    return motion + smoothed_noise


def add_breathing_motion(
    motion: np.ndarray,
    amplitude: float = 0.005,
    rate_per_minute: float = 15,
    fps: int = 20
) -> np.ndarray:
    """Add subtle breathing motion to the torso."""
    T = motion.shape[0]
    t = np.arange(T) / fps

    # Breathing cycle
    breath_freq = rate_per_minute / 60.0
    breath = np.sin(2 * np.pi * breath_freq * t) * amplitude

    # Apply to chest/spine joints (Y axis)
    chest_joints = [6, 9, 12, 13, 14]
    motion_with_breath = motion.copy()
    for j in chest_joints:
        motion_with_breath[:, j, 1] += breath

    return motion_with_breath


# ============================================================================
# Motion Control Agent
# ============================================================================

SYSTEM_PROMPT = f"""You are a biomechanics expert that creates human motion by specifying joint angles. You understand anatomy and create natural-looking motion.

{JOINT_INFO_FOR_AGENT}

## CRITICAL: How Arm Movement Works

**SHOULDER ABDUCTION** (arm to the side):
- Use `shoulder_abduction_deg` in ArmPoseSpec
- 0° = arm hanging at side (wrist at ~0.88m height)
- 90° = arm horizontal to side like T-pose (wrist at ~1.42m, shoulder height)  
- 180° = arm straight up overhead (wrist at ~2.0m)
- The arm ROTATES in an ARC around the shoulder - both X and Y change!

**SHOULDER FLEXION** (arm forward):
- Use `shoulder_flexion_deg` in ArmPoseSpec
- 0° = arm at side, 90° = arm pointing forward, 180° = arm overhead

**ELBOW FLEXION** (bend elbow):
- Use `elbow_flexion_deg` in ArmPoseSpec
- 0° = straight arm, 90° = right angle, 145° = maximum

## Natural Motion Quality

ALWAYS set these for realistic motion:
- `noise_level`: 0.002-0.01 meters of micro-movement (0.003 typical)
- `smoothness`: 0.5-0.95 (0.8 typical for controlled motion)

These add subtle human tremor and postural sway that makes motion look alive.

## Keyframe Guidelines

- Start with t=0 keyframe (neutral or starting pose)
- Use 3-5 keyframes for smooth motion
- For 90° shoulder abduction over 3 seconds:
  - t=0: arm at side (0°)
  - t=1.5: arm halfway (45°)
  - t=3.0: arm horizontal (90°)

## Example for Right Shoulder Abduction to 90°

```
keyframes:
  - time: 0.0
    right_arm: {{shoulder_abduction_deg: 0}}
    description: "Start with arm at side"
  - time: 1.5
    right_arm: {{shoulder_abduction_deg: 45}}
    description: "Arm raised halfway"
  - time: 3.0
    right_arm: {{shoulder_abduction_deg: 90}}
    description: "Arm horizontal at shoulder height"
noise_level: 0.003
smoothness: 0.85
```
"""

motion_agent = Agent(
    'openai:gpt-4o',
    deps_type=MotionDependencies,
    output_type=MotionPlan,
    instructions=SYSTEM_PROMPT,
)


@motion_agent.tool
def get_neutral_positions(
    ctx: RunContext[MotionDependencies]
) -> Dict[str, Dict[str, float]]:
    """Get the neutral standing pose joint positions.
    
    Key reference heights:
    - right_shoulder: Y = 1.42m
    - right_wrist at side: Y = 0.88m
    - right_wrist at 90° abduction: Y ≈ 1.42m (shoulder height)
    """
    pose_dict = ctx.deps.neutral_pose.to_dict()
    return {
        name: {
            "x": round(pos[0], 3),
            "y": round(pos[1], 3),
            "z": round(pos[2], 3)
        }
        for name, pos in pose_dict.items()
    }


@motion_agent.tool
def preview_arm_pose(
    ctx: RunContext[MotionDependencies],
    side: str,
    shoulder_abduction_deg: float,
    shoulder_flexion_deg: float = 0.0,
    elbow_flexion_deg: float = 0.0,
) -> Dict[str, Any]:
    """Preview where arm joints will be at given angles.
    
    Use this to verify your keyframe angles produce the desired pose.
    
    Args:
        side: "right" or "left"
        shoulder_abduction_deg: 0=down, 90=horizontal to side, 180=up
        shoulder_flexion_deg: 0=down, 90=forward, 180=up  
        elbow_flexion_deg: 0=straight, 145=max bend
    
    Returns positions and helpful info.
    """
    if side not in ["right", "left"]:
        return {
            "error": "side must be 'right' or 'left'"
        }

    shoulder_pos = ctx.deps.neutral_pose.get_joint(f"{side}_shoulder")

    _, elbow_pos, wrist_pos = compute_arm_positions_from_angles(
        shoulder_pos,
        shoulder_abduction_deg,
        shoulder_flexion_deg,
        elbow_flexion_deg,
        side=side
    )

    shoulder_height = shoulder_pos[1]
    wrist_height = wrist_pos[1]

    return {
        "shoulder": {
            "x": round(shoulder_pos[0], 3),
            "y": round(shoulder_pos[1], 3),
            "z": round(shoulder_pos[2], 3)
        },
        "elbow": {
            "x": round(elbow_pos[0], 3),
            "y": round(elbow_pos[1], 3),
            "z": round(elbow_pos[2], 3)
        },
        "wrist": {
            "x": round(wrist_pos[0], 3),
            "y": round(wrist_pos[1], 3),
            "z": round(wrist_pos[2], 3)
        },
        "analysis": {
            "wrist_height_m":
            round(wrist_height, 3),
            "shoulder_height_m":
            round(shoulder_height, 3),
            "wrist_at_shoulder_level":
            abs(wrist_height - shoulder_height) < 0.05,
            "description":
            f"At {shoulder_abduction_deg}° abduction, wrist is at {wrist_height:.2f}m"
        }
    }


@motion_agent.tool_plain
def get_motion_presets() -> Dict[str, Any]:
    """Get recommended settings for different motion types."""
    return {
        "clinical_exercise": {
            "noise_level": 0.003,
            "smoothness": 0.85,
            "keyframes": "3-5 evenly spaced",
            "description": "Controlled therapeutic movements"
        },
        "casual_gesture": {
            "noise_level": 0.005,
            "smoothness": 0.75,
            "keyframes": "2-4 with variable timing",
            "description": "Natural everyday movements"
        },
        "slow_stretch": {
            "noise_level": 0.002,
            "smoothness": 0.90,
            "keyframes": "4-6 closely spaced",
            "description": "Slow, deliberate stretching"
        }
    }


# ============================================================================
# Motion Generation Functions
# ============================================================================


def generate_motion_from_plan(
    plan: MotionPlan,
    deps: MotionDependencies = None,
) -> np.ndarray:
    """Convert a MotionPlan to a motion array with proper biomechanics."""
    if deps is None:
        deps = MotionDependencies()

    neutral = deps.neutral_pose
    keyframes = []

    for kf_spec in plan.keyframes:
        pose = neutral.copy()

        # Apply arm poses using proper rotation
        if kf_spec.right_arm is not None:
            arm = kf_spec.right_arm
            shoulder_pos = neutral.get_joint("right_shoulder")
            _, elbow_pos, wrist_pos = compute_arm_positions_from_angles(
                shoulder_pos,
                arm.shoulder_abduction_deg,
                arm.shoulder_flexion_deg,
                arm.elbow_flexion_deg,
                side="right"
            )
            pose.set_joint("right_elbow", elbow_pos)
            pose.set_joint("right_wrist", wrist_pos)

        if kf_spec.left_arm is not None:
            arm = kf_spec.left_arm
            shoulder_pos = neutral.get_joint("left_shoulder")
            _, elbow_pos, wrist_pos = compute_arm_positions_from_angles(
                shoulder_pos,
                arm.shoulder_abduction_deg,
                arm.shoulder_flexion_deg,
                arm.elbow_flexion_deg,
                side="left"
            )
            pose.set_joint("left_elbow", elbow_pos)
            pose.set_joint("left_wrist", wrist_pos)

        # Apply raw movements if any
        if kf_spec.raw_movements:
            for joint_name, delta in kf_spec.raw_movements.items():
                if joint_name in JOINT_NAMES:
                    current = pose.get_joint(joint_name)
                    pose.set_joint(joint_name, current + np.array(delta))

        keyframes.append((kf_spec.time, pose))

    # Ensure start keyframe
    if not keyframes or keyframes[0][0] > 0:
        keyframes.insert(0, (0.0, neutral.copy()))

    # Create base motion
    motion = create_motion_sequence(
        keyframes, fps=deps.fps, total_duration=plan.duration
    )

    # Add human-like qualities
    motion = add_human_noise(
        motion,
        noise_level=plan.noise_level,
        smoothness=plan.smoothness,
        fps=deps.fps
    )

    # Add breathing
    motion = add_breathing_motion(motion, amplitude=0.003, fps=deps.fps)

    return motion


async def create_motion(
    description: str,
    model: str = None,
    deps: MotionDependencies = None,
) -> Tuple[np.ndarray, MotionPlan]:
    """Create a motion from a natural language description."""
    if deps is None:
        deps = MotionDependencies()

    agent = motion_agent
    if model:
        agent = agent.override(model=model)

    result = await agent.run(description, deps=deps)
    plan = result.output
    motion = generate_motion_from_plan(plan, deps)

    return motion, plan


def create_motion_sync(
    description: str,
    model: str = None,
    deps: MotionDependencies = None,
) -> Tuple[np.ndarray, MotionPlan]:
    """Synchronous version of create_motion."""
    if deps is None:
        deps = MotionDependencies()

    agent = motion_agent
    if model:
        agent = agent.override(model=model)

    result = agent.run_sync(description, deps=deps)
    plan = result.output
    motion = generate_motion_from_plan(plan, deps)

    return motion, plan
