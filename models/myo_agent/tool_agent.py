"""
MyoSkeleton Tool-Based LLM Agent

This agent uses Pydantic AI with tools to control the MyoSkeleton.
The LLM generates motion data (joint angle keyframes), then we render afterwards.

Flow:
1. LLM calls tools to build a sequence of keyframes
2. Each keyframe = {joint_name: angle_degrees}
3. After LLM finishes, we interpolate and render the motion
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Check for pydantic-ai
try:
    from pydantic import BaseModel
    from pydantic_ai import Agent, RunContext
    PYDANTIC_AI_AVAILABLE = True
except ImportError:
    PYDANTIC_AI_AVAILABLE = False
    BaseModel = object  # type: ignore
    print("Warning: pydantic-ai not available")

# ============================================================================
# Data structures for motion
# ============================================================================


@dataclass
class Keyframe:
    """A single pose keyframe."""
    joints: Dict[str, float]  # joint_name -> angle in degrees
    duration: float = 0.5  # seconds to reach this pose


@dataclass
class MotionSequence:
    """A sequence of keyframes that define a motion."""
    keyframes: List[Keyframe] = field(default_factory=list)
    fps: float = 30.0

    def add_pose(self, joints: Dict[str, float], duration: float = 0.5):
        """Add a pose to the sequence."""
        self.keyframes.append(
            Keyframe(joints=joints.copy(), duration=duration)
        )

    def get_total_frames(self) -> int:
        """Get total number of frames in the motion."""
        return sum(
            max(1, int(kf.duration * self.fps)) for kf in self.keyframes
        )


# ============================================================================
# Agent Dependencies (no rendering, just data)
# ============================================================================


@dataclass
class MyoAgentDeps:
    """Dependencies passed to the agent tools."""
    motion: MotionSequence = field(default_factory=MotionSequence)
    current_pose: Dict[str, float] = field(default_factory=dict)  # degrees


# ============================================================================
# System Prompt
# ============================================================================

SYSTEM_PROMPT = """You are a biomechanics expert creating motion sequences for a human skeleton.

You have tools to build a sequence of keyframe poses. The skeleton will smoothly interpolate between poses.

## AVAILABLE TOOLS:
- set_pose(joints, duration): Add a keyframe. joints is a dict like {"joint_name": angle}
- get_current_pose(): See current joint angles
- list_joints(): See available joints

## KEY JOINTS (angles in degrees):

### Right Arm:
- elv_angle_r: Elevation plane (0=side, 90=forward) - WHERE arm moves
- shoulder_elv_r: Shoulder elevation (0=down, 90=horizontal, 180=overhead)
- shoulder1_r2_r: Forearm swing when elbow bent (-90=vertical, ±45 for wave)
- elbow_flex_r: Elbow bend (0=straight, 90=right angle, 150=max)
- pro_sup: Forearm rotation (60=palm out for wave)

### Left Arm:
- elv_angle_l, shoulder_elv_l, shoulder1_r2_l, elbow_flex_l, pro_sup_l

### Legs:
- hip_flexion_r/l: Hip flex (0=standing, 90=sitting)
- knee_angle_r/l: Knee bend (0=straight)

### Neck:
- c4_c3_FE: Nod (positive=down, negative=up)
- c4_c3_AR: Turn head (positive=right)

## MOTION EXAMPLES:

### Raise left arm sideways to 90°:
set_pose(joints={"elv_angle_l": 0, "shoulder_elv_l": 90}, duration=0.5)

### Wave hello (right arm):
1. Setup: set_pose(joints={"elv_angle_r": 45, "shoulder_elv_r": 70, "elbow_flex_r": 110, "pro_sup": 60, "shoulder1_r2_r": -90}, duration=0.3)
2. Wave right: set_pose(joints={"shoulder1_r2_r": -45}, duration=0.25)
3. Wave left: set_pose(joints={"shoulder1_r2_r": -135}, duration=0.25)
4. Repeat wave 2-3 times

### Nod yes:
1. set_pose(joints={"c4_c3_FE": 15}, duration=0.3)  # Down
2. set_pose(joints={"c4_c3_FE": -10}, duration=0.3)  # Up
3. Repeat

## WORKFLOW:
1. Understand the motion
2. Build sequence of poses with set_pose()
3. Return summary of what you created

Keep motions natural - don't exceed joint limits!
"""

# ============================================================================
# Result Model
# ============================================================================

if PYDANTIC_AI_AVAILABLE:

    class MotionResult(BaseModel):
        """Result returned by the agent."""
        success: bool
        description: str
        num_keyframes: int
        joints_used: List[str]
else:

    @dataclass
    class MotionResult:  # type: ignore
        success: bool
        description: str
        num_keyframes: int
        joints_used: List[str]


# ============================================================================
# Create the Agent with Tools
# ============================================================================

if PYDANTIC_AI_AVAILABLE:

    myo_agent = Agent(
        "openai:gpt-4o",
        deps_type=MyoAgentDeps,
        output_type=MotionResult,
        system_prompt=SYSTEM_PROMPT,
    )

    @myo_agent.tool
    def set_pose(
        ctx: RunContext[MyoAgentDeps],
        joints: Dict[str, float],
        duration: float = 0.5
    ) -> str:
        """
        Add a pose keyframe to the motion sequence.

        Args:
            joints: Dict of joint_name -> angle_degrees
            duration: Seconds to reach this pose from previous
        """
        # Merge with current pose (only update specified joints)
        new_pose = ctx.deps.current_pose.copy()
        new_pose.update(joints)

        # Add to motion sequence
        ctx.deps.motion.add_pose(new_pose, duration)

        # Update current pose
        ctx.deps.current_pose.update(joints)

        joints_str = ", ".join(f"{k}={v}°" for k, v in joints.items())
        return f"Added keyframe: [{joints_str}] over {duration}s"

    @myo_agent.tool
    def get_current_pose(ctx: RunContext[MyoAgentDeps]) -> str:
        """Get the current pose (joint angles in degrees)."""
        if not ctx.deps.current_pose:
            return "All joints at default (0°)"
        pose_str = ", ".join(
            f"{k}={v}°" for k, v in ctx.deps.current_pose.items()
        )
        return f"Current pose: {pose_str}"

    @myo_agent.tool
    def list_joints(ctx: RunContext[MyoAgentDeps]) -> str:
        """List commonly used joints."""
        return """
Right Arm: elv_angle_r, shoulder_elv_r, shoulder1_r2_r, elbow_flex_r, pro_sup
Left Arm: elv_angle_l, shoulder_elv_l, shoulder1_r2_l, elbow_flex_l, pro_sup_l
Legs: hip_flexion_r/l, knee_angle_r/l
Neck: c4_c3_FE (nod), c4_c3_AR (turn)
""".strip()

    @myo_agent.tool
    def reset_pose(ctx: RunContext[MyoAgentDeps]) -> str:
        """Reset to neutral standing pose."""
        ctx.deps.current_pose.clear()
        ctx.deps.motion.add_pose({}, duration=0.3)
        return "Reset to neutral pose"


# ============================================================================
# Main Controller Class
# ============================================================================


class MyoToolAgent:
    """
    Tool-based LLM agent for MyoSkeleton motion generation.

    The LLM builds a motion sequence (keyframes), then we render it afterwards.
    This separates motion planning from visualization.
    """

    def __init__(self, model: str = "openai:gpt-4o"):
        """
        Initialize the agent.

        Args:
            model: LLM model to use
        """
        self.model = model
        self.deps = MyoAgentDeps()
        self.motion: Optional[MotionSequence] = None

        if not PYDANTIC_AI_AVAILABLE:
            raise RuntimeError("pydantic-ai is required for MyoToolAgent")

    def generate_motion(self, task: str) -> MotionResult:
        """
        Generate motion data for a task (no rendering yet).

        Args:
            task: Natural language description of the motion

        Returns:
            MotionResult with keyframe count
        """
        # Reset
        self.deps = MyoAgentDeps()

        # Run the agent
        prompt = f"""Create a motion sequence for: "{task}"

Use set_pose() to build keyframes. Each call adds a pose the skeleton will move to.
For oscillating motions (wave, nod), add multiple keyframes.

Explain your biomechanical reasoning, then create the motion."""

        result = myo_agent.run_sync(prompt, deps=self.deps)

        # Store the motion
        self.motion = self.deps.motion

        return result.output

    def render_motion(self, wrapper: Any, fps: int = 30) -> List[np.ndarray]:
        """
        Render the generated motion using a wrapper.

        Args:
            wrapper: MyoSkeletonWrapper instance
            fps: Frames per second

        Returns:
            List of rendered frames
        """
        if self.motion is None or not self.motion.keyframes:
            return []

        frames = []
        current_pose: Dict[str, float] = {}  # radians

        for keyframe in self.motion.keyframes:
            # Target pose in radians
            target_pose = {
                k: np.radians(v)
                for k, v in keyframe.joints.items()
            }

            # Number of frames for interpolation
            n_frames = max(1, int(keyframe.duration * fps))

            # Interpolate
            for i in range(n_frames):
                t = i / max(1, n_frames - 1) if n_frames > 1 else 1.0
                t = t * t * (3 - 2 * t)  # Smoothstep

                # Interpolate each joint
                frame_pose = {}
                all_joints = set(current_pose.keys()) | set(target_pose.keys())
                for joint in all_joints:
                    start = current_pose.get(joint, 0.0)
                    end = target_pose.get(joint, start)
                    frame_pose[joint] = start + t * (end - start)

                # Apply and render
                wrapper.set_joint_angles(frame_pose)
                wrapper.step()
                frame = wrapper.render()
                if frame is not None:
                    frames.append(frame)

            # Update current pose
            current_pose.update(target_pose)

        return frames

    def save_video(
        self, frames: List[np.ndarray], path: str, fps: int = 30
    ) -> None:
        """Save frames as video."""
        import imageio
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        imageio.mimsave(path, frames, fps=fps)
        print(f"Saved {len(frames)} frames to {path}")


# ============================================================================
# Convenience function
# ============================================================================


def run_motion(
    task: str,
    output_path: Optional[str] = None,
    visualize: bool = False
) -> MotionResult:
    """
    Generate motion and optionally render/save video.

    Args:
        task: Motion description
        output_path: Where to save video (default: output/<task>.mp4)
        visualize: Whether to render and save video

    Returns:
        MotionResult
    """
    # Generate motion data (no rendering)
    agent = MyoToolAgent()
    print(f"Generating motion: {task}")
    result = agent.generate_motion(task)

    print(f"\nResult: {result.description}")
    print(f"Keyframes: {result.num_keyframes}")
    print(f"Joints: {result.joints_used}")

    # Print the keyframes
    if agent.motion:
        print(f"\nMotion sequence ({len(agent.motion.keyframes)} keyframes):")
        for i, kf in enumerate(agent.motion.keyframes):
            joints_str = ", ".join(
                f"{k}={v:.0f}°" for k, v in kf.joints.items()
            )
            print(f"  {i+1}. [{joints_str}] over {kf.duration}s")

    # Optionally render
    if visualize:
        from .myoskeleton import MyoSkeletonWrapper

        print("\nRendering...")
        wrapper = MyoSkeletonWrapper()
        frames = agent.render_motion(wrapper)
        wrapper.close()

        if output_path is None:
            safe_name = task.lower().replace(" ", "_")[:30]
            output_path = f"output/{safe_name}.mp4"

        agent.save_video(frames, output_path)

    return result
