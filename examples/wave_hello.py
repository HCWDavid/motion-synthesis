"""
Example: Wave Hello Motion

This script demonstrates the CORRECT way to generate a "wave hello" motion.
Use this as a reference for LLM-generated motions.

Key joints for waving:
- elv_angle_r: Controls the plane of arm elevation (0=side, 90=forward)
- shoulder_elv_r: Raises the arm (0=down, 180=overhead)
- elbow_flex_r: Bends the elbow (0=straight, 150=fully bent)
- shoulder1_r2_r: Swings the forearm left/right (this creates the wave!)
- pro_sup: Rotates forearm to turn palm outward

Wave mechanics:
1. Raise arm forward ~45° with elbow bent so forearm points UP
2. Turn palm outward (pro_sup = 60°)
3. Swing forearm left/right using shoulder1_r2_r (-135° to -45°)
   - Center at -90° (forearm vertical)
   - Swing ±45° to each side
"""

import os
# Add parent to path for imports
import sys
from pathlib import Path

import imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.myo_agent.myoskeleton import MyoSkeletonWrapper


def generate_wave_motion(
    wrapper: MyoSkeletonWrapper,
    num_cycles: int = 3,
    fps: int = 20,
) -> list:
    """
    Generate a wave hello motion.
    
    Args:
        wrapper: MyoSkeletonWrapper instance
        num_cycles: Number of wave cycles
        fps: Frames per second
        
    Returns:
        List of rendered frames
    """
    frames = []

    # Wave parameters (THESE ARE THE CORRECT VALUES!)
    WAVE_MIN = -135  # shoulder1_r2_r min (forearm tilted inward)
    WAVE_MAX = -45  # shoulder1_r2_r max (forearm tilted outward)
    WAVE_CENTER = -90  # vertical forearm position
    PALM_OUT = 60  # pro_sup to turn palm outward

    # Arm position parameters
    ARM_FORWARD = 45  # elv_angle_r: how far forward the arm plane is
    ARM_RAISED = 70  # shoulder_elv_r: how high the arm is raised
    ELBOW_BENT = 110  # elbow_flex_r: elbow bend angle

    # Phase 1: Raise arm to wave position
    transition_frames = 15
    for i in range(transition_frames):
        t = i / transition_frames
        wrapper.set_joint_angles(
            {
                'elv_angle_r': np.radians(ARM_FORWARD * t),
                'shoulder_elv_r': np.radians(ARM_RAISED * t),
                'elbow_flex_r': np.radians(ELBOW_BENT * t),
                'shoulder1_r2_r': np.radians(WAVE_CENTER * t),
                'pro_sup': np.radians(PALM_OUT * t),
            }
        )
        wrapper.step()
        frames.append(wrapper.render())

    # Base pose for waving
    base_pose = {
        'elv_angle_r': np.radians(ARM_FORWARD),
        'shoulder_elv_r': np.radians(ARM_RAISED),
        'elbow_flex_r': np.radians(ELBOW_BENT),
        'pro_sup': np.radians(PALM_OUT),
    }

    # Phase 2: Wave cycles
    frames_per_swing = 12
    for cycle in range(num_cycles):
        # Swing one direction
        for angle in np.linspace(WAVE_MIN, WAVE_MAX, frames_per_swing):
            wrapper.set_joint_angles(
                {
                    **base_pose, 'shoulder1_r2_r': np.radians(angle)
                }
            )
            wrapper.step()
            frames.append(wrapper.render())
        # Swing back
        for angle in np.linspace(WAVE_MAX, WAVE_MIN, frames_per_swing):
            wrapper.set_joint_angles(
                {
                    **base_pose, 'shoulder1_r2_r': np.radians(angle)
                }
            )
            wrapper.step()
            frames.append(wrapper.render())

    # Phase 3: Return to neutral
    for i in range(transition_frames):
        t = 1 - i / transition_frames
        wrapper.set_joint_angles(
            {
                'elv_angle_r': np.radians(ARM_FORWARD * t),
                'shoulder_elv_r': np.radians(ARM_RAISED * t),
                'elbow_flex_r': np.radians(ELBOW_BENT * t),
                'shoulder1_r2_r': np.radians(WAVE_CENTER * t),
                'pro_sup': np.radians(PALM_OUT * t),
            }
        )
        wrapper.step()
        frames.append(wrapper.render())

    return frames


def main():
    """Generate and save the wave motion."""
    print("Generating wave hello motion...")

    wrapper = MyoSkeletonWrapper()
    frames = generate_wave_motion(wrapper, num_cycles=3)

    # Save video
    output_dir = Path(__file__).parent.parent / 'output'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'example_wave_hello.mp4'

    imageio.mimsave(str(output_path), frames, fps=20)
    print(f"Saved {len(frames)} frames to {output_path}")

    # Print the key parameters for LLM reference
    print("\n" + "=" * 60)
    print("WAVE HELLO - Key Joint Parameters")
    print("=" * 60)
    print(
        """
Base pose (arm raised, ready to wave):
  - elv_angle_r: 45°     (arm plane tilted forward)
  - shoulder_elv_r: 70°  (arm raised)
  - elbow_flex_r: 110°   (elbow bent, forearm pointing up)
  - pro_sup: 60°         (palm facing outward)
  - shoulder1_r2_r: -90° (forearm vertical)

Wave motion (swing forearm left/right):
  - shoulder1_r2_r: oscillate between -135° and -45°
  - Keep all other joints fixed during the wave
"""
    )


if __name__ == "__main__":
    main()
