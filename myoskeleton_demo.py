#!/usr/bin/env python
"""
MyoSkeleton Demo - Full Body Motion Synthesis with LLM Agent

This demo shows how to use an LLM agent to generate full-body
motion on the MyoSkeleton model (80 bodies, 152 joints).

Usage:
    python myoskeleton_demo.py
    python myoskeleton_demo.py --task "wave hello"
    python myoskeleton_demo.py --task "do a squat" --visualize
    python myoskeleton_demo.py --task "walk forward" --save output/walking.npy
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="MyoSkeleton Full Body Motion Synthesis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        default="wave hello with right hand",
        help="Motion description for the agent"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Maximum motion duration in seconds"
    )
    parser.add_argument(
        "--fps", type=float, default=30.0, help="Frames per second"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show visualization (requires display)"
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save motion to this path (.npy)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model (default: openai:gpt-4o)"
    )
    parser.add_argument(
        "--no-llm", action="store_true", help="Use fallback mode without LLM"
    )

    args = parser.parse_args()

    # Import here to check dependencies
    try:
        from models.myoskeleton import (
            MyoSkeletonWrapper, SkeletonLLMController
        )
    except ImportError as e:
        print(f"Error importing: {e}")
        print("\nMake sure you have:")
        print(
            "  1. Cloned myo_model: git clone https://github.com/myolab/myo_model.git external/myo_model"
        )
        print("  2. Installed mujoco: pip install mujoco")
        sys.exit(1)

    print("=" * 60)
    print("MyoSkeleton Full Body Motion Synthesis")
    print("=" * 60)
    print(f"Task: {args.task}")
    print(f"Duration: {args.duration}s")
    print(f"FPS: {args.fps}")
    print(f"Visualize: {args.visualize}")
    print("=" * 60)

    # Create wrapper
    print("\nLoading MyoSkeleton model...")
    try:
        wrapper = MyoSkeletonWrapper(visualize=args.visualize)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"  Bodies: {wrapper.n_bodies}")
    print(f"  Joints: {wrapper.n_joints}")
    print(f"  DOF: {wrapper.n_dof}")

    # Show available simplified joints
    print(f"\nSimplified joint names for control:")
    for name in sorted(wrapper.get_simplified_joint_names()):
        print(f"  {name}")

    # Create controller
    print(f"\nCreating LLM controller...")
    model = None if args.no_llm else args.model
    controller = SkeletonLLMController(wrapper, model=model, fps=args.fps)

    # Generate motion
    print(f"\nGenerating motion for: '{args.task}'")
    plan = controller.generate_motion(args.task)

    print(f"\n=== Motion Plan ===")
    print(f"Description: {plan.motion_description}")
    print(f"Reasoning: {plan.reasoning}")
    print(f"Keyframes: {len(plan.keyframes)}")

    for i, kf in enumerate(plan.keyframes):
        print(f"\n  Keyframe {i + 1}: {kf.description}")
        print(f"    Duration: {kf.hold_duration}s")
        for cmd in kf.joint_commands[:5]:
            print(f"    {cmd.joint_name}: {cmd.angle_degrees}°")
        if len(kf.joint_commands) > 5:
            print(f"    ... and {len(kf.joint_commands) - 5} more joints")

    print(f"\nTotal frames: {controller.n_frames}")
    print(f"Duration: {controller.n_frames / args.fps:.2f}s")

    # Run motion
    print(f"\nRunning motion...")

    recorded_positions = []
    frame_count = 0

    controller.reset()

    while controller.step():
        # Record body positions
        positions = wrapper.get_body_positions()
        pos_array = np.array(
            [positions[name] for name in sorted(positions.keys())]
        )
        recorded_positions.append(pos_array)

        # Update visualization
        if args.visualize:
            wrapper.step(dt=1.0 / args.fps)
            import time
            time.sleep(1.0 / args.fps)

        frame_count += 1

        # Progress
        if frame_count % 30 == 0:
            print(
                f"  Frame {frame_count}/{controller.n_frames} ({controller.progress*100:.0f}%)"
            )

    print(f"\nMotion complete!")
    print(f"  Frames recorded: {len(recorded_positions)}")

    # Convert to numpy array
    motion = np.array(recorded_positions)
    print(f"  Motion shape: {motion.shape}")
    print(f"    - Frames: {motion.shape[0]}")
    print(f"    - Bodies: {motion.shape[1]}")
    print(f"    - Coords (XYZ): {motion.shape[2]}")

    # Save if requested
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, motion)
        print(f"\nSaved motion to: {save_path}")

        # Save metadata
        meta_path = save_path.with_suffix('.txt')
        with open(meta_path, 'w') as f:
            f.write(f"Task: {args.task}\n")
            f.write(f"Model: MyoSkeleton (80 bodies, 152 joints)\n")
            f.write(f"FPS: {args.fps}\n")
            f.write(f"Frames: {motion.shape[0]}\n")
            f.write(f"Duration: {motion.shape[0] / args.fps:.2f}s\n")
            f.write(f"\nMotion Plan:\n")
            f.write(f"  {plan.motion_description}\n")
            f.write(f"  Reasoning: {plan.reasoning}\n")
            f.write(f"\nBody names:\n")
            for name in sorted(wrapper.body_names):
                f.write(f"  {name}\n")
        print(f"Saved metadata to: {meta_path}")

    # Cleanup
    wrapper.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
