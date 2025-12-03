#!/usr/bin/env python
"""
CLI for running the Motion Control Agent.

Example usage:
    python agent_cli.py "right shoulder abduction to 90 degrees"
    python agent_cli.py "slowly raise both arms above head" --duration 4
    python agent_cli.py "right arm shoulder abduction" --visualize --save
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Import visualization from main.py
from main import create_visualization
# Import from new models structure
from models.agent import MotionDependencies, create_motion_sync


def main():
    parser = argparse.ArgumentParser(
        description="Generate human motion using LLM agent control",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python agent_cli.py "right shoulder abduction"
  python agent_cli.py "raise left arm to side" --duration 3
  python agent_cli.py "both arms up then down" --visualize --model anthropic:claude-3-5-sonnet-20241022
        """,
    )
    parser.add_argument(
        "description",
        type=str,
        help="Natural language description of the motion to generate",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Target duration in seconds (default: 3.0)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Frames per second (default: 20)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=
        "Override model (e.g., 'openai:gpt-4o', 'anthropic:claude-3-5-sonnet-20241022')",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show visualization after generation",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save motion and visualization to results/",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename (without extension)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed motion plan",
    )

    args = parser.parse_args()

    # Setup dependencies
    deps = MotionDependencies(fps=args.fps)

    print(f"Generating motion: '{args.description}'")
    print(f"  Duration: {args.duration}s, FPS: {args.fps}")
    if args.model:
        print(f"  Model: {args.model}")

    try:
        # Run the agent
        motion, plan = create_motion_sync(
            args.description,
            model=args.model,
            deps=deps,
        )
    except Exception as e:
        print(f"\nError generating motion: {e}")
        print("\nMake sure you have set your API key:")
        print("  export OPENAI_API_KEY=your-key")
        print("  export ANTHROPIC_API_KEY=your-key")
        sys.exit(1)

    print(f"\n✓ Generated motion: {motion.shape[0]} frames")
    print(f"  Name: {plan.name}")
    print(f"  Description: {plan.description}")

    if args.verbose:
        print(f"\n  Reasoning: {plan.reasoning}")
        print(
            f"  Noise level: {plan.noise_level}m, Smoothness: {plan.smoothness}"
        )
        print(f"\n  Keyframes ({len(plan.keyframes)}):")
        for kf in plan.keyframes:
            print(f"    t={kf.time:.1f}s: {kf.description}")
            if kf.right_arm:
                arm = kf.right_arm
                print(
                    f"      right_arm: abd={arm.shoulder_abduction_deg}°, flex={arm.shoulder_flexion_deg}°, elbow={arm.elbow_flexion_deg}°"
                )
            if kf.left_arm:
                arm = kf.left_arm
                print(
                    f"      left_arm: abd={arm.shoulder_abduction_deg}°, flex={arm.shoulder_flexion_deg}°, elbow={arm.elbow_flexion_deg}°"
                )
            if kf.raw_movements:
                for joint, delta in kf.raw_movements.items():
                    print(
                        f"      {joint}: Δ({delta[0]:.3f}, {delta[1]:.3f}, {delta[2]:.3f})"
                    )

    # Generate output name
    if args.output:
        output_name = args.output
    else:
        # Clean description for filename
        clean_desc = args.description.lower()
        clean_desc = "".join(
            c if c.isalnum() or c == " " else "" for c in clean_desc
        )
        clean_desc = "_".join(clean_desc.split()[:5])
        output_name = f"agent_{clean_desc}"

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    if args.save:
        # Save motion
        motion_path = results_dir / f"{output_name}.npy"
        np.save(motion_path, motion)
        print(f"\n  Saved motion: {motion_path}")

        # Save plan as text
        plan_path = results_dir / f"{output_name}_plan.txt"
        with open(plan_path, "w") as f:
            f.write(f"Motion: {plan.name}\n")
            f.write(f"Description: {plan.description}\n")
            f.write(f"Duration: {plan.duration}s\n")
            f.write(f"Noise Level: {plan.noise_level}m\n")
            f.write(f"Smoothness: {plan.smoothness}\n")
            f.write(f"\nReasoning:\n{plan.reasoning}\n")
            f.write("\nKeyframes:\n")
            for kf in plan.keyframes:
                f.write(f"\n  t={kf.time:.2f}s: {kf.description}\n")
                if kf.right_arm:
                    arm = kf.right_arm
                    f.write(
                        f"    right_arm: abd={arm.shoulder_abduction_deg}°, flex={arm.shoulder_flexion_deg}°, elbow={arm.elbow_flexion_deg}°\n"
                    )
                if kf.left_arm:
                    arm = kf.left_arm
                    f.write(
                        f"    left_arm: abd={arm.shoulder_abduction_deg}°, flex={arm.shoulder_flexion_deg}°, elbow={arm.elbow_flexion_deg}°\n"
                    )
                if kf.raw_movements:
                    for joint, delta in kf.raw_movements.items():
                        f.write(
                            f"    {joint}: Δ({delta[0]:.3f}, {delta[1]:.3f}, {delta[2]:.3f})\n"
                        )
        print(f"  Saved plan: {plan_path}")

    if args.visualize or args.save:
        print("\nCreating visualization...")
        gif_path = results_dir / f"{output_name}.gif"

        # Create motion_data dict for create_visualization
        motion_data = {
            "joint_positions": motion,
            "fps": args.fps,
            "duration": motion.shape[0] / args.fps,
            "prompt": args.description,
            "model": "agent",
        }

        create_visualization(
            motion_data=motion_data,
            imu_data=None,
            output_path=gif_path,
            views=["front", "side", "top"],
            gif_fps=10,
            quiet=True,
        )
        print(f"  Saved: {gif_path}")

        if args.visualize:
            # Show the gif
            os.system(
                f"open {gif_path}" if sys.platform ==
                "darwin" else f"xdg-open {gif_path}"
            )


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
