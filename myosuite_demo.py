#!/usr/bin/env python
"""
MyoSuite Demo - LLM Agent Controlling Musculoskeletal Hand

This demo shows how to use an LLM agent to control a simulated
hand with realistic muscle-tendon dynamics.

Usage:
    python myosuite_demo.py
    python myosuite_demo.py --task "make a fist"
    python myosuite_demo.py --task "point with index finger" --visualize
    python myosuite_demo.py --env elbow --task "flex the elbow"
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="MyoSuite LLM Agent Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--task",
        type=str,
        default="flex the index finger",
        help="Task description for the agent"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="hand_pose",
        help="Environment: hand_pose, elbow, finger_pose, etc."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Simulation duration in seconds"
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

    args = parser.parse_args()

    # Import here to avoid issues if myosuite not installed
    try:
        from models.myosuite import (
            LLMController, MyoSuiteWrapper, list_available_envs
        )
    except ImportError as e:
        print(f"Error importing MyoSuite: {e}")
        print("Install with: pip install myosuite")
        sys.exit(1)

    print("=" * 60)
    print("MyoSuite LLM Agent Demo")
    print("=" * 60)
    print(f"Environment: {args.env}")
    print(f"Task: {args.task}")
    print(f"Duration: {args.duration}s")
    print(f"Visualize: {args.visualize}")
    print("=" * 60)

    # Show available environments
    print("\nAvailable environments:")
    for name, env_id in list_available_envs().items():
        print(f"  {name}: {env_id}")
    print()

    # Create wrapper
    print(f"Creating environment: {args.env}...")
    wrapper = MyoSuiteWrapper(env_name=args.env, visualize=args.visualize)

    # Initialize and get info
    obs, info = wrapper.reset(seed=42)
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {wrapper.action_space}")

    # Get skeleton info
    points = wrapper.get_skeleton_points()
    print(f"\nSkeleton bodies ({len(points)}):")
    for name in sorted(points.keys())[:10]:
        print(f"  {name}: {points[name]}")
    if len(points) > 10:
        print(f"  ... and {len(points) - 10} more")

    # Get muscle info
    muscles = wrapper.get_muscle_activations()
    print(f"\nMuscles ({len(muscles)}):")
    for name in sorted(muscles.keys())[:10]:
        print(f"  {name}")
    if len(muscles) > 10:
        print(f"  ... and {len(muscles) - 10} more")

    # Create LLM controller
    print(f"\nCreating LLM controller...")
    controller = LLMController(wrapper.env, model=args.model)

    # Set task (this calls the LLM to generate a plan)
    print(f"\nGenerating movement plan for: '{args.task}'")
    controller.set_task(args.task)

    # Show the plan
    if controller.current_plan:
        print(f"\nMovement Plan:")
        for i, phase in enumerate(controller.current_plan.movements):
            print(f"\n  Phase {i + 1}: {phase.description}")
            print(f"    Duration: {phase.hold_duration}s")
            print(f"    Reasoning: {phase.reasoning}")
            print(f"    Muscles:")
            for cmd in phase.muscle_commands[:5]:
                print(f"      {cmd.muscle_name}: {cmd.activation:.2f}")
            if len(phase.muscle_commands) > 5:
                print(f"      ... and {len(phase.muscle_commands) - 5} more")

    # Run simulation
    print(f"\nRunning simulation for {args.duration}s...")

    fps = 20
    sim_dt = wrapper.env.unwrapped.sim.model.opt.timestep
    frame_skip = wrapper.env.unwrapped.frame_skip if hasattr(
        wrapper.env.unwrapped, 'frame_skip'
    ) else 1
    env_dt = sim_dt * frame_skip

    total_steps = int(args.duration / env_dt)
    record_interval = max(1, int(1.0 / (fps * env_dt)))

    obs, _ = wrapper.reset(seed=42)
    recorded_motion = []
    rewards = []

    for step in range(total_steps):
        # Get action from LLM controller
        action = controller.get_action(obs)

        # Step simulation
        obs, reward, terminated, truncated, info = wrapper.step(action)
        rewards.append(reward)

        # Record skeleton points
        if step % record_interval == 0:
            points = wrapper.get_skeleton_points()
            point_array = np.array([points[k] for k in sorted(points.keys())])
            recorded_motion.append(point_array)

        if terminated or truncated:
            print(f"  Episode ended at step {step}")
            break

    # Convert to array
    motion = np.array(recorded_motion)
    print(f"\nRecorded motion shape: {motion.shape}")
    print(f"  Frames: {motion.shape[0]}")
    print(f"  Bodies: {motion.shape[1]}")
    print(f"  Coords: {motion.shape[2]}")
    print(f"Average reward: {np.mean(rewards):.4f}")

    # Save if requested
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, motion)
        print(f"\nSaved motion to: {save_path}")

        # Also save metadata
        meta_path = save_path.with_suffix('.txt')
        with open(meta_path, 'w') as f:
            f.write(f"Task: {args.task}\n")
            f.write(f"Environment: {args.env}\n")
            f.write(f"Duration: {args.duration}s\n")
            f.write(f"FPS: {fps}\n")
            f.write(f"Shape: {motion.shape}\n")
            f.write(f"\nBody names:\n")
            for name in sorted(points.keys()):
                f.write(f"  {name}\n")
        print(f"Saved metadata to: {meta_path}")

    # Cleanup
    wrapper.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
