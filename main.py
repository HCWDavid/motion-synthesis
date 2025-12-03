#!/usr/bin/env python
"""
Motion Synthesis Pipeline - Main Entry Point

Generate motion from text prompts using MDM or DiP models,
simulate IMU data, and create visualizations.

Examples:
    # Generate with MDM (default)
    python main.py --prompt "a person walks forward"

    # Generate with DiP
    python main.py --prompt "a person runs and jumps" --model dip

    # Generate with both models and compare
    python main.py --prompt "a person waves hello" --model both --compare

    # Full pipeline with IMU simulation and visualization
    python main.py --prompt "a person dances" --model mdm --imu wrist --visualize

    # Custom duration and seed
    python main.py --prompt "a person sits down" --duration 4.0 --seed 123

    # Save to custom output directory
    python main.py --prompt "a person kicks" --output ./my_results
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Motion Synthesis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Required
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        required=True,
        help="Text prompt describing the motion to generate"
    )

    # Model selection
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="mdm",
        choices=["mdm", "dip", "agent", "both", "all"],
        help=
        "Model to use: mdm, dip, agent, both (mdm+dip), or all (default: mdm)"
    )

    # Generation parameters
    parser.add_argument(
        "--duration",
        "-d",
        type=float,
        default=6.0,
        help="Motion duration in seconds (default: 6.0, max ~9.8)"
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=None,
        help="Classifier-free guidance scale (default: 2.5 for MDM, 7.5 for DiP)"
    )

    # IMU simulation
    parser.add_argument(
        "--imu",
        type=str,
        nargs="*",
        default=None,
        help="Joint names for IMU simulation (e.g., --imu wrist ankle). "
        "Options: wrist, ankle, pelvis, head, or joint index (0-21)"
    )

    # Visualization
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Generate visualization GIFs"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Create side-by-side comparison (requires --model both)"
    )
    parser.add_argument(
        "--views",
        type=str,
        nargs="+",
        default=["front", "side", "top"],
        choices=["front", "side", "top"],
        help="Views to include in visualization (default: front side top)"
    )

    # Output
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="./results",
        help="Output directory (default: ./results)"
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Base name for output files (default: auto-generated from prompt)"
    )

    # Misc
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="FPS for output GIFs (default: 10)"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=80,
        help="DPI for output GIFs (default: 80)"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress progress output"
    )

    return parser.parse_args()


# Joint name to index mapping
JOINT_NAME_TO_IDX = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "spine1": 3,
    "left_knee": 4,
    "right_knee": 5,
    "spine2": 6,
    "left_ankle": 7,
    "right_ankle": 8,
    "spine3": 9,
    "left_foot": 10,
    "right_foot": 11,
    "neck": 12,
    "left_collar": 13,
    "right_collar": 14,
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
    # Shortcuts
    "wrist": 20,
    "ankle": 7,
}

SMPL_SKELETON = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 4),
    (2, 5),
    (3, 6),
    (4, 7),
    (5, 8),
    (6, 9),
    (7, 10),
    (8, 11),
    (9, 12),
    (9, 13),
    (9, 14),
    (12, 15),
    (13, 16),
    (14, 17),
    (16, 18),
    (17, 19),
    (18, 20),
    (19, 21),
]


def get_joint_index(joint_spec: str) -> int:
    """Convert joint name or index string to index."""
    if joint_spec.isdigit():
        idx = int(joint_spec)
        if 0 <= idx <= 21:
            return idx
        raise ValueError(f"Joint index must be 0-21, got {idx}")

    joint_lower = joint_spec.lower().replace("-", "_").replace(" ", "_")
    if joint_lower in JOINT_NAME_TO_IDX:
        return JOINT_NAME_TO_IDX[joint_lower]

    raise ValueError(
        f"Unknown joint: {joint_spec}. Valid names: {list(JOINT_NAME_TO_IDX.keys())}"
    )


def simulate_imu(positions: np.ndarray, fps: float = 20.0) -> dict:
    """
    Simulate IMU data from joint positions.
    
    Args:
        positions: (T, 3) joint positions over time
        fps: Frames per second
        
    Returns:
        Dict with 'accelerometer' and 'gyroscope' arrays
    """
    dt = 1.0 / fps
    g = np.array([0, -9.81, 0])  # Gravity

    # Velocity and acceleration via finite differences
    velocity = np.gradient(positions, dt, axis=0)
    acceleration = np.gradient(velocity, dt, axis=0)

    # Accelerometer = acceleration - gravity (in world frame)
    accel = acceleration - g

    # Gyroscope approximation from velocity direction changes
    vel_norm = np.linalg.norm(velocity, axis=-1, keepdims=True)
    vel_norm = np.where(vel_norm < 1e-6, 1e-6, vel_norm)
    vel_dir = velocity / vel_norm
    gyro = np.gradient(vel_dir, dt, axis=0) * 10  # Scale for visibility

    return {
        "accelerometer": accel,
        "gyroscope": gyro
    }


def generate_motion(
    prompt: str,
    model: str,
    duration: float,
    seed: int,
    guidance: float,
    quiet: bool = False
) -> dict:
    """Generate motion using specified model."""
    from models.agent import AgentWrapper
    from models.dip import DiPWrapper
    from models.mdm import MDMWrapper

    if model == "mdm":
        if not quiet:
            print("Generating with MDM...")
        wrapper = MDMWrapper()
        motion = wrapper.generate(
            prompt=prompt,
            duration=duration,
            seed=seed,
            guidance_param=guidance,
        )
    elif model == "dip":
        if not quiet:
            print("Generating with DiP...")
        wrapper = DiPWrapper()
        motion = wrapper.generate(
            prompt=prompt,
            duration=duration,
            seed=seed,
            guidance_param=guidance,
        )
    elif model == "agent":
        if not quiet:
            print("Generating with Agent...")
        wrapper = AgentWrapper()
        motion = wrapper.generate(
            prompt=prompt,
            duration=duration,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown model: {model}")

    return {
        "joint_positions": motion.joint_positions,
        "fps": motion.fps,
        "duration": motion.duration,
        "prompt": prompt,
        "model": model,
        "seed": seed,
        "metadata": motion.metadata,
    }


def create_visualization(
    motion_data: dict,
    imu_data: Optional[dict],
    output_path: Path,
    views: list,
    gif_fps: int = 10,
    dpi: int = 80,
    quiet: bool = False,
):
    """Create visualization GIF with skeleton views and optional IMU plots."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    positions = motion_data["joint_positions"]
    fps = motion_data["fps"]
    model_name = motion_data["model"]
    n_frames = len(positions)
    time = np.arange(n_frames) / fps

    # Determine layout
    n_views = len(views)
    has_imu = imu_data is not None

    if has_imu:
        fig = plt.figure(figsize=(5 * n_views, 8))
        n_rows = 2
    else:
        fig = plt.figure(figsize=(5 * n_views, 5))
        n_rows = 1

    # Create skeleton view axes
    view_configs = {
        "front": (10, 0),
        "side": (10, 90),
        "top": (90, 0),
    }

    skeleton_axes = []
    for i, view in enumerate(views):
        ax = fig.add_subplot(n_rows, n_views, i + 1, projection='3d')
        skeleton_axes.append((ax, view, view_configs[view]))

    # Create IMU axes if needed
    imu_axes = []
    if has_imu:
        ax_accel = fig.add_subplot(n_rows, n_views, n_views + 1)
        ax_gyro = fig.add_subplot(n_rows, n_views, n_views + 2)
        imu_axes = [ax_accel, ax_gyro]
        if n_views > 2:
            ax_info = fig.add_subplot(n_rows, n_views, n_views + 3)
            ax_info.axis('off')
            imu_axes.append(ax_info)

    # Get bounds - use equal aspect ratio for all axes
    all_pos = positions.reshape(-1, 3)
    x_min, x_max = all_pos[:, 0].min(), all_pos[:, 0].max()
    y_min, y_max = all_pos[:, 1].min(), all_pos[:, 1].max()
    z_min, z_max = all_pos[:, 2].min(), all_pos[:, 2].max()

    # Find the maximum range and center all axes on that
    max_range = max(
        x_max - x_min, y_max - y_min, z_max - z_min, 1.0
    ) / 2.0 + 0.5
    x_center = (x_max + x_min) / 2.0
    y_center = (y_max + y_min) / 2.0
    z_center = (z_max + z_min) / 2.0

    x_min, x_max = x_center - max_range, x_center + max_range
    y_min, y_max = y_center - max_range, y_center + max_range
    z_min, z_max = z_center - max_range, z_center + max_range

    def update(frame):
        pos = positions[frame]

        # Update skeleton views
        for ax, view_name, (elev, azim) in skeleton_axes:
            ax.cla()
            ax.scatter(pos[:, 0], pos[:, 2], pos[:, 1], c='blue', s=30)
            for i, j in SMPL_SKELETON:
                ax.plot(
                    [pos[i, 0], pos[j, 0]], [pos[i, 2], pos[j, 2]],
                    [pos[i, 1], pos[j, 1]],
                    'b-',
                    linewidth=2
                )
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(z_min, z_max)
            ax.set_zlim(y_min, y_max)
            ax.set_box_aspect([1, 1, 1])  # Equal aspect ratio
            ax.set_title(f'{view_name.capitalize()} View')
            ax.view_init(elev=elev, azim=azim)

        # Update IMU plots
        if has_imu:
            ax_accel, ax_gyro = imu_axes[0], imu_axes[1]

            ax_accel.cla()
            ax_accel.plot(
                time[:frame + 1],
                imu_data["accelerometer"][:frame + 1, 0],
                'r-',
                label='X'
            )
            ax_accel.plot(
                time[:frame + 1],
                imu_data["accelerometer"][:frame + 1, 1],
                'g-',
                label='Y'
            )
            ax_accel.plot(
                time[:frame + 1],
                imu_data["accelerometer"][:frame + 1, 2],
                'b-',
                label='Z'
            )
            ax_accel.set_xlim(0, time[-1])
            ax_accel.set_ylim(-30, 30)
            ax_accel.set_title('Accelerometer')
            ax_accel.legend(loc='upper right')
            ax_accel.grid(True, alpha=0.3)

            ax_gyro.cla()
            ax_gyro.plot(
                time[:frame + 1],
                imu_data["gyroscope"][:frame + 1, 0],
                'r-',
                label='X'
            )
            ax_gyro.plot(
                time[:frame + 1],
                imu_data["gyroscope"][:frame + 1, 1],
                'g-',
                label='Y'
            )
            ax_gyro.plot(
                time[:frame + 1],
                imu_data["gyroscope"][:frame + 1, 2],
                'b-',
                label='Z'
            )
            ax_gyro.set_xlim(0, time[-1])
            ax_gyro.set_ylim(-50, 50)
            ax_gyro.set_title('Gyroscope')
            ax_gyro.legend(loc='upper right')
            ax_gyro.grid(True, alpha=0.3)

            if len(imu_axes) > 2:
                ax_info = imu_axes[2]
                ax_info.cla()
                ax_info.axis('off')
                info = f"Frame: {frame+1}/{n_frames}\nTime: {frame/fps:.2f}s"
                ax_info.text(
                    0.5, 0.5, info, ha='center', va='center', fontsize=12
                )

        fig.suptitle(
            f'{model_name.upper()}: "{motion_data["prompt"][:50]}..."',
            fontsize=11
        )
        plt.tight_layout()
        return []

    if not quiet:
        print(f"Creating visualization: {output_path}")

    frames_to_use = list(range(0, n_frames, 2))  # Sample for smaller file
    anim = FuncAnimation(fig, update, frames=frames_to_use, blit=False)
    writer = PillowWriter(fps=gif_fps)
    anim.save(output_path, writer=writer, dpi=dpi)
    plt.close()


def create_comparison(
    mdm_data: dict,
    dip_data: dict,
    mdm_imu: Optional[dict],
    dip_imu: Optional[dict],
    output_path: Path,
    gif_fps: int = 10,
    dpi: int = 80,
    quiet: bool = False,
):
    """Create side-by-side MDM vs DiP comparison GIF."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    mdm_pos = mdm_data["joint_positions"]
    dip_pos = dip_data["joint_positions"]
    fps = mdm_data["fps"]
    n_frames = min(len(mdm_pos), len(dip_pos))
    time = np.arange(n_frames) / fps

    has_imu = mdm_imu is not None and dip_imu is not None

    if has_imu:
        fig = plt.figure(figsize=(14, 8))
    else:
        fig = plt.figure(figsize=(10, 5))

    # Get global bounds
    all_pos = np.concatenate([mdm_pos.reshape(-1, 3), dip_pos.reshape(-1, 3)])
    x_min, x_max = all_pos[:, 0].min() - 0.3, all_pos[:, 0].max() + 0.3
    y_min, y_max = all_pos[:, 1].min() - 0.3, all_pos[:, 1].max() + 0.3
    z_min, z_max = all_pos[:, 2].min() - 0.3, all_pos[:, 2].max() + 0.3

    if has_imu:
        ax_mdm = fig.add_subplot(2, 3, 1, projection='3d')
        ax_dip = fig.add_subplot(2, 3, 2, projection='3d')
        ax_info = fig.add_subplot(2, 3, 3)
        ax_mdm_acc = fig.add_subplot(2, 3, 4)
        ax_dip_acc = fig.add_subplot(2, 3, 5)
        ax_gyro = fig.add_subplot(2, 3, 6)
    else:
        ax_mdm = fig.add_subplot(1, 2, 1, projection='3d')
        ax_dip = fig.add_subplot(1, 2, 2, projection='3d')

    def plot_skeleton(ax, pos, title, color):
        ax.cla()
        ax.scatter(pos[:, 0], pos[:, 2], pos[:, 1], c=color, s=20)
        for i, j in SMPL_SKELETON:
            ax.plot(
                [pos[i, 0], pos[j, 0]], [pos[i, 2], pos[j, 2]],
                [pos[i, 1], pos[j, 1]],
                color=color,
                linewidth=1.5
            )
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(z_min, z_max)
        ax.set_zlim(y_min, y_max)
        ax.set_title(title)
        ax.view_init(elev=10, azim=90)

    def update(frame):
        plot_skeleton(ax_mdm, mdm_pos[frame], 'MDM', 'blue')
        plot_skeleton(ax_dip, dip_pos[frame], 'DiP', 'green')

        if has_imu:
            ax_info.cla()
            ax_info.axis('off')
            info = f"Frame: {frame+1}/{n_frames}\nTime: {frame/fps:.2f}s / {n_frames/fps:.1f}s"
            ax_info.text(0.5, 0.5, info, ha='center', va='center', fontsize=14)

            ax_mdm_acc.cla()
            ax_mdm_acc.plot(
                time[:frame + 1],
                mdm_imu["accelerometer"][:frame + 1],
                linewidth=1
            )
            ax_mdm_acc.set_xlim(0, time[-1])
            ax_mdm_acc.set_ylim(-30, 30)
            ax_mdm_acc.set_title('MDM Accelerometer')
            ax_mdm_acc.grid(True, alpha=0.3)

            ax_dip_acc.cla()
            ax_dip_acc.plot(
                time[:frame + 1],
                dip_imu["accelerometer"][:frame + 1],
                linewidth=1
            )
            ax_dip_acc.set_xlim(0, time[-1])
            ax_dip_acc.set_ylim(-30, 30)
            ax_dip_acc.set_title('DiP Accelerometer')
            ax_dip_acc.grid(True, alpha=0.3)

            ax_gyro.cla()
            ax_gyro.plot(
                time[:frame + 1],
                mdm_imu["gyroscope"][:frame + 1],
                'b-',
                alpha=0.7,
                label='MDM'
            )
            ax_gyro.plot(
                time[:frame + 1],
                dip_imu["gyroscope"][:frame + 1],
                'g-',
                alpha=0.7,
                label='DiP'
            )
            ax_gyro.set_xlim(0, time[-1])
            ax_gyro.set_ylim(-50, 50)
            ax_gyro.set_title('Gyroscope Comparison')
            ax_gyro.legend()
            ax_gyro.grid(True, alpha=0.3)

        fig.suptitle(
            f'MDM vs DiP: "{mdm_data["prompt"][:40]}..."', fontsize=11
        )
        plt.tight_layout()
        return []

    if not quiet:
        print(f"Creating comparison: {output_path}")

    frames_to_use = list(range(0, n_frames, 2))
    anim = FuncAnimation(fig, update, frames=frames_to_use, blit=False)
    writer = PillowWriter(fps=gif_fps)
    anim.save(output_path, writer=writer, dpi=dpi)
    plt.close()


def sanitize_filename(text: str, max_len: int = 30) -> str:
    """Convert text to safe filename."""
    safe = text.lower()
    safe = "".join(c if c.isalnum() or c == " " else "" for c in safe)
    safe = "_".join(safe.split())
    return safe[:max_len]


def main():
    args = parse_args()

    # Setup output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate base filename
    if args.name:
        base_name = args.name
    else:
        base_name = sanitize_filename(args.prompt)

    if not args.quiet:
        print("=" * 60)
        print("Motion Synthesis Pipeline")
        print("=" * 60)
        print(f"Prompt: {args.prompt}")
        print(f"Model: {args.model}")
        print(f"Duration: {args.duration}s")
        print(f"Seed: {args.seed}")
        print(f"Output: {output_dir}/")
        print("=" * 60)

    results = {}

    # Generate motion
    if args.model in ["mdm", "both", "all"]:
        mdm_guidance = args.guidance if args.guidance is not None else 2.5
        results["mdm"] = generate_motion(
            args.prompt, "mdm", args.duration, args.seed, mdm_guidance,
            args.quiet
        )
        # Save motion data
        np.save(output_dir / f"{base_name}_mdm_motion.npy", results["mdm"])
        if not args.quiet:
            print(f"  Shape: {results['mdm']['joint_positions'].shape}")

    if args.model in ["dip", "both", "all"]:
        dip_guidance = args.guidance if args.guidance is not None else 7.5
        results["dip"] = generate_motion(
            args.prompt, "dip", args.duration, args.seed, dip_guidance,
            args.quiet
        )
        np.save(output_dir / f"{base_name}_dip_motion.npy", results["dip"])
        if not args.quiet:
            print(f"  Shape: {results['dip']['joint_positions'].shape}")

    if args.model in ["agent", "all"]:
        results["agent"] = generate_motion(
            args.prompt,
            "agent",
            args.duration,
            args.seed,
            0,  # no guidance for agent
            args.quiet
        )
        np.save(output_dir / f"{base_name}_agent_motion.npy", results["agent"])
        if not args.quiet:
            print(f"  Shape: {results['agent']['joint_positions'].shape}")

    # IMU simulation
    imu_results = {}
    if args.imu:
        if not args.quiet:
            print(f"\nSimulating IMU for joints: {args.imu}")

        for joint_spec in args.imu:
            joint_idx = get_joint_index(joint_spec)
            joint_name = joint_spec.lower()

            for model_name, motion_data in results.items():
                positions = motion_data["joint_positions"][:, joint_idx, :]
                imu = simulate_imu(positions, motion_data["fps"])

                key = f"{model_name}_{joint_name}"
                imu_results[key] = imu

                # Save IMU data
                np.save(output_dir / f"{base_name}_{key}_imu.npy", imu)

        if not args.quiet:
            print(f"  Saved IMU data for {len(imu_results)} combinations")

    # Visualization
    if args.visualize:
        if not args.quiet:
            print(f"\nGenerating visualizations...")

        for model_name, motion_data in results.items():
            # Find matching IMU data if available
            imu_data = None
            if args.imu:
                imu_key = f"{model_name}_{args.imu[0].lower()}"
                imu_data = imu_results.get(imu_key)

            output_path = output_dir / f"{base_name}_{model_name}_visualization.gif"
            create_visualization(
                motion_data, imu_data, output_path, args.views, args.fps,
                args.dpi, args.quiet
            )

    # Comparison
    if args.compare and args.model == "both":
        if not args.quiet:
            print(f"\nGenerating comparison...")

        mdm_imu = None
        dip_imu = None
        if args.imu:
            mdm_imu = imu_results.get(f"mdm_{args.imu[0].lower()}")
            dip_imu = imu_results.get(f"dip_{args.imu[0].lower()}")

        output_path = output_dir / f"{base_name}_comparison.gif"
        create_comparison(
            results["mdm"], results["dip"], mdm_imu, dip_imu, output_path,
            args.fps, args.dpi, args.quiet
        )

    # Summary
    if not args.quiet:
        print("\n" + "=" * 60)
        print("Done! Output files:")
        print("=" * 60)
        for f in sorted(output_dir.glob(f"{base_name}*")):
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name:50} {size_kb:>8.1f} KB")


if __name__ == "__main__":
    main()
