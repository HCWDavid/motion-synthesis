"""
Skeleton Utilities for MyoSuite.

Extract skeleton points and convert between formats.
"""

from typing import Dict, List, Optional

import numpy as np

# Mapping from MyoSuite body names to SMPL joint indices (approximate)
# This maps MyoSuite's anatomical bodies to closest SMPL joints
MYOSUITE_TO_SMPL = {
    # Core body
    "pelvis": 0,
    "torso": 3,  # spine1
    "head": 15,

    # Right leg
    "hip_r": 2,
    "knee_r": 5,
    "ankle_r": 8,
    "foot_r": 11,

    # Left leg
    "hip_l": 1,
    "knee_l": 4,
    "ankle_l": 7,
    "foot_l": 10,

    # Right arm
    "shoulder_r": 17,
    "elbow_r": 19,
    "wrist_r": 21,

    # Left arm
    "shoulder_l": 16,
    "elbow_l": 18,
    "wrist_l": 20,
}

# SMPL joint names for reference
SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"
]


def get_skeleton_points(sim) -> Dict[str, np.ndarray]:
    """
    Extract all body segment positions from MyoSuite simulation.
    
    Args:
        sim: MuJoCo simulation object (env.unwrapped.sim)
        
    Returns:
        Dictionary mapping body names to 3D positions (x, y, z)
    """
    model = sim.model
    data = sim.data

    points = {}
    for i in range(model.nbody):
        name = model.body(i).name
        pos = data.body(i).xpos.copy()
        points[name] = pos

    return points


def get_joint_positions(sim) -> Dict[str, float]:
    """
    Extract all joint angles from MyoSuite simulation.
    
    Args:
        sim: MuJoCo simulation object
        
    Returns:
        Dictionary mapping joint names to angles (radians)
    """
    model = sim.model
    data = sim.data

    joints = {}
    for i in range(model.njnt):
        name = model.joint(i).name
        qpos_idx = model.joint(i).qposadr
        joints[name] = float(data.qpos[qpos_idx])

    return joints


def get_body_orientations(sim) -> Dict[str, np.ndarray]:
    """
    Extract body orientations as quaternions.
    
    Args:
        sim: MuJoCo simulation object
        
    Returns:
        Dictionary mapping body names to quaternions (w, x, y, z)
    """
    model = sim.model
    data = sim.data

    orientations = {}
    for i in range(model.nbody):
        name = model.body(i).name
        quat = data.body(i).xquat.copy()
        orientations[name] = quat

    return orientations


def convert_to_smpl_format(
    myosuite_points: Dict[str, np.ndarray],
    mapping: Optional[Dict[str, int]] = None
) -> np.ndarray:
    """
    Convert MyoSuite body positions to SMPL 22-joint format.
    
    Args:
        myosuite_points: Dictionary of body positions from MyoSuite
        mapping: Optional custom mapping from body names to SMPL indices
        
    Returns:
        Array of shape (22, 3) with SMPL joint positions
        Missing joints are interpolated or set to zero
    """
    if mapping is None:
        mapping = MYOSUITE_TO_SMPL

    # Initialize with zeros
    smpl_joints = np.zeros((22, 3))
    mapped_indices = set()

    # Map available bodies to SMPL joints
    for body_name, smpl_idx in mapping.items():
        # Handle variations in body naming
        for key in myosuite_points:
            if body_name.lower() in key.lower():
                smpl_joints[smpl_idx] = myosuite_points[key]
                mapped_indices.add(smpl_idx)
                break

    # Interpolate missing joints (simple approach)
    # Spine chain: 0 -> 3 -> 6 -> 9 -> 12
    spine_indices = [0, 3, 6, 9, 12]
    _interpolate_chain(smpl_joints, spine_indices, mapped_indices)

    # Neck to head
    if 12 in mapped_indices and 15 not in mapped_indices:
        smpl_joints[15] = smpl_joints[12] + np.array([0, 0.15, 0])

    return smpl_joints


def _interpolate_chain(joints: np.ndarray, indices: List[int], mapped: set):
    """Interpolate missing joints in a chain."""
    # Find first and last mapped indices
    mapped_in_chain = [i for i in indices if i in mapped]

    if len(mapped_in_chain) < 2:
        return

    for i, idx in enumerate(indices):
        if idx in mapped:
            continue

        # Find surrounding mapped joints
        prev_idx = None
        next_idx = None

        for j in range(i - 1, -1, -1):
            if indices[j] in mapped:
                prev_idx = indices[j]
                break

        for j in range(i + 1, len(indices)):
            if indices[j] in mapped:
                next_idx = indices[j]
                break

        if prev_idx is not None and next_idx is not None:
            # Linear interpolation
            alpha = (i - indices.index(prev_idx)
                     ) / (indices.index(next_idx) - indices.index(prev_idx))
            joints[idx] = (1 -
                           alpha) * joints[prev_idx] + alpha * joints[next_idx]


def record_motion_sequence(
    env,
    controller,
    duration: float = 6.0,
    fps: int = 20,
    seed: int = 42
) -> np.ndarray:
    """
    Record a motion sequence from MyoSuite environment.
    
    Args:
        env: MyoSuite Gym environment
        controller: Callable(obs) -> action
        duration: Recording duration in seconds
        fps: Output frames per second
        seed: Random seed
        
    Returns:
        Motion array of shape (T, N_bodies, 3)
    """
    # Calculate timing
    sim = env.unwrapped.sim
    sim_dt = sim.model.opt.timestep
    frame_skip = env.unwrapped.frame_skip if hasattr(
        env.unwrapped, 'frame_skip'
    ) else 1
    env_dt = sim_dt * frame_skip

    total_steps = int(duration / env_dt)
    record_interval = max(1, int(1.0 / (fps * env_dt)))

    # Reset and record
    obs, _ = env.reset(seed=seed)
    recorded_points = []

    for step in range(total_steps):
        action = controller(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        if step % record_interval == 0:
            points = get_skeleton_points(sim)
            point_array = np.array([points[k] for k in sorted(points.keys())])
            recorded_points.append(point_array)

        if terminated or truncated:
            break

    return np.array(recorded_points)
