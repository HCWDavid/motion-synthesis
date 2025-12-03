"""
Human Skeleton Definition for Agent-Based Motion Control.

This module defines the SMPL 22-joint skeleton structure that agents
can manipulate directly to create motions.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# SMPL 22-Joint Skeleton Definition
JOINT_NAMES = [
    "pelvis",  # 0  - Root/hip center
    "left_hip",  # 1
    "right_hip",  # 2
    "spine1",  # 3  - Lower spine
    "left_knee",  # 4
    "right_knee",  # 5
    "spine2",  # 6  - Mid spine
    "left_ankle",  # 7
    "right_ankle",  # 8
    "spine3",  # 9  - Upper spine
    "left_foot",  # 10
    "right_foot",  # 11
    "neck",  # 12
    "left_collar",  # 13 - Left clavicle
    "right_collar",  # 14 - Right clavicle
    "head",  # 15
    "left_shoulder",  # 16
    "right_shoulder",  # 17
    "left_elbow",  # 18
    "right_elbow",  # 19
    "left_wrist",  # 20
    "right_wrist",  # 21
]

# Parent-child relationships (kinematic chain)
SKELETON_PARENTS = {
    0: None,  # pelvis is root
    1: 0,  # left_hip -> pelvis
    2: 0,  # right_hip -> pelvis
    3: 0,  # spine1 -> pelvis
    4: 1,  # left_knee -> left_hip
    5: 2,  # right_knee -> right_hip
    6: 3,  # spine2 -> spine1
    7: 4,  # left_ankle -> left_knee
    8: 5,  # right_ankle -> right_knee
    9: 6,  # spine3 -> spine2
    10: 7,  # left_foot -> left_ankle
    11: 8,  # right_foot -> right_ankle
    12: 9,  # neck -> spine3
    13: 9,  # left_collar -> spine3
    14: 9,  # right_collar -> spine3
    15: 12,  # head -> neck
    16: 13,  # left_shoulder -> left_collar
    17: 14,  # right_shoulder -> right_collar
    18: 16,  # left_elbow -> left_shoulder
    19: 17,  # right_elbow -> right_shoulder
    20: 18,  # left_wrist -> left_elbow
    21: 19,  # right_wrist -> right_elbow
}

# Skeleton edges for visualization
SKELETON_EDGES = [
    (0, 1),
    (1, 4),
    (4, 7),
    (7, 10),  # Left leg
    (0, 2),
    (2, 5),
    (5, 8),
    (8, 11),  # Right leg
    (0, 3),
    (3, 6),
    (6, 9),  # Spine
    (9, 12),
    (12, 15),  # Neck to head
    (9, 13),
    (13, 16),
    (16, 18),
    (18, 20),  # Left arm
    (9, 14),
    (14, 17),
    (17, 19),
    (19, 21),  # Right arm
]

# Typical bone lengths (meters) for reference
TYPICAL_BONE_LENGTHS = {
    "upper_arm": 0.28,
    "forearm": 0.25,
    "thigh": 0.42,
    "shin": 0.40,
    "torso": 0.50,
}

# Joint groups for semantic control
JOINT_GROUPS = {
    "left_arm": [13, 16, 18, 20],  # collar, shoulder, elbow, wrist
    "right_arm": [14, 17, 19, 21],
    "left_leg": [1, 4, 7, 10],  # hip, knee, ankle, foot
    "right_leg": [2, 5, 8, 11],
    "spine": [0, 3, 6, 9, 12, 15],  # pelvis to head
    "upper_body": [9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "lower_body": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
}


@dataclass
class SkeletonPose:
    """A single skeleton pose with 22 joint positions."""

    positions: np.ndarray  # Shape: (22, 3) - XYZ for each joint

    def __post_init__(self):
        assert self.positions.shape == (
            22, 3
        ), f"Expected (22, 3), got {self.positions.shape}"

    def get_joint(self, joint: Union[int, str]) -> np.ndarray:
        """Get position of a joint by index or name."""
        if isinstance(joint, str):
            joint = JOINT_NAMES.index(joint)
        return self.positions[joint].copy()

    def set_joint(self, joint: Union[int, str], position: np.ndarray):
        """Set position of a joint."""
        if isinstance(joint, str):
            joint = JOINT_NAMES.index(joint)
        self.positions[joint] = position

    def get_bone_vector(
        self, parent: Union[int, str], child: Union[int, str]
    ) -> np.ndarray:
        """Get vector from parent joint to child joint."""
        return self.get_joint(child) - self.get_joint(parent)

    def get_bone_length(
        self, parent: Union[int, str], child: Union[int, str]
    ) -> float:
        """Get distance between two joints."""
        return np.linalg.norm(self.get_bone_vector(parent, child))

    def copy(self) -> "SkeletonPose":
        return SkeletonPose(self.positions.copy())

    def to_dict(self) -> Dict[str, List[float]]:
        """Convert to dictionary with joint names as keys."""
        return {
            name: self.positions[i].tolist()
            for i, name in enumerate(JOINT_NAMES)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "SkeletonPose":
        """Create from dictionary with joint names as keys."""
        positions = np.zeros((22, 3))
        for name, pos in data.items():
            idx = JOINT_NAMES.index(name)
            positions[idx] = pos
        return cls(positions)


def get_neutral_standing_pose() -> SkeletonPose:
    """
    Create a neutral standing pose (T-pose or A-pose).
    
    Coordinate system:
    - X: left/right (positive = left)
    - Y: up/down (positive = up)
    - Z: forward/back (positive = forward)
    """
    positions = np.zeros((22, 3))

    # Heights (Y) for standing pose
    positions[0] = [0, 0.95, 0]  # pelvis
    positions[1] = [0.10, 0.90, 0]  # left_hip
    positions[2] = [-0.10, 0.90, 0]  # right_hip
    positions[3] = [0, 1.05, 0]  # spine1
    positions[4] = [0.10, 0.50, 0]  # left_knee
    positions[5] = [-0.10, 0.50, 0]  # right_knee
    positions[6] = [0, 1.20, 0]  # spine2
    positions[7] = [0.10, 0.08, 0]  # left_ankle
    positions[8] = [-0.10, 0.08, 0]  # right_ankle
    positions[9] = [0, 1.40, 0]  # spine3
    positions[10] = [0.10, 0.02, 0]  # left_foot
    positions[11] = [-0.10, 0.02, 0]  # right_foot
    positions[12] = [0, 1.55, 0]  # neck
    positions[13] = [0.12, 1.45, 0]  # left_collar
    positions[14] = [-0.12, 1.45, 0]  # right_collar
    positions[15] = [0, 1.70, 0]  # head
    positions[16] = [0.20, 1.42, 0]  # left_shoulder
    positions[17] = [-0.20, 1.42, 0]  # right_shoulder
    positions[18] = [0.20, 1.15, 0]  # left_elbow (arms at sides)
    positions[19] = [-0.20, 1.15, 0]  # right_elbow
    positions[20] = [0.20, 0.88, 0]  # left_wrist
    positions[21] = [-0.20, 0.88, 0]  # right_wrist

    return SkeletonPose(positions)


def interpolate_poses(
    pose1: SkeletonPose, pose2: SkeletonPose, t: float
) -> SkeletonPose:
    """Linear interpolation between two poses."""
    positions = (1 - t) * pose1.positions + t * pose2.positions
    return SkeletonPose(positions)


def create_motion_sequence(
    keyframes: List[Tuple[float, SkeletonPose]],
    fps: int = 20,
    total_duration: float = None,
) -> np.ndarray:
    """
    Create a motion sequence from keyframes.
    
    Args:
        keyframes: List of (time_in_seconds, pose) tuples
        fps: Frames per second
        total_duration: Total duration (uses last keyframe time if None)
    
    Returns:
        Motion array of shape (T, 22, 3)
    """
    if total_duration is None:
        total_duration = keyframes[-1][0]

    n_frames = int(total_duration * fps)
    motion = np.zeros((n_frames, 22, 3))

    # Sort keyframes by time
    keyframes = sorted(keyframes, key=lambda x: x[0])

    for frame_idx in range(n_frames):
        t = frame_idx / fps

        # Find surrounding keyframes
        prev_kf = keyframes[0]
        next_kf = keyframes[-1]

        for i, (kf_time, kf_pose) in enumerate(keyframes):
            if kf_time <= t:
                prev_kf = (kf_time, kf_pose)
            if kf_time >= t:
                next_kf = (kf_time, kf_pose)
                break

        # Interpolate
        if prev_kf[0] == next_kf[0]:
            motion[frame_idx] = prev_kf[1].positions
        else:
            alpha = (t - prev_kf[0]) / (next_kf[0] - prev_kf[0])
            motion[frame_idx] = interpolate_poses(
                prev_kf[1], next_kf[1], alpha
            ).positions

    return motion


# Human-readable joint info for LLM agents
JOINT_INFO_FOR_AGENT = """
## Human Skeleton (22 joints, SMPL format)

### Coordinate System:
- X-axis: Left(+) / Right(-)
- Y-axis: Up(+) / Down(-)
- Z-axis: Forward(+) / Back(-)

### Joint Indices and Names:
0: pelvis (root) - Center of hips, ~0.95m height when standing
1: left_hip      - Left hip joint
2: right_hip     - Right hip joint
3: spine1        - Lower spine
4: left_knee     - Left knee
5: right_knee    - Right knee
6: spine2        - Mid spine
7: left_ankle    - Left ankle
8: right_ankle   - Right ankle
9: spine3        - Upper spine/chest
10: left_foot    - Left foot
11: right_foot   - Right foot
12: neck         - Base of neck
13: left_collar  - Left clavicle/collar bone
14: right_collar - Right clavicle/collar bone
15: head         - Top of head, ~1.70m height when standing
16: left_shoulder  - Left shoulder joint
17: right_shoulder - Right shoulder joint
18: left_elbow   - Left elbow
19: right_elbow  - Right elbow
20: left_wrist   - Left wrist
21: right_wrist  - Right wrist

### Common Movements:
- Shoulder Abduction (right): Move joints 17, 19, 21 in -X direction (away from body)
- Shoulder Flexion (right): Move joints 17, 19, 21 in +Z direction (forward)
- Elbow Flexion: Bring wrist closer to shoulder (reduce distance 17->19->21)
- Walking: Alternate leg movements, pelvis translation in Z

### Constraints:
- Bone lengths should remain constant (use rotation, not stretching)
- Joint angles have anatomical limits
- Movements should be smooth (no teleporting)
"""
