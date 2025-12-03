"""
MyoSkeleton Wrapper - Full Body Kinematic Control

This wrapper provides direct joint angle control for the MyoSkeleton
full-body model (80 bodies, 152 joints, 157 DOF).

Unlike muscled models, MyoSkeleton is controlled via joint positions,
making it ideal for:
- Motion playback from OpenSim .mot files
- Direct LLM-generated pose sequences
- Kinematic motion synthesis
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

# Joint groups for easier control
JOINT_GROUPS = {
    'root': ['myoskeleton_root'],
    'spine': [
        'L5_S1_Flex_Ext',
        'L5_S1_Lat_Bending',
        'L5_S1_axial_rotation',
        'L4_L5_Flex_Ext',
        'L4_L5_Lat_Bending',
        'L4_L5_axial_rotation',
        'L3_L4_Flex_Ext',
        'L3_L4_Lat_Bending',
        'L3_L4_axial_rotation',
        'L2_L3_Flex_Ext',
        'L2_L3_Lat_Bending',
        'L2_L3_axial_rotation',
        'L1_L2_Flex_Ext',
        'L1_L2_Lat_Bending',
        'L1_L2_axial_rotation',
        'L1_T12_Flex_Ext',
        'L1_T12_Lat_Bending',
        'L1_T12_axial_rotation',
    ],
    'neck': [
        'c7_c6_FE',
        'c7_c6_LB',
        'c7_c6_AR',
        'c6_c5_FE',
        'c6_c5_LB',
        'c6_c5_AR',
        'c5_c4_FE',
        'c5_c4_LB',
        'c5_c4_AR',
        'c4_c3_FE',
        'c4_c3_LB',
        'c4_c3_AR',
        'c3_c2_FE',
        'c3_c2_LB',
        'c3_c2_AR',
        'c2_c1_FE',
        'c2_c1_LB',
        'c2_c1_AR',
        'c1_skull_FE',
        'c1_skull_LB',
        'c1_skull_AR',
        'skull_FE',
        'skull_LB',
        'skull_AR',
    ],
    'right_arm': [
        'sternoclavicular_r2_r',
        'sternoclavicular_r3_r',
        'unrotscap_r3_r',
        'unrotscap_r2_r',
        'acromioclavicular_r2_r',
        'acromioclavicular_r3_r',
        'acromioclavicular_r1_r',
        'unrothum_r1_r',
        'unrothum_r3_r',
        'unrothum_r2_r',
        'elv_angle_r',
        'shoulder_elv_r',
        'shoulder1_r2_r',
        'shoulder_rot_r',
        'elbow_flex_r',
        'pro_sup',
        'deviation',
        'flexion_r',
    ],
    'right_hand': [
        'cmc_flexion_r',
        'cmc_abduction_r',
        'mp_flexion_r',
        'ip_flexion_r',
        'mcp2_flexion_r',
        'mcp2_abduction_r',
        'pm2_flexion_r',
        'md2_flexion_r',
        'mcp3_flexion_r',
        'mcp3_abduction_r',
        'pm3_flexion_r',
        'md3_flexion_r',
        'mcp4_flexion_r',
        'mcp4_abduction_r',
        'pm4_flexion_r',
        'md4_flexion_r',
        'mcp5_flexion_r',
        'mcp5_abduction_r',
        'pm5_flexion_r',
        'md5_flexion_r',
    ],
    'left_arm': [
        'sternoclavicular_r2_l',
        'sternoclavicular_r3_l',
        'unrotscap_r3_l',
        'unrotscap_r2_l',
        'acromioclavicular_r2_l',
        'acromioclavicular_r3_l',
        'acromioclavicular_r1_l',
        'unrothum_r1_l',
        'unrothum_r3_l',
        'unrothum_r2_l',
        'elv_angle_l',
        'shoulder_elv_l',
        'shoulder1_r2_l',
        'shoulder_rot_l',
        'elbow_flex_l',
        'pro_sup_l',
        'deviation_l',
        'flexion_l',
    ],
    'left_hand': [
        'cmc_flexion_l',
        'cmc_abduction_l',
        'mp_flexion_l',
        'ip_flexion_l',
        'mcp2_flexion_l',
        'mcp2_abduction_l',
        'pm2_flexion_l',
        'md2_flexion_l',
        'mcp3_flexion_l',
        'mcp3_abduction_l',
        'pm3_flexion_l',
        'md3_flexion_l',
        'mcp4_flexion_l',
        'mcp4_abduction_l',
        'pm4_flexion_l',
        'md4_flexion_l',
        'mcp5_flexion_l',
        'mcp5_abduction_l',
        'pm5_flexion_l',
        'md5_flexion_l',
    ],
    'pelvis': ['Abs_t1', 'Abs_t2', 'Abs_r3', 'Abs_r2', 'Abs_r1'],
    'right_leg': [
        'hip_flexion_r',
        'hip_adduction_r',
        'hip_rotation_r',
        'knee_angle_r',
        'ankle_angle_r',
        'subtalar_angle_r',
        'mtp_angle_r',
    ],
    'left_leg': [
        'hip_flexion_l',
        'hip_adduction_l',
        'hip_rotation_l',
        'knee_angle_l',
        'ankle_angle_l',
        'subtalar_angle_l',
        'mtp_angle_l',
    ],
}

# Simplified joint names for LLM
SIMPLE_JOINT_NAMES = {
    # Right arm
    'right_shoulder_elevation': 'shoulder_elv_r',
    'right_shoulder_rotation': 'shoulder_rot_r',
    'right_elbow_flex': 'elbow_flex_r',
    'right_wrist_flex': 'flexion_r',
    'right_wrist_deviation': 'deviation',  # side-to-side hand wave
    'right_forearm_rotation': 'pro_sup',  # palm up/down
    # Left arm
    'left_shoulder_elevation': 'shoulder_elv_l',
    'left_shoulder_rotation': 'shoulder_rot_l',
    'left_elbow_flex': 'elbow_flex_l',
    'left_wrist_flex': 'flexion_l',
    'left_wrist_deviation': 'deviation_l',  # side-to-side hand wave
    'left_forearm_rotation': 'pro_sup_l',  # palm up/down
    # Right leg
    'right_hip_flex': 'hip_flexion_r',
    'right_hip_adduction': 'hip_adduction_r',
    'right_knee_flex': 'knee_angle_r',
    'right_ankle_flex': 'ankle_angle_r',
    # Left leg
    'left_hip_flex': 'hip_flexion_l',
    'left_hip_adduction': 'hip_adduction_l',
    'left_knee_flex': 'knee_angle_l',
    'left_ankle_flex': 'ankle_angle_l',
    # Spine
    'lumbar_flex': 'L3_L4_Flex_Ext',
    'lumbar_bend': 'L3_L4_Lat_Bending',
    'lumbar_twist': 'L3_L4_axial_rotation',
    # Neck
    'neck_flex': 'c4_c3_FE',
    'neck_bend': 'c4_c3_LB',
    'neck_twist': 'c4_c3_AR',
}


class MyoSkeletonWrapper:
    """
    Wrapper for the MyoSkeleton full-body kinematic model.
    
    This model has 80 bodies, 152 joints, 157 DOF.
    Control is via joint angles (radians).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        visualize: bool = False,
    ):
        """
        Initialize the MyoSkeleton wrapper.
        
        Args:
            model_path: Path to myoskeleton.xml (default: external/myo_model/myoskeleton/)
            visualize: Whether to create a viewer
        """
        # Find model path
        if model_path is None:
            # Look in standard locations (go up from models/myo_agent/myoskeleton to repo root)
            candidates = [
                Path(__file__).parent.parent.parent.parent / 'external' /
                'myo_model' / 'myoskeleton' / 'myoskeleton.xml',
                Path.home() / '.myosuite' / 'myo_model' / 'myoskeleton' /
                'myoskeleton.xml',
            ]
            for p in candidates:
                if p.exists():
                    model_path = str(p)
                    break

            if model_path is None:
                raise FileNotFoundError(
                    "MyoSkeleton model not found. Run:\n"
                    "  git clone https://github.com/myolab/myo_model.git external/myo_model"
                )

        self.model_path = model_path
        self.visualize = visualize

        # Load model
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        # Build joint name mappings
        self._build_joint_maps()

        # Create viewer if requested
        self.viewer = None
        if visualize:
            self._create_viewer()

        # Initialize to default pose
        self.reset()

    def _build_joint_maps(self):
        """Build mappings between joint names and indices."""
        self.joint_names = []
        self.joint_name_to_idx = {}
        self.joint_name_to_qpos_idx = {}

        for i in range(self.model.njnt):
            name = self.model.joint(i).name
            self.joint_names.append(name)
            self.joint_name_to_idx[name] = i
            self.joint_name_to_qpos_idx[name] = self.model.joint(i).qposadr

        # Build body name mappings
        self.body_names = []
        self.body_name_to_idx = {}
        for i in range(self.model.nbody):
            name = self.model.body(i).name
            self.body_names.append(name)
            self.body_name_to_idx[name] = i

    def _create_viewer(self):
        """Create a MuJoCo viewer."""
        try:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            # Set camera
            self.viewer.cam.azimuth = 90
            self.viewer.cam.elevation = -20
            self.viewer.cam.distance = 3.0
            self.viewer.cam.lookat[:] = [0, 0, 1.0]
        except Exception as e:
            print(f"Warning: Could not create viewer: {e}")
            self.viewer = None

    def reset(self) -> np.ndarray:
        """Reset to default pose and return joint positions."""
        mujoco.mj_resetData(self.model, self.data)

        # Use keyframe if available
        if self.model.nkey > 0:
            self.data.qpos[:] = self.model.key_qpos[0]

        mujoco.mj_forward(self.model, self.data)
        return self.get_qpos()

    def get_qpos(self) -> np.ndarray:
        """Get all joint positions."""
        return self.data.qpos.copy()

    def set_qpos(self, qpos: np.ndarray):
        """Set all joint positions and forward kinematics."""
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    def get_joint_angle(self, joint_name: str) -> float:
        """Get angle for a specific joint."""
        # Handle simplified names
        if joint_name in SIMPLE_JOINT_NAMES:
            joint_name = SIMPLE_JOINT_NAMES[joint_name]

        if joint_name not in self.joint_name_to_qpos_idx:
            raise ValueError(f"Unknown joint: {joint_name}")

        idx = self.joint_name_to_qpos_idx[joint_name]
        return self.data.qpos[idx]

    def set_joint_angle(self, joint_name: str, angle: float):
        """Set angle for a specific joint (in radians)."""
        # Handle simplified names
        if joint_name in SIMPLE_JOINT_NAMES:
            joint_name = SIMPLE_JOINT_NAMES[joint_name]

        if joint_name not in self.joint_name_to_qpos_idx:
            raise ValueError(f"Unknown joint: {joint_name}")

        idx = self.joint_name_to_qpos_idx[joint_name]
        self.data.qpos[idx] = angle
        mujoco.mj_forward(self.model, self.data)

    def set_joint_angles(self, angles: Dict[str, float]):
        """Set multiple joint angles at once."""
        for name, angle in angles.items():
            # Handle simplified names
            if name in SIMPLE_JOINT_NAMES:
                name = SIMPLE_JOINT_NAMES[name]

            if name in self.joint_name_to_qpos_idx:
                idx = self.joint_name_to_qpos_idx[name]
                self.data.qpos[idx] = angle

        mujoco.mj_forward(self.model, self.data)

    def get_body_positions(self) -> Dict[str, np.ndarray]:
        """Get 3D positions of all bodies."""
        positions = {}
        for i, name in enumerate(self.body_names):
            positions[name] = self.data.xpos[i].copy()
        return positions

    def get_body_position(self, body_name: str) -> np.ndarray:
        """Get 3D position of a specific body."""
        if body_name not in self.body_name_to_idx:
            raise ValueError(f"Unknown body: {body_name}")
        idx = self.body_name_to_idx[body_name]
        return self.data.xpos[idx].copy()

    def get_joint_limits(self, joint_name: str) -> Tuple[float, float]:
        """Get joint angle limits (min, max) in radians."""
        if joint_name in SIMPLE_JOINT_NAMES:
            joint_name = SIMPLE_JOINT_NAMES[joint_name]

        if joint_name not in self.joint_name_to_idx:
            raise ValueError(f"Unknown joint: {joint_name}")

        idx = self.joint_name_to_idx[joint_name]
        return (self.model.jnt_range[idx, 0], self.model.jnt_range[idx, 1])

    def step(self, dt: float = 0.01):
        """Step the simulation forward."""
        # For kinematic model, just update time
        self.data.time += dt
        mujoco.mj_forward(self.model, self.data)

        # Update viewer if available
        if self.viewer is not None:
            self.viewer.sync()

    def render(self) -> Optional[np.ndarray]:
        """Render the current frame."""
        if self.viewer is not None:
            self.viewer.sync()
            return None

        # Offscreen rendering - use cached renderer
        if not hasattr(self, '_renderer') or self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self):
        """Close the viewer."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if hasattr(self, '_renderer') and self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def get_simplified_joint_names(self) -> List[str]:
        """Get list of simplified joint names for LLM."""
        return list(SIMPLE_JOINT_NAMES.keys())

    def get_joint_groups(self) -> Dict[str, List[str]]:
        """Get joint groups for easier control."""
        return JOINT_GROUPS.copy()

    @property
    def n_joints(self) -> int:
        """Number of joints."""
        return self.model.njnt

    @property
    def n_bodies(self) -> int:
        """Number of bodies."""
        return self.model.nbody

    @property
    def n_dof(self) -> int:
        """Degrees of freedom."""
        return self.model.nv


def interpolate_poses(
    start_pose: Dict[str, float],
    end_pose: Dict[str, float],
    n_frames: int,
) -> List[Dict[str, float]]:
    """
    Interpolate between two poses.
    
    Args:
        start_pose: Starting joint angles
        end_pose: Ending joint angles
        n_frames: Number of frames to generate
        
    Returns:
        List of interpolated pose dictionaries
    """
    all_joints = set(start_pose.keys()) | set(end_pose.keys())

    frames = []
    for i in range(n_frames):
        t = i / max(1, n_frames - 1)  # 0 to 1
        # Smooth interpolation (ease in/out)
        t = 0.5 * (1 - np.cos(np.pi * t))

        frame = {}
        for joint in all_joints:
            start_val = start_pose.get(joint, 0.0)
            end_val = end_pose.get(joint, 0.0)
            frame[joint] = start_val + t * (end_val - start_val)

        frames.append(frame)

    return frames
