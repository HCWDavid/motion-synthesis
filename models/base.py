"""
Base classes for motion generation models.

All motion models should inherit from MotionModel and output MotionData.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class MotionData:
    """
    Container for motion data output.
    
    All models output this same format for easy comparison.
    
    Attributes:
        joint_positions: (T, J, 3) array - T frames, J joints, XYZ coords
        fps: Frames per second (default 20)
        duration: Duration in seconds
        num_joints: Number of joints (22 for SMPL)
        text_prompt: Original text prompt
        model_name: Name of model that generated this
        metadata: Additional model-specific data
    """
    joint_positions: np.ndarray  # (T, 22, 3)
    fps: float = 20.0
    duration: float = 0.0
    num_joints: int = 22
    text_prompt: str = ""
    model_name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.duration == 0.0 and len(self.joint_positions) > 0:
            self.duration = len(self.joint_positions) / self.fps

    @property
    def num_frames(self) -> int:
        return len(self.joint_positions)

    def get_joint(self, joint_idx: int) -> np.ndarray:
        """Get trajectory of a specific joint. Returns (T, 3)."""
        return self.joint_positions[:, joint_idx, :]

    def get_root(self) -> np.ndarray:
        """Get root (pelvis) trajectory. Returns (T, 3)."""
        return self.get_joint(0)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "joint_positions": self.joint_positions,
            "fps": self.fps,
            "model": self.model_name,
            "text_prompt": self.text_prompt,
            "metadata": self.metadata,
        }


# =============================================================================
# Skeleton Definition
# =============================================================================

SMPL_JOINT_NAMES = [
    "pelvis",  # 0  - Root
    "left_hip",  # 1
    "right_hip",  # 2
    "spine1",  # 3
    "left_knee",  # 4
    "right_knee",  # 5
    "spine2",  # 6
    "left_ankle",  # 7
    "right_ankle",  # 8
    "spine3",  # 9
    "left_foot",  # 10
    "right_foot",  # 11
    "neck",  # 12
    "left_collar",  # 13
    "right_collar",  # 14
    "head",  # 15
    "left_shoulder",  # 16
    "right_shoulder",  # 17
    "left_elbow",  # 18
    "right_elbow",  # 19
    "left_wrist",  # 20
    "right_wrist",  # 21
]

SMPL_JOINT_INDEX = {
    name: i
    for i, name in enumerate(SMPL_JOINT_NAMES)
}

# Skeleton connectivity (parent_idx, child_idx)
SMPL_SKELETON = [
    (0, 1),
    (0, 2),
    (0, 3),  # pelvis -> hips, spine1
    (1, 4),
    (2, 5),  # hips -> knees
    (3, 6),  # spine1 -> spine2
    (4, 7),
    (5, 8),  # knees -> ankles
    (6, 9),  # spine2 -> spine3
    (7, 10),
    (8, 11),  # ankles -> feet
    (9, 12),
    (9, 13),
    (9, 14),  # spine3 -> neck, collars
    (12, 15),  # neck -> head
    (13, 16),
    (14, 17),  # collars -> shoulders
    (16, 18),
    (17, 19),  # shoulders -> elbows
    (18, 20),
    (19, 21),  # elbows -> wrists
]

# =============================================================================
# Abstract Base Class
# =============================================================================


class MotionModel(ABC):
    """
    Abstract base class for motion generation models.
    
    Subclasses implement different approaches:
    - MDM: Diffusion-based generation
    - DiP: Autoregressive diffusion
    - Agent: LLM with direct skeleton control
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: str = "cpu",
    ):
        self.model_path = model_path
        self.device = device

    @property
    @abstractmethod
    def name(self) -> str:
        """Model name identifier."""
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        duration: float = 6.0,
        seed: int = 42,
        **kwargs
    ) -> MotionData:
        """
        Generate motion from text prompt.
        
        Args:
            prompt: Text description of motion
            duration: Duration in seconds
            seed: Random seed for reproducibility
            
        Returns:
            MotionData with generated joint positions
        """
        pass
