"""
MyoSuite Integration - models/myosuite/

Musculoskeletal simulation with MuJoCo physics engine.

Available Models:
- myoHand: 23 joints, 39 muscles (dexterous hand manipulation)
- myoArm: Full arm with hand
- myoLeg: 16 DOF, 80 muscles (locomotion)
- myoSkeleton: Full body, 290 muscles

This module provides:
1. MyoSuiteWrapper - Gym-compatible interface for agent control
2. Skeleton extraction utilities
3. LLM agent integration (LLMController)
"""

from .llm_controller import (
    LLMController, MovementPlan, MovementSequence, MuscleCommand, MyoAgentDeps,
    run_myo_agent_sync
)
from .skeleton_utils import (
    convert_to_smpl_format, get_joint_positions, get_skeleton_points
)
from .wrapper import MyoSuiteWrapper, list_available_envs

__all__ = [
    # Wrapper
    "MyoSuiteWrapper",
    "list_available_envs",
    # Skeleton utils
    "get_skeleton_points",
    "get_joint_positions",
    "convert_to_smpl_format",
    # LLM Controller
    "LLMController",
    "run_myo_agent_sync",
    "MovementSequence",
    "MovementPlan",
    "MuscleCommand",
    "MyoAgentDeps",
]
