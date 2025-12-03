"""
Agent Motion Model - models/agent/

LLM-based motion generation with direct skeleton control.

Architecture:
- LLM (GPT-4o by default) as motion planner
- Pydantic AI for structured output
- Direct joint angle specification (no training required)
- Biomechanical arc motion for natural movements

Key advantages:
- Fully interpretable: see exactly what angles the agent chose
- No training required: works out of the box
- Anatomically correct: proper arc motion, not linear interpolation
- Human-like: micro-noise and breathing added for realism
"""

from .motion_agent import (
    ArmPoseSpec, KeyframeSpec, MotionDependencies, MotionPlan,
    create_motion_sync, motion_agent
)
from .skeleton import (
    JOINT_NAMES, SKELETON_EDGES, SkeletonPose, get_neutral_standing_pose
)
from .wrapper import AgentWrapper

__all__ = [
    "AgentWrapper",
    "create_motion_sync",
    "MotionPlan",
    "ArmPoseSpec",
    "KeyframeSpec",
    "MotionDependencies",
    "motion_agent",
    "SkeletonPose",
    "get_neutral_standing_pose",
    "JOINT_NAMES",
    "SKELETON_EDGES",
]
