"""
Myo Agent - MyoSkeleton and MyoSuite based motion synthesis

This module provides LLM-based motion synthesis using:
- MyoSkeleton: Full-body kinematic model (80 bodies, 152 joints)
- MyoSuite: Musculoskeletal simulation with muscle actuation

Submodules:
- myoskeleton: Kinematic control via joint angles
- myosuite: Muscle-based control via MyoSuite environments
- controller: Direct motion plan generation
- tool_agent: Tool-based agent (LLM calls tools to build keyframes)
"""

from .controller import (
    PYDANTIC_AI_AVAILABLE, JointCommand, MotionPlan, MyoAgentController,
    PoseKeyframe
)
from .myoskeleton import MyoSkeletonWrapper
from .tool_agent import Keyframe, MotionSequence, MyoToolAgent, run_motion

__all__ = [
    # Controllers
    "MyoAgentController",
    "MyoToolAgent",
    # Wrapper
    "MyoSkeletonWrapper",
    # Data structures
    "MotionPlan",
    "PoseKeyframe",
    "JointCommand",
    "MotionSequence",
    "Keyframe",
    # Functions
    "run_motion",
    # Flags
    "PYDANTIC_AI_AVAILABLE",
]
