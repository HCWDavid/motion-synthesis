"""
Motion Generation Models.

This package contains different approaches to text-to-motion generation:

- mdm/      : Motion Diffusion Model (transformer encoder, 50 diffusion steps)
- dip/      : DiP autoregressive diffusion (transformer decoder, 10 steps)
- agent/    : LLM agent with direct skeleton control (interpretable, no training)
- myo_agent/: MyoSkeleton/MyoSuite based motion synthesis with biomechanics

All models output the same format: (T, 22, 3) joint positions at 20 FPS.
"""

from .base import SMPL_JOINT_NAMES, SMPL_SKELETON, MotionData, MotionModel

__all__ = [
    "MotionData",
    "MotionModel",
    "SMPL_JOINT_NAMES",
    "SMPL_SKELETON",
]
