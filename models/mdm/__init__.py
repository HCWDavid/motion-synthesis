"""
MDM (Motion Diffusion Model) - models/mdm/

Motion Diffusion Model for text-to-motion generation.
Paper: https://arxiv.org/abs/2209.14916

Architecture:
- Transformer encoder backbone
- CLIP text encoding
- 50 diffusion steps
- ~1.5 seconds per sample on GPU

This wrapper calls the original MDM code without modification.
"""

from .wrapper import MDMWrapper

__all__ = ["MDMWrapper"]
