"""
DiP (Diffusion for Human Motion Prediction) - models/dip/

Autoregressive diffusion model for text-to-motion generation.
Paper: https://arxiv.org/abs/2310.05899

Architecture:
- Transformer decoder backbone
- DistilBERT text encoding
- 10 diffusion steps (faster than MDM)
- Autoregressive: context frames → prediction chunks

Key difference from MDM:
- Uses prefix motion for initialization (requires dataset)
- Generates motion autoregressively in chunks
- 5x faster inference (10 vs 50 steps)

NOTE: DiP requires HumanML3D dataset for prefix initialization.
"""

from .wrapper import DiPWrapper

__all__ = ["DiPWrapper"]
