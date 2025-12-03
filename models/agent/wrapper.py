"""
Agent Wrapper - Clean Python API matching other model wrappers.

This provides the same interface as MDMWrapper and DiPWrapper for easy comparison.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from ..base import MotionData, MotionModel
from .motion_agent import MotionDependencies, create_motion_sync


class AgentWrapper(MotionModel):
    """
    Wrapper for LLM Agent motion generation.
    
    Key characteristics:
    - LLM (GPT-4o) as motion planner
    - Direct joint angle specification
    - No training required
    - Fully interpretable output
    - Biomechanically correct arc motion
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,  # Not used, for API compatibility
        device: str = "cpu",
        llm_model: str = "openai:gpt-4o",
    ):
        super().__init__(model_path, device)
        self.llm_model = llm_model

    @property
    def name(self) -> str:
        return "agent"

    def generate(
        self,
        prompt: str,
        duration: float = 6.0,
        seed: int = 42,
        **kwargs
    ) -> MotionData:
        """
        Generate motion using LLM agent.
        
        Args:
            prompt: Text description of the motion
            duration: Suggested duration (agent may adjust based on motion)
            seed: Random seed (used for noise generation)
            **kwargs:
                - llm_model: Override the LLM model (e.g., "anthropic:claude-3-opus")
                - noise_level: Override noise amplitude
                
        Returns:
            MotionData with generated joint positions
        """
        # Set random seed for reproducible noise
        np.random.seed(seed)

        # Get custom model if provided
        model = kwargs.get("llm_model", self.llm_model)

        # Create motion using agent
        deps = MotionDependencies(fps=20)

        motion, plan = create_motion_sync(
            description=f"{prompt} (duration: about {duration} seconds)",
            model=model if model != self.llm_model else None,
            deps=deps,
        )

        return MotionData(
            joint_positions=motion,
            fps=20.0,
            num_joints=22,
            text_prompt=prompt,
            model_name=self.name,
            metadata={
                "architecture": "llm_agent",
                "llm_model": model,
                "plan_name": plan.name,
                "plan_description": plan.description,
                "reasoning": plan.reasoning,
                "num_keyframes": len(plan.keyframes),
                "noise_level": plan.noise_level,
                "smoothness": plan.smoothness,
            }
        )
