"""
MyoSuite Wrapper - Clean Python API for musculoskeletal simulation.

Provides Gym-compatible interface for agent-based control of humanoid models.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
    import myosuite
    HAS_MYOSUITE = True
except ImportError:
    HAS_MYOSUITE = False
    gym = None

from ..base import MotionData, MotionModel

# Available MyoSuite environments (updated for myosuite 2.x)
MYOSUITE_ENVS = {
    # Hand environments
    "hand_pose": "myoHandPoseFixed-v0",
    "hand_reach": "myoHandReachFixed-v0",
    "hand_key": "myoHandKeyTurnFixed-v0",
    "hand_obj_hold": "myoHandObjHoldFixed-v0",
    "hand_pen": "myoHandPenTwirlFixed-v0",

    # Arm environments
    "elbow": "myoElbowPose1D6MRandom-v0",
    "elbow_fixed": "myoElbowPose1D6MFixed-v0",
    "arm_reach": "myoArmReachFixed-v0",

    # Leg environments
    "leg_walk": "myoLegWalk-v0",
    "leg_stand": "myoLegStandRandom-v0",
    "leg_hilly": "myoLegHillyTerrainWalk-v0",

    # Finger environments
    "finger_pose": "myoFingerPoseFixed-v0",
    "finger_reach": "myoFingerReachFixed-v0",
}


class MyoSuiteWrapper(MotionModel):
    """
    Wrapper for MyoSuite musculoskeletal simulation.

    Key characteristics:
    - MuJoCo physics engine
    - Realistic muscle-tendon dynamics
    - Gym-compatible API for RL/agents
    - Full body, arm, hand, and leg models
    """

    def __init__(
        self,
        env_name: str = "hand_pose",
        visualize: bool = False,
        model_path: Optional[Path] = None,
        device: str = "cpu",
    ):
        """
        Initialize MyoSuite environment.
        
        Args:
            env_name: Environment name (see MYOSUITE_ENVS) or full gym ID
            visualize: Whether to render visualization
            model_path: Not used (for API compatibility)
            device: Not used (MyoSuite uses CPU)
        """
        super().__init__(model_path, device)

        if not HAS_MYOSUITE:
            raise ImportError(
                "MyoSuite not installed. Install with: pip install myosuite"
            )

        # Resolve environment name
        if env_name in MYOSUITE_ENVS:
            self.env_id = MYOSUITE_ENVS[env_name]
        else:
            self.env_id = env_name

        self.visualize = visualize
        self.env = None
        self._initialized = False

    @property
    def name(self) -> str:
        return "myosuite"

    def _ensure_env(self):
        """Lazily initialize environment."""
        if self.env is None:
            render_mode = "human" if self.visualize else None
            self.env = gym.make(self.env_id, render_mode=render_mode)
            self._initialized = True

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment."""
        self._ensure_env()
        if seed is not None:
            return self.env.reset(seed=seed)
        return self.env.reset()

    def step(self,
             action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take a step in the environment.
        
        Args:
            action: Muscle activations (0-1 for each muscle)
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self._ensure_env()
        return self.env.step(action)

    def get_skeleton_points(self) -> Dict[str, np.ndarray]:
        """
        Get current positions of all body segments.
        
        Returns:
            Dictionary mapping body names to 3D positions
        """
        self._ensure_env()

        model = self.env.unwrapped.sim.model
        data = self.env.unwrapped.sim.data

        points = {}
        for i in range(model.nbody):
            name = model.body(i).name
            pos = data.body(i).xpos.copy()
            points[name] = pos

        return points

    def get_joint_positions(self) -> Dict[str, float]:
        """
        Get current joint angles.
        
        Returns:
            Dictionary mapping joint names to angles (radians)
        """
        self._ensure_env()

        model = self.env.unwrapped.sim.model
        data = self.env.unwrapped.sim.data

        joints = {}
        for i in range(model.njnt):
            name = model.joint(i).name
            qpos_idx = model.joint(i).qposadr
            joints[name] = data.qpos[qpos_idx]

        return joints

    def get_muscle_activations(self) -> Dict[str, float]:
        """
        Get current muscle activation levels.
        
        Returns:
            Dictionary mapping muscle names to activations (0-1)
        """
        self._ensure_env()

        model = self.env.unwrapped.sim.model
        data = self.env.unwrapped.sim.data

        muscles = {}
        for i in range(model.nu):  # Number of actuators
            name = model.actuator(i).name
            muscles[name] = data.act[i] if i < len(data.act) else 0.0

        return muscles

    @property
    def action_space(self):
        """Get the action space (muscle activations)."""
        self._ensure_env()
        return self.env.action_space

    @property
    def observation_space(self):
        """Get the observation space."""
        self._ensure_env()
        return self.env.observation_space

    def generate(
        self,
        prompt: str,
        duration: float = 6.0,
        seed: int = 42,
        **kwargs
    ) -> MotionData:
        """
        Generate motion by running simulation.
        
        This runs the environment with random actions (or provided controller).
        For agent-controlled generation, use step() directly.
        
        Args:
            prompt: Not used (for API compatibility)
            duration: Duration in seconds
            seed: Random seed
            **kwargs:
                - controller: Callable that takes obs and returns action
                - fps: Frames per second for output (default 20)
                
        Returns:
            MotionData with recorded joint positions
        """
        self._ensure_env()

        controller = kwargs.get("controller", None)
        fps = kwargs.get("fps", 20)

        # Calculate steps based on environment timestep
        sim_dt = self.env.unwrapped.sim.model.opt.timestep
        frame_skip = self.env.unwrapped.frame_skip if hasattr(
            self.env.unwrapped, 'frame_skip'
        ) else 1
        env_dt = sim_dt * frame_skip

        total_steps = int(duration / env_dt)
        record_interval = max(1, int(1.0 / (fps * env_dt)))

        # Record motion
        obs, _ = self.reset(seed=seed)
        recorded_points = []

        for step in range(total_steps):
            # Get action
            if controller is not None:
                action = controller(obs)
            else:
                action = self.action_space.sample()

            # Step environment
            obs, reward, terminated, truncated, info = self.step(action)

            # Record skeleton points periodically
            if step % record_interval == 0:
                points = self.get_skeleton_points()
                # Convert to array (T, N_bodies, 3)
                point_array = np.array(
                    [points[k] for k in sorted(points.keys())]
                )
                recorded_points.append(point_array)

            if terminated or truncated:
                break

        # Stack into motion array
        motion = np.array(recorded_points)  # (T, N_bodies, 3)

        return MotionData(
            joint_positions=motion,
            fps=fps,
            num_joints=motion.shape[1] if len(motion) > 0 else 0,
            text_prompt=prompt,
            model_name=self.name,
            metadata={
                "env_id": self.env_id,
                "body_names": sorted(self.get_skeleton_points().keys()),
                "n_muscles": self.env.unwrapped.sim.model.nu,
            }
        )

    def close(self):
        """Close the environment."""
        if self.env is not None:
            self.env.close()
            self.env = None

    def __del__(self):
        self.close()


def list_available_envs() -> Dict[str, str]:
    """List all available MyoSuite environments."""
    return MYOSUITE_ENVS.copy()
