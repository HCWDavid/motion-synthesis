"""
LLM Agent Controller for MyoSuite.

Connects Pydantic AI agents to MyoSuite musculoskeletal simulation.
The agent observes skeleton state and outputs muscle activations.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

# Load environment variables
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

# =============================================================================
# Output Models
# =============================================================================


class MuscleCommand(BaseModel):
    """Command for a single muscle."""
    muscle_name: str = Field(description="Name of the muscle to activate")
    activation: float = Field(
        ge=0.0,
        le=1.0,
        description="Activation level (0=relaxed, 1=max contraction)"
    )


class MovementPlan(BaseModel):
    """Plan for executing a movement."""
    description: str = Field(description="What this movement will do")
    muscle_commands: List[MuscleCommand] = Field(
        description="List of muscle activations to execute"
    )
    hold_duration: float = Field(
        default=0.1, description="How long to hold this activation (seconds)"
    )
    reasoning: str = Field(
        description="Biomechanical reasoning for these muscle choices"
    )


class MovementSequence(BaseModel):
    """Sequence of movements for a task."""
    task_description: str = Field(description="The task being performed")
    movements: List[MovementPlan] = Field(
        description="Ordered list of movement phases"
    )
    total_duration: float = Field(description="Estimated total duration")


# =============================================================================
# Agent Dependencies
# =============================================================================


@dataclass
class MyoAgentDeps:
    """Dependencies for the MyoSuite agent."""

    env_name: str = "hand_pose"
    muscle_names: List[str] = None
    joint_names: List[str] = None
    body_names: List[str] = None
    current_observation: np.ndarray = None
    current_joint_angles: Dict[str, float] = None

    def __post_init__(self):
        if self.muscle_names is None:
            self.muscle_names = []
        if self.joint_names is None:
            self.joint_names = []
        if self.body_names is None:
            self.body_names = []


# =============================================================================
# System Prompt
# =============================================================================

SYSTEM_PROMPT = """You are a biomechanics expert controlling a musculoskeletal simulation.
You understand muscle anatomy and how to coordinate muscle activations to produce movements.

## Your Task
Given a movement description, you output muscle activation commands that will produce
the desired motion in the simulation.

## Key Principles

1. **Muscle Coordination**: Most movements require coordinated activation of multiple muscles.
   - Agonist muscles produce the primary movement
   - Antagonist muscles control the movement and provide stability
   - Synergist muscles assist the primary movement

2. **Activation Levels**:
   - 0.0 = fully relaxed
   - 0.3-0.5 = light/moderate activation (most movements)
   - 0.7-0.9 = strong activation (against resistance)
   - 1.0 = maximum contraction (rarely needed)

3. **Movement Phases**: Complex movements have phases:
   - Preparation: stabilize joints
   - Execution: primary movement muscles
   - Completion: decelerate and stabilize

## Available Tools
- Use get_muscle_info() to see available muscles and their functions
- Use get_current_state() to see current joint angles and positions
- Use preview_activation() to estimate the effect of a muscle pattern

## Output Format
Provide a MovementSequence with clear phases and muscle commands.
Each muscle command should specify the muscle name exactly as provided.
"""

# =============================================================================
# Agent Definition
# =============================================================================

myo_agent = Agent(
    'openai:gpt-4o',
    deps_type=MyoAgentDeps,
    output_type=MovementSequence,
    instructions=SYSTEM_PROMPT,
)


@myo_agent.tool
def get_muscle_info(ctx: RunContext[MyoAgentDeps]) -> Dict[str, Any]:
    """
    Get information about available muscles in the current model.
    
    Returns muscle names and their general functions.
    """
    muscles = ctx.deps.muscle_names

    # Basic muscle function mapping (can be expanded)
    muscle_info = {}
    for muscle in muscles:
        muscle_lower = muscle.lower()

        # Determine function from name
        if "flex" in muscle_lower:
            function = "flexion"
        elif "ext" in muscle_lower:
            function = "extension"
        elif "abd" in muscle_lower:
            function = "abduction"
        elif "add" in muscle_lower:
            function = "adduction"
        elif "pron" in muscle_lower:
            function = "pronation"
        elif "sup" in muscle_lower:
            function = "supination"
        else:
            function = "complex"

        muscle_info[muscle] = {
            "name": muscle,
            "likely_function": function
        }

    return {
        "n_muscles": len(muscles),
        "muscles": muscle_info,
        "muscle_names": muscles,
    }


@myo_agent.tool
def get_current_state(ctx: RunContext[MyoAgentDeps]) -> Dict[str, Any]:
    """
    Get the current state of the skeleton.
    
    Returns joint angles and body positions.
    """
    return {
        "joint_angles": ctx.deps.current_joint_angles or {},
        "joints_available": ctx.deps.joint_names,
        "bodies_available": ctx.deps.body_names,
    }


@myo_agent.tool
def preview_activation(
    ctx: RunContext[MyoAgentDeps], muscle_pattern: Dict[str, float]
) -> Dict[str, str]:
    """
    Preview the expected effect of a muscle activation pattern.
    
    Args:
        muscle_pattern: Dict mapping muscle names to activation levels
        
    Returns estimated effect on joints.
    """
    effects = []

    for muscle, activation in muscle_pattern.items():
        muscle_lower = muscle.lower()

        if activation < 0.1:
            continue

        strength = "light" if activation < 0.4 else "moderate" if activation < 0.7 else "strong"

        if "flex" in muscle_lower:
            effects.append(f"{strength} flexion from {muscle}")
        elif "ext" in muscle_lower:
            effects.append(f"{strength} extension from {muscle}")
        elif "abd" in muscle_lower:
            effects.append(f"{strength} abduction from {muscle}")
        else:
            effects.append(f"{strength} activation of {muscle}")

    return {
        "expected_effects":
        effects,
        "note":
        "These are estimates - actual motion depends on current pose and physics"
    }


# =============================================================================
# Controller Functions
# =============================================================================


def create_action_from_commands(
    commands: List[MuscleCommand],
    muscle_names: List[str],
    default_activation: float = 0.0
) -> np.ndarray:
    """
    Convert muscle commands to action array for the environment.
    
    Args:
        commands: List of MuscleCommand from the agent
        muscle_names: Ordered list of muscle names from environment
        default_activation: Activation for unspecified muscles
        
    Returns:
        Action array compatible with env.step()
    """
    action = np.full(len(muscle_names), default_activation)

    name_to_idx = {
        name: i
        for i, name in enumerate(muscle_names)
    }

    for cmd in commands:
        # Try exact match first
        if cmd.muscle_name in name_to_idx:
            action[name_to_idx[cmd.muscle_name]] = cmd.activation
        else:
            # Try partial match
            for name, idx in name_to_idx.items():
                if cmd.muscle_name.lower() in name.lower():
                    action[idx] = cmd.activation
                    break

    return action


async def run_myo_agent(
    task_description: str,
    deps: MyoAgentDeps,
    model: str = None,
) -> MovementSequence:
    """
    Run the agent to generate a movement plan.
    
    Args:
        task_description: Natural language description of desired movement
        deps: Agent dependencies with environment info
        model: Optional model override
        
    Returns:
        MovementSequence with muscle commands
    """
    agent = myo_agent
    if model:
        agent = agent.override(model=model)

    result = await agent.run(task_description, deps=deps)
    return result.output


def run_myo_agent_sync(
    task_description: str,
    deps: MyoAgentDeps,
    model: str = None,
) -> MovementSequence:
    """Synchronous version of run_myo_agent."""
    agent = myo_agent
    if model:
        agent = agent.override(model=model)

    result = agent.run_sync(task_description, deps=deps)
    return result.output


# =============================================================================
# High-Level Controller
# =============================================================================


class LLMController:
    """
    Controller that uses LLM agent to generate muscle commands.
    
    Usage:
        controller = LLMController(env)
        obs = env.reset()
        
        # Get movement plan
        controller.set_task("flex the index finger")
        
        # Run simulation
        for _ in range(1000):
            action = controller.get_action(obs)
            obs, reward, done, _, _ = env.step(action)
    """

    def __init__(self, env, model: str = None):
        """
        Initialize LLM controller.
        
        Args:
            env: MyoSuite Gym environment
            model: LLM model to use (default: gpt-4o)
        """
        self.env = env
        self.model = model

        # Extract environment info
        sim = env.unwrapped.sim

        self.muscle_names = [
            sim.model.actuator(i).name for i in range(sim.model.nu)
        ]
        self.joint_names = [
            sim.model.joint(i).name for i in range(sim.model.njnt)
        ]
        self.body_names = [
            sim.model.body(i).name for i in range(sim.model.nbody)
        ]

        # Current state
        self.current_plan: MovementSequence = None
        self.current_phase_idx = 0
        self.phase_steps = 0

    def set_task(self, task_description: str):
        """
        Set a new task and generate movement plan.
        
        Args:
            task_description: Natural language description of task
        """
        # Create dependencies
        deps = MyoAgentDeps(
            env_name=self.env.spec.id if self.env.spec else "unknown",
            muscle_names=self.muscle_names,
            joint_names=self.joint_names,
            body_names=self.body_names,
        )

        # Get current state
        sim = self.env.unwrapped.sim
        deps.current_joint_angles = {
            self.joint_names[i]:
            float(sim.data.qpos[sim.model.joint(i).qposadr])
            for i in range(len(self.joint_names))
        }

        # Run agent
        self.current_plan = run_myo_agent_sync(
            task_description, deps, self.model
        )
        self.current_phase_idx = 0
        self.phase_steps = 0

        print(f"Generated plan: {self.current_plan.task_description}")
        print(f"  Phases: {len(self.current_plan.movements)}")
        print(f"  Duration: {self.current_plan.total_duration}s")

    def get_action(self, observation: np.ndarray) -> np.ndarray:
        """
        Get action for current observation.
        
        Args:
            observation: Environment observation
            
        Returns:
            Action array (muscle activations)
        """
        if self.current_plan is None or self.current_phase_idx >= len(
            self.current_plan.movements
        ):
            # No plan or plan complete - return zeros
            return np.zeros(len(self.muscle_names))

        # Get current phase
        phase = self.current_plan.movements[self.current_phase_idx]

        # Check if phase duration exceeded
        sim = self.env.unwrapped.sim
        dt = sim.model.opt.timestep
        frame_skip = self.env.unwrapped.frame_skip if hasattr(
            self.env.unwrapped, 'frame_skip'
        ) else 1
        env_dt = dt * frame_skip

        phase_time = self.phase_steps * env_dt

        if phase_time >= phase.hold_duration:
            # Move to next phase
            self.current_phase_idx += 1
            self.phase_steps = 0

            if self.current_phase_idx >= len(self.current_plan.movements):
                return np.zeros(len(self.muscle_names))

            phase = self.current_plan.movements[self.current_phase_idx]

        # Convert commands to action
        action = create_action_from_commands(
            phase.muscle_commands, self.muscle_names
        )

        self.phase_steps += 1

        return action
