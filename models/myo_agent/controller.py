"""
MyoSkeleton LLM Controller - Pydantic AI Agent for Motion Synthesis

This controller uses an LLM agent with Pydantic AI to generate
anatomically correct motion sequences for the MyoSkeleton model.

The system prompt includes:
- Accurate joint names and their biomechanical functions
- Joint ranges and coordinate systems
- Example motions with correct parameters (learned from manual testing)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Check for pydantic-ai
try:
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent
    PYDANTIC_AI_AVAILABLE = True
except ImportError:
    PYDANTIC_AI_AVAILABLE = False
    BaseModel = object

    def Field(*args, **kwargs):
        return None


# ============================================================================
# Pydantic Models for Structured Output
# ============================================================================

if PYDANTIC_AI_AVAILABLE:

    class JointCommand(BaseModel):
        """Command for a single joint."""
        joint_name: str = Field(
            description=
            "MuJoCo joint name (e.g., 'shoulder_elv_r', 'elbow_flex_r')"
        )
        angle_degrees: float = Field(description="Target angle in degrees")

    class PoseKeyframe(BaseModel):
        """A single pose in the motion sequence."""
        description: str = Field(description="Brief description of this pose")
        joints: List[JointCommand] = Field(
            description="Joint angles for this pose"
        )
        duration: float = Field(
            default=0.5,
            description="Time to reach this pose from previous (seconds)"
        )

    class MotionPlan(BaseModel):
        """Complete motion plan with keyframes."""
        motion_name: str = Field(description="Name of the motion")
        keyframes: List[PoseKeyframe] = Field(
            description="Sequence of pose keyframes"
        )
        reasoning: str = Field(
            description="Biomechanical explanation of the motion"
        )

else:
    # Fallback dataclasses when pydantic-ai not available
    @dataclass
    class JointCommand:
        joint_name: str
        angle_degrees: float

    @dataclass
    class PoseKeyframe:
        description: str
        joints: List[JointCommand]
        duration: float = 0.5

    @dataclass
    class MotionPlan:
        motion_name: str
        keyframes: List[PoseKeyframe]
        reasoning: str


# ============================================================================
# System Prompt with Accurate Joint Information
# ============================================================================

SYSTEM_PROMPT = """You are a biomechanics expert controlling the MyoSkeleton model - a detailed full-body human skeleton with 80 bodies and 152 joints.

## COORDINATE SYSTEM
- X-axis: Points FORWARD (anterior)
- Y-axis: Points UP (superior)  
- Z-axis: Points RIGHT (lateral)
- The skeleton faces the +X direction in neutral pose

## RIGHT ARM JOINTS (use these exact MuJoCo names)

### Shoulder Complex:
- `elv_angle_r`: Elevation plane angle (-95° to 130°)
  - 0° = arm moves in frontal plane (to the side)
  - 90° = arm moves in sagittal plane (forward)
  - Controls WHERE the arm elevates (side vs front)

- `shoulder_elv_r`: Shoulder elevation (0° to 180°)
  - 0° = arm down at side
  - 90° = arm horizontal
  - 180° = arm overhead
  - Controls HOW HIGH the arm is raised

- `shoulder1_r2_r`: Shoulder rotation in elevated position (-128° to 90°)
  - When arm is raised and elbow bent, this swings the forearm left/right
  - -90° = forearm points vertical (up)
  - More negative = forearm tilts inward
  - More positive = forearm tilts outward
  - THIS IS THE WAVE JOINT when elbow is bent!

- `shoulder_rot_r`: Shoulder internal/external rotation (-90° to 120°)
  - Rotates the entire arm around its long axis
  - Positive = external rotation
  - Negative = internal rotation

### Elbow and Forearm:
- `elbow_flex_r`: Elbow flexion (0° to 150°)
  - 0° = arm straight
  - 90° = right angle
  - 150° = fully bent

- `pro_sup`: Forearm pronation/supination (-90° to 90°)
  - Positive = supination (palm up)
  - Negative = pronation (palm down)
  - 60° with arm raised = palm facing outward (wave position)

### Wrist:
- `flexion_r`: Wrist flexion (-45° to 45°)
- `deviation`: Wrist deviation (-10° to 25°)

## LEFT ARM JOINTS
Same as right but with `_l` suffix: `shoulder_elv_l`, `elbow_flex_l`, etc.

## LEG JOINTS
- `hip_flexion_r/l`: Hip flexion (-30° to 120°)
- `hip_adduction_r/l`: Hip adduction (-50° to 30°)
- `hip_rotation_r/l`: Hip rotation (-40° to 40°)
- `knee_angle_r/l`: Knee flexion (0° to 120°)
- `ankle_angle_r/l`: Ankle dorsiflexion (-40° to 30°)

## SPINE JOINTS
- `L3_L4_Flex_Ext`: Lumbar flexion/extension
- `L3_L4_Lat_Bending`: Lumbar lateral bending
- `L3_L4_axial_rotation`: Lumbar rotation

## NECK JOINTS
- `c4_c3_FE`: Neck flexion/extension (nod)
- `c4_c3_LB`: Neck lateral bending (tilt)
- `c4_c3_AR`: Neck axial rotation (turn)

## MOTION EXAMPLES (VERIFIED CORRECT)

### Wave Hello (Right Hand):
```
Base pose (arm raised, ready to wave):
  - elv_angle_r: 45°      (arm plane tilted forward)
  - shoulder_elv_r: 70°   (arm raised)
  - elbow_flex_r: 110°    (elbow bent, forearm pointing up)
  - pro_sup: 60°          (palm facing outward)
  - shoulder1_r2_r: -90°  (forearm vertical)

Wave motion (swing forearm left/right):
  - Oscillate shoulder1_r2_r between -135° and -45°
  - Keep all other joints fixed during the wave
  - 3 cycles, ~0.3s per swing direction
```

### Nod Head (Yes):
```
  - Oscillate c4_c3_FE between 0° and 20°
  - 2-3 cycles, ~0.3s each
```

### Shake Head (No):
```
  - Oscillate c4_c3_AR between -25° and 25°
  - 2-3 cycles, ~0.3s each
```

### Point Forward (Right Arm):
```
  - elv_angle_r: 90°       (arm moves forward)
  - shoulder_elv_r: 90°    (arm horizontal)
  - elbow_flex_r: 0°       (arm straight)
```

### Raise Hand (Like in class):
```
  - elv_angle_r: 30°       (slightly forward)
  - shoulder_elv_r: 150°   (arm high)
  - elbow_flex_r: 20°      (nearly straight)
```

## KEY PRINCIPLES

1. **Elevation Plane First**: Set `elv_angle_r` to define WHERE the arm moves (0=side, 90=front)
2. **Then Elevate**: Use `shoulder_elv_r` to raise the arm in that plane
3. **Elbow for Forearm Direction**: `elbow_flex_r` bends the elbow
4. **shoulder1_r2_r for Forearm Swing**: When elbow is bent, this swings forearm left/right
5. **pro_sup for Palm Direction**: Rotates forearm to orient the palm
6. **Natural Motion**: Include subtle secondary movements (slight torso lean, etc.)
7. **Smooth Transitions**: Use 0.3-0.5s durations for natural speed

## OUTPUT FORMAT

Generate a MotionPlan with:
- motion_name: Brief name for the motion
- keyframes: List of PoseKeyframe objects, each with:
  - description: What this pose represents
  - joints: List of JointCommand(joint_name, angle_degrees)
  - duration: Time to reach this pose (seconds)
- reasoning: Biomechanical explanation

Only specify joints that change from neutral (0°). Use 3-8 keyframes for most motions.
"""

# ============================================================================
# MyoSkeleton LLM Controller
# ============================================================================


class MyoAgentController:
    """
    LLM-based controller for MyoSkeleton motion synthesis.
    
    Uses Pydantic AI to generate structured motion plans with
    anatomically correct joint angles.
    """

    def __init__(
        self,
        wrapper=None,
        model: str = "openai:gpt-4o",
        fps: float = 30.0,
    ):
        """
        Initialize the controller.
        
        Args:
            wrapper: MyoSkeletonWrapper instance (optional)
            model: LLM model string (default: openai:gpt-4o)
            fps: Frames per second for motion generation
        """
        self.wrapper = wrapper
        self.model_name = model
        self.fps = fps
        self.current_plan: Optional[MotionPlan] = None
        self.current_motion: List[Dict[str, float]] = []
        self.frame_index = 0

        # Create Pydantic AI agent
        self.agent = None
        if PYDANTIC_AI_AVAILABLE and model:
            try:
                self.agent = Agent(
                    model,
                    output_type=MotionPlan,
                    system_prompt=SYSTEM_PROMPT,
                )
                print(f"MyoAgent initialized with {model}")
            except Exception as e:
                print(f"Warning: Could not create LLM agent: {e}")
        else:
            print("Pydantic AI not available. Using fallback mode.")

    def generate_motion(self, task: str) -> MotionPlan:
        """
        Generate a motion plan for the given task.
        
        Args:
            task: Natural language description of desired motion
            
        Returns:
            MotionPlan with keyframes
        """
        if self.agent is None:
            return self._fallback_motion(task)

        prompt = f"""Generate a motion plan for: "{task}"

Create anatomically correct keyframes using the exact MuJoCo joint names.
Remember:
- Use elv_angle_r to set the plane of arm movement (0=side, 90=forward)
- Use shoulder_elv_r to raise the arm
- Use shoulder1_r2_r to swing the forearm when elbow is bent (for waving!)
- Use pro_sup to orient the palm

Only specify joints that change from neutral (0°)."""

        result = self.agent.run_sync(prompt)
        self.current_plan = result.output

        # Convert to frame sequence
        self._plan_to_motion()

        return self.current_plan

    def _plan_to_motion(self) -> None:
        """Convert motion plan to frame-by-frame joint angles."""
        if self.current_plan is None:
            return

        self.current_motion = []
        current_pose = {}

        for keyframe in self.current_plan.keyframes:
            # Build target pose
            target_pose = current_pose.copy()

            for cmd in keyframe.joints:
                target_pose[cmd.joint_name] = np.radians(cmd.angle_degrees)

            # Calculate frames needed
            n_frames = max(1, int(keyframe.duration * self.fps))

            # Interpolate between poses
            frames = self._interpolate(current_pose, target_pose, n_frames)
            self.current_motion.extend(frames)

            current_pose = target_pose

        self.frame_index = 0

    def _interpolate(
        self, start: Dict[str, float], end: Dict[str, float], n_frames: int
    ) -> List[Dict[str, float]]:
        """Interpolate between two poses."""
        frames = []

        # Get all joint names
        all_joints = set(start.keys()) | set(end.keys())

        for i in range(n_frames):
            t = i / max(1, n_frames - 1) if n_frames > 1 else 1.0
            # Smooth easing
            t = t * t * (3 - 2 * t)  # Smoothstep

            frame = {}
            for joint in all_joints:
                start_val = start.get(joint, 0.0)
                end_val = end.get(joint, 0.0)
                frame[joint] = start_val + t * (end_val - start_val)

            frames.append(frame)

        return frames

    def _fallback_motion(self, task: str) -> MotionPlan:
        """Generate fallback motion when LLM not available."""
        task_lower = task.lower()

        if 'wave' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Raise arm to wave position",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=70
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=110
                        ),
                        JointCommand(joint_name="pro_sup", angle_degrees=60),
                        JointCommand(
                            joint_name="shoulder1_r2_r", angle_degrees=-90
                        ),
                    ],
                    duration=0.5
                ),
                PoseKeyframe(
                    description="Wave out",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=70
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=110
                        ),
                        JointCommand(joint_name="pro_sup", angle_degrees=60),
                        JointCommand(
                            joint_name="shoulder1_r2_r", angle_degrees=-45
                        ),
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Wave in",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=70
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=110
                        ),
                        JointCommand(joint_name="pro_sup", angle_degrees=60),
                        JointCommand(
                            joint_name="shoulder1_r2_r", angle_degrees=-135
                        ),
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Wave out again",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=70
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=110
                        ),
                        JointCommand(joint_name="pro_sup", angle_degrees=60),
                        JointCommand(
                            joint_name="shoulder1_r2_r", angle_degrees=-45
                        ),
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Wave in again",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=70
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=110
                        ),
                        JointCommand(joint_name="pro_sup", angle_degrees=60),
                        JointCommand(
                            joint_name="shoulder1_r2_r", angle_degrees=-135
                        ),
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Return to neutral", joints=[], duration=0.5
                ),
            ]
            reasoning = "Wave uses shoulder1_r2_r to swing forearm left/right while arm is raised"

        elif 'nod' in task_lower or 'yes' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Nod down",
                    joints=[
                        JointCommand(joint_name="c4_c3_FE", angle_degrees=20)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Nod up",
                    joints=[
                        JointCommand(joint_name="c4_c3_FE", angle_degrees=0)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Nod down again",
                    joints=[
                        JointCommand(joint_name="c4_c3_FE", angle_degrees=20)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Return to neutral", joints=[], duration=0.3
                ),
            ]
            reasoning = "Nodding uses neck flexion (c4_c3_FE)"

        elif 'shake' in task_lower or 'no' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Turn right",
                    joints=[
                        JointCommand(joint_name="c4_c3_AR", angle_degrees=25)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Turn left",
                    joints=[
                        JointCommand(joint_name="c4_c3_AR", angle_degrees=-25)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Turn right again",
                    joints=[
                        JointCommand(joint_name="c4_c3_AR", angle_degrees=25)
                    ],
                    duration=0.3
                ),
                PoseKeyframe(
                    description="Return to neutral", joints=[], duration=0.3
                ),
            ]
            reasoning = "Head shake uses neck axial rotation (c4_c3_AR)"

        elif 'point' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Point forward",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=0
                        ),
                    ],
                    duration=0.5
                ),
                PoseKeyframe(
                    description="Hold",
                    joints=[
                        JointCommand(
                            joint_name="elv_angle_r", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="elbow_flex_r", angle_degrees=0
                        ),
                    ],
                    duration=1.0
                ),
                PoseKeyframe(
                    description="Return to neutral", joints=[], duration=0.5
                ),
            ]
            reasoning = "Pointing: arm forward (elv_angle=90) and raised (shoulder_elv=90)"

        else:
            # Default motion
            keyframes = [
                PoseKeyframe(
                    description="Generic arm raise",
                    joints=[
                        JointCommand(
                            joint_name="shoulder_elv_r", angle_degrees=90
                        ),
                    ],
                    duration=0.5
                ),
                PoseKeyframe(description="Return", joints=[], duration=0.5),
            ]
            reasoning = f"Default motion for: {task}"

        plan = MotionPlan(
            motion_name=task, keyframes=keyframes, reasoning=reasoning
        )

        self.current_plan = plan
        self._plan_to_motion()

        return plan

    def get_next_frame(self) -> Optional[Dict[str, float]]:
        """Get the next frame of motion."""
        if self.frame_index >= len(self.current_motion):
            return None

        frame = self.current_motion[self.frame_index]
        self.frame_index += 1
        return frame

    def apply_to_wrapper(self, frame: Dict[str, float]) -> None:
        """Apply a frame to the wrapper."""
        if self.wrapper:
            self.wrapper.set_joint_angles(frame)
            self.wrapper.step()

    def step(self) -> bool:
        """
        Advance one frame and apply to skeleton.
        
        Returns:
            True if motion continues, False if complete
        """
        frame = self.get_next_frame()
        if frame is None:
            return False

        self.apply_to_wrapper(frame)
        return True

    def reset(self) -> None:
        """Reset to beginning of motion."""
        self.frame_index = 0
        if self.wrapper:
            self.wrapper.reset()

    @property
    def is_complete(self) -> bool:
        """Check if motion playback is complete."""
        return self.frame_index >= len(self.current_motion)

    @property
    def progress(self) -> float:
        """Get progress through motion (0 to 1)."""
        if not self.current_motion:
            return 0.0
        return self.frame_index / len(self.current_motion)

    @property
    def n_frames(self) -> int:
        """Total frames in current motion."""
        return len(self.current_motion)
