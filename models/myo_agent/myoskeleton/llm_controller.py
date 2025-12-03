"""
LLM Controller for MyoSkeleton - Full Body Motion Synthesis

Uses an LLM agent to generate joint angle sequences for full-body
motion synthesis on the MyoSkeleton model.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

# Load environment variables from .env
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
            description="Name of the joint (use simplified names)"
        )
        angle_degrees: float = Field(description="Target angle in degrees")

    class PoseKeyframe(BaseModel):
        """A single pose keyframe."""
        description: str = Field(description="Brief description of this pose")
        joint_commands: List[JointCommand] = Field(
            description="Joint angles for this pose"
        )
        hold_duration: float = Field(
            description="How long to hold this pose (seconds)", default=0.5
        )

    class MotionPlan(BaseModel):
        """Complete motion plan with multiple keyframes."""
        motion_description: str = Field(
            description="Overall description of the motion"
        )
        keyframes: List[PoseKeyframe] = Field(
            description="Sequence of pose keyframes"
        )
        reasoning: str = Field(
            description="Biomechanical reasoning for this motion"
        )
else:
    # Fallback dataclasses
    @dataclass
    class JointCommand:
        joint_name: str
        angle_degrees: float

    @dataclass
    class PoseKeyframe:
        description: str
        joint_commands: List[JointCommand]
        hold_duration: float = 0.5

    @dataclass
    class MotionPlan:
        motion_description: str
        keyframes: List[PoseKeyframe]
        reasoning: str


# ============================================================================
# System Prompt for Motion Synthesis
# ============================================================================

SYSTEM_PROMPT = """You are a biomechanics expert and motion capture specialist controlling a full-body human skeleton.

## AVAILABLE JOINTS (use these exact names):

**Arms:**
- right/left_shoulder_elevation: Raise arm sideways (0=down, 90=horizontal, 180=overhead)
- right/left_shoulder_rotation: Rotate upper arm (positive=external rotation, negative=internal)
- right/left_elbow_flex: Bend elbow (0=straight, 90=right angle, 150=max)
- right/left_wrist_flex: Bend wrist up/down (positive=palm toward forearm, negative=back of hand toward forearm)
- right/left_wrist_deviation: Tilt hand side-to-side like windshield wiper (positive=thumb side up, negative=pinky side up)
- right/left_forearm_rotation: Rotate forearm (positive=palm up/supination, negative=palm down/pronation)

**Legs:**
- right/left_hip_flex: Lift leg forward (0=standing, 90=sitting, -30=leg back)
- right/left_hip_adduction: Move leg inward/outward (positive=inward)
- right/left_knee_flex: Bend knee (0=straight, 90=right angle)
- right/left_ankle_flex: Point/flex foot (positive=toes up, negative=toes down)

**Spine & Neck:**
- lumbar_flex: Bend torso forward/back (positive=forward, negative=backward)
- lumbar_bend: Bend torso sideways (positive=right, negative=left)
- lumbar_twist: Rotate torso (positive=twist right)
- neck_flex: Nod head (positive=look down, negative=look up)
- neck_bend: Tilt head sideways
- neck_twist: Turn head left/right (positive=turn right)

## MOTION EXAMPLES (learn from these):

**Waving hello (friendly wave):**
1. Raise upper arm ~45° forward and slightly to the side: shoulder_elevation=45, shoulder_rotation=-30 (tilted forward)
2. Bend elbow 90° so forearm points UP (hand is vertical): elbow_flex=90
3. The WAVE motion is FOREARM ROTATION (rotating forearm so palm faces forward then toward you)
4. Alternate forearm_rotation between -45 (palm forward) and +45 (palm toward face), 2-3 cycles
5. Keep shoulder and elbow steady, only the FOREARM ROTATES (like turning a doorknob)
6. Example: forearm_rotation=-45, then +45, then -45, then +45, then 0

**Walking gait cycle:**
1. Right leg forward: right_hip_flex=30, right_knee_flex=15, left_hip_flex=-15
2. Opposite arm swing: left_shoulder_elevation=20, right_shoulder_elevation=-10
3. Alternate sides smoothly

**Pointing:**
1. Raise arm forward: shoulder_elevation=90, shoulder_rotation=0
2. Straighten elbow: elbow_flex=0
3. Can add slight lean with lumbar_bend

**Nodding yes:**
1. Tilt head down: neck_flex=15
2. Return to neutral: neck_flex=0
3. Repeat 2-3 times

**Shaking head no:**
1. Turn head right: neck_twist=25
2. Turn head left: neck_twist=-25
3. Repeat smoothly

## KEY PRINCIPLES:
1. Natural motions involve MULTIPLE joints working together
2. WAVING = raise arm 45° forward, elbow bent 90° (forearm vertical), then FOREARM ROTATION (palm forward/back)
3. Walking requires opposite arm-leg coordination
4. Include subtle secondary motions (slight torso lean, head movement)
5. Use 3-8 keyframes for most motions
6. Hold durations: fast motions=0.2-0.3s, slow motions=0.5-1.0s

Generate keyframes that create REALISTIC human motion."""

# ============================================================================
# LLM Controller
# ============================================================================


class SkeletonLLMController:
    """
    LLM-based controller for MyoSkeleton motion synthesis.
    
    Uses Pydantic AI to generate structured motion plans that are
    converted to joint angle sequences.
    """

    def __init__(
        self,
        wrapper,  # MyoSkeletonWrapper
        model: Optional[str] = None,
        fps: float = 30.0,
    ):
        """
        Initialize the controller.
        
        Args:
            wrapper: MyoSkeletonWrapper instance
            model: LLM model string (default: openai:gpt-4o)
            fps: Frames per second for motion generation
        """
        self.wrapper = wrapper
        self.fps = fps
        self.current_plan: Optional[MotionPlan] = None
        self.current_motion: List[Dict[str, float]] = []
        self.frame_index = 0

        # Determine model
        self.model_name = model

        # Create agent if pydantic-ai available AND model specified
        self.agent = None
        if model is not None and PYDANTIC_AI_AVAILABLE:
            try:
                self.agent = Agent(
                    model,
                    output_type=MotionPlan,
                    system_prompt=SYSTEM_PROMPT,
                )
            except Exception as e:
                print(f"Warning: Could not create LLM agent: {e}")
                print("Using fallback mode.")
        elif model is None:
            print("No LLM model specified. Using fallback mode.")

    def generate_motion(self, task: str) -> MotionPlan:
        """
        Generate a motion plan for the given task.
        
        Args:
            task: Natural language description of desired motion
            
        Returns:
            MotionPlan with keyframes
        """
        if self.agent is None:
            # Fallback: return a simple demo motion
            return self._fallback_motion(task)

        # Add context about current pose
        current_pose = self._get_current_pose_description()
        prompt = f"""Generate a motion plan for: "{task}"

Current pose: {current_pose}

Create a sequence of 2-5 keyframes that smoothly execute this motion.
Only specify joints that need to change from neutral (0 degrees).
Consider biomechanical constraints and natural movement."""

        # Run agent synchronously
        result = self.agent.run_sync(prompt)
        self.current_plan = result.output

        # Convert to motion sequence
        self._plan_to_motion()

        return self.current_plan

    def _get_current_pose_description(self) -> str:
        """Get a brief description of current pose."""
        # Check a few key joints
        key_joints = [
            'right_elbow_flex', 'left_elbow_flex', 'right_hip_flex',
            'left_hip_flex', 'lumbar_flex'
        ]

        parts = []
        for name in key_joints:
            try:
                angle = np.degrees(self.wrapper.get_joint_angle(name))
                if abs(angle) > 5:  # Only mention non-neutral joints
                    parts.append(f"{name}={angle:.0f}°")
            except:
                pass

        return ", ".join(parts) if parts else "neutral standing pose"

    def _fallback_motion(self, task: str) -> MotionPlan:
        """Generate a simple fallback motion without LLM."""
        task_lower = task.lower()

        if 'wave' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Raise right arm",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=120
                        ),
                        JointCommand(
                            joint_name="right_elbow_flex", angle_degrees=90
                        ),
                    ],
                    hold_duration=0.3
                ),
                PoseKeyframe(
                    description="Wave right",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=120
                        ),
                        JointCommand(
                            joint_name="right_elbow_flex", angle_degrees=60
                        ),
                        JointCommand(
                            joint_name="right_wrist_flex", angle_degrees=30
                        ),
                    ],
                    hold_duration=0.2
                ),
                PoseKeyframe(
                    description="Wave left",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=120
                        ),
                        JointCommand(
                            joint_name="right_elbow_flex", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="right_wrist_flex", angle_degrees=-30
                        ),
                    ],
                    hold_duration=0.2
                ),
                PoseKeyframe(
                    description="Return to neutral",
                    joint_commands=[],
                    hold_duration=0.3
                ),
            ]
            reasoning = "Waving involves raising arm and oscillating at wrist/elbow"

        elif 'walk' in task_lower or 'step' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Right leg forward",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_hip_flex", angle_degrees=30
                        ),
                        JointCommand(
                            joint_name="right_knee_flex", angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="left_hip_flex", angle_degrees=-15
                        ),
                        JointCommand(
                            joint_name="left_shoulder_elevation",
                            angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=-10
                        ),
                    ],
                    hold_duration=0.4
                ),
                PoseKeyframe(
                    description="Left leg forward",
                    joint_commands=[
                        JointCommand(
                            joint_name="left_hip_flex", angle_degrees=30
                        ),
                        JointCommand(
                            joint_name="left_knee_flex", angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="right_hip_flex", angle_degrees=-15
                        ),
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="left_shoulder_elevation",
                            angle_degrees=-10
                        ),
                    ],
                    hold_duration=0.4
                ),
            ]
            reasoning = "Walking involves alternating leg motion with opposite arm swing"

        elif 'raise' in task_lower and 'arm' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Raise both arms",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=150
                        ),
                        JointCommand(
                            joint_name="left_shoulder_elevation",
                            angle_degrees=150
                        ),
                    ],
                    hold_duration=1.0
                ),
                PoseKeyframe(
                    description="Return to neutral",
                    joint_commands=[],
                    hold_duration=0.5
                ),
            ]
            reasoning = "Raising arms involves shoulder elevation"

        elif 'squat' in task_lower or 'sit' in task_lower:
            keyframes = [
                PoseKeyframe(
                    description="Squat down",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_hip_flex", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="left_hip_flex", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="right_knee_flex", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="left_knee_flex", angle_degrees=90
                        ),
                        JointCommand(
                            joint_name="right_ankle_flex", angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="left_ankle_flex", angle_degrees=20
                        ),
                        JointCommand(
                            joint_name="lumbar_flex", angle_degrees=20
                        ),
                    ],
                    hold_duration=1.0
                ),
                PoseKeyframe(
                    description="Stand up",
                    joint_commands=[],
                    hold_duration=0.5
                ),
            ]
            reasoning = "Squatting requires hip and knee flexion with forward lean"

        else:
            # Default: simple arm motion
            keyframes = [
                PoseKeyframe(
                    description="Move to pose",
                    joint_commands=[
                        JointCommand(
                            joint_name="right_shoulder_elevation",
                            angle_degrees=45
                        ),
                        JointCommand(
                            joint_name="right_elbow_flex", angle_degrees=45
                        ),
                    ],
                    hold_duration=1.0
                ),
                PoseKeyframe(
                    description="Return", joint_commands=[], hold_duration=0.5
                ),
            ]
            reasoning = f"Default motion for: {task}"

        plan = MotionPlan(
            motion_description=task, keyframes=keyframes, reasoning=reasoning
        )

        self.current_plan = plan
        self._plan_to_motion()

        return plan

    def _plan_to_motion(self):
        """Convert motion plan to frame-by-frame joint angles."""
        if self.current_plan is None:
            return

        from .wrapper import interpolate_poses

        self.current_motion = []

        # Start from current pose (or neutral)
        current_pose = {}

        for keyframe in self.current_plan.keyframes:
            # Build target pose
            target_pose = current_pose.copy()

            for cmd in keyframe.joint_commands:
                target_pose[cmd.joint_name] = np.radians(cmd.angle_degrees)

            # If empty keyframe, return to neutral
            if not keyframe.joint_commands:
                target_pose = {}

            # Calculate frames needed
            n_frames = max(1, int(keyframe.hold_duration * self.fps))

            # Interpolate
            frames = interpolate_poses(current_pose, target_pose, n_frames)
            self.current_motion.extend(frames)

            current_pose = target_pose

        self.frame_index = 0

    def get_next_frame(self) -> Optional[Dict[str, float]]:
        """Get the next frame of motion."""
        if not self.current_motion:
            return None

        if self.frame_index >= len(self.current_motion):
            return None

        frame = self.current_motion[self.frame_index]
        self.frame_index += 1
        return frame

    def apply_frame(self, frame: Dict[str, float]):
        """Apply a frame to the wrapper."""
        self.wrapper.set_joint_angles(frame)

    def step(self) -> bool:
        """
        Advance one frame and apply to skeleton.
        
        Returns:
            True if motion continues, False if complete
        """
        frame = self.get_next_frame()
        if frame is None:
            return False

        self.apply_frame(frame)
        return True

    def reset(self):
        """Reset motion to beginning."""
        self.frame_index = 0
        self.wrapper.reset()

    @property
    def is_complete(self) -> bool:
        """Check if motion is complete."""
        return self.frame_index >= len(self.current_motion)

    @property
    def progress(self) -> float:
        """Get motion progress (0 to 1)."""
        if not self.current_motion:
            return 0.0
        return self.frame_index / len(self.current_motion)

    @property
    def n_frames(self) -> int:
        """Total number of frames in current motion."""
        return len(self.current_motion)
