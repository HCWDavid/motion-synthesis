# Motion Synthesis Pipeline (MDM Fork)

This is a fork of [Motion Diffusion Model (MDM)](https://github.com/GuyTevet/motion-diffusion-model) extended with:

- **Multiple Models** - MDM, DiP, and LLM Agent approaches
- **LLM Agent** - GPT-4 directly controls skeleton joints (no training required)
- **IMU Simulation** - Generate virtual accelerometer/gyroscope data from motion
- **Clean Python API** - Simple interface for text-to-motion generation

## Project Structure

```
motion-synthesis/
├── models/                   # ← OUR MODEL WRAPPERS
│   ├── base.py               # Base classes (MotionData, MotionModel)
│   ├── mdm/                  # MDM wrapper (diffusion, 50 steps)
│   ├── dip/                  # DiP wrapper (autoregressive, 10 steps)
│   └── agent/                # LLM Agent (direct skeleton control)
│
├── model/                    # ← ORIGINAL MDM NEURAL NETWORKS
├── sample/                   # ← ORIGINAL MDM SAMPLING CODE
├── diffusion/
├── data_loaders/
├── train/
├── eval/
├── save/                     # Model checkpoints
│
├── main.py                   # Unified CLI for all models
└── agent_cli.py              # Agent-specific CLI
```

## Quick Start

```bash
# 1. Setup conda environment
conda activate mdm

# 2. Generate motion with MDM
python main.py --prompt "a person walks forward" --model mdm

# 3. Generate motion with DiP (faster)
python main.py --prompt "a person walks forward" --model dip

# 4. Generate motion with LLM Agent (interpretable)
python main.py --prompt "right shoulder abduction to 90 degrees" --model agent

# 5. Generate with all models and compare
python main.py --prompt "a person waves" --model all --visualize

# 6. MyoSuite: LLM agent controlling musculoskeletal simulation
python myosuite_demo.py --task "flex the elbow" --visualize
```

## Available Models

| Model | Architecture | Speed | Notes | Status |
| ----- | ------------ | ----- | ----- | ------ |
| MDM   | Transformer encoder + CLIP | ~1.5s | 50 diffusion steps | ✅ Working |
| DiP   | Transformer decoder + DistilBERT | ~0.1s | 10 steps, autoregressive | ⚠️ Needs HumanML3D |
| Agent | LLM (GPT-4o) + direct skeleton | ~2s | No training, interpretable | ✅ Working |
| MyoSuite | LLM + MuJoCo muscles | Realtime | Realistic muscle dynamics | ✅ Working |

### MyoSuite Integration

Control musculoskeletal models with realistic muscle-tendon dynamics:

```python
from models.myosuite import MyoSuiteWrapper, LLMController

# Create environment (elbow, hand, leg, etc.)
env = MyoSuiteWrapper(env_name='elbow', visualize=True)
obs, _ = env.reset()

# Create LLM controller
controller = LLMController(env.env)
controller.set_task("flex the elbow to 90 degrees")

# Run simulation
for _ in range(1000):
    action = controller.get_action(obs)
    obs, reward, done, _, _ = env.step(action)
```

Available MyoSuite environments:
- `elbow`: 6 muscles (biceps, triceps)
- `hand_pose`: 39 muscles, 23 joints
- `leg_walk`: 80 muscles, 16 DOF
- `finger_pose`: Single finger control

### DiP Dataset Requirement

DiP uses autoregressive generation and needs the HumanML3D dataset for initialization:

1. Download from: https://github.com/EricGuo5513/HumanML3D
2. Place in `./dataset/HumanML3D/`
3. Run preparation scripts as per HumanML3D README

For now, **use MDM** which works without external data.

## Our Additions (in `models/`)

### Motion Generation API

```python
from models.mdm import MDMWrapper
from models.dip import DiPWrapper
from models.agent import AgentWrapper

# Simple generation with MDM
mdm = MDMWrapper()
motion = mdm.generate("a person walks forward", duration=6.0)
print(motion.joint_positions.shape)  # (120, 22, 3)

# Fast generation with DiP
dip = DiPWrapper()
motion = dip.generate("a person runs and jumps", duration=4.0)
```

### IMU Simulation

```python
from src.imu_sim import IMUSimulator

sim = IMUSimulator(fps=20)
imu_data = sim.simulate(motion, placements=["left_wrist", "left_ankle"])

print(imu_data["left_wrist"]["accelerometer"].shape)  # (120, 3)
print(imu_data["left_wrist"]["gyroscope"].shape)      # (120, 3)
```

### LLM Agent

```python
from src.motion_llm import MotionAgent

agent = MotionAgent(model="gpt-4")
result = agent.generate("make the character do a happy dance then wave")
# Agent interprets, generates motion, and can explain its decisions
```

---

## Original MDM README

See [DiP.md](DiP.md) for DiP-specific instructions.

Below is the original MDM documentation...

---

# MDM: Human Motion Diffusion Model

[![arXiv](https://img.shields.io/badge/arXiv-<2209.14916>-<COLOR>.svg)](https://arxiv.org/abs/2209.14916)

The official PyTorch implementation of the paper [**"Human Motion Diffusion Model"**](https://arxiv.org/abs/2209.14916).

Please visit our [**webpage**](https://guytevet.github.io/mdm-page/) for more details.
