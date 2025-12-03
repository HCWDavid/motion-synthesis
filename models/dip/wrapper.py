"""
DiP Wrapper - Clean Python API for Diffusion Motion Prediction.

Calls the original DiP code via subprocess to avoid modifying it.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from ..base import MotionData, MotionModel


class DiPWrapper(MotionModel):
    """
    Wrapper for DiP (Diffusion for Human Motion Prediction).
    
    Key characteristics:
    - Transformer decoder architecture
    - DistilBERT text encoding
    - 10 diffusion steps (5x faster than MDM)
    - Autoregressive generation (context → prediction chunks)
    
    NOTE: Requires HumanML3D dataset for prefix initialization.
    """

    # Project root
    PROJECT_ROOT = Path(__file__).parent.parent.parent

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: str = "cpu",
        conda_env: str = "mdm",
        context_len: int = 20,
        pred_len: int = 40,
    ):
        super().__init__(model_path, device)
        self.conda_env = conda_env
        self.context_len = context_len  # frames of context
        self.pred_len = pred_len  # frames to predict per step

    @property
    def name(self) -> str:
        return "dip"

    @property
    def default_model_path(self) -> Path:
        return self.PROJECT_ROOT / "save" / "DiP_no-target_10steps_context20_predict40" / "model000600343.pt"

    def generate(
        self,
        prompt: str,
        duration: float = 6.0,
        seed: int = 42,
        guidance_param: float = 7.5,  # DiP uses 7.5, not 2.5
        **kwargs
    ) -> MotionData:
        """
        Generate motion using DiP.
        
        Args:
            prompt: Text description of the motion
            duration: Duration in seconds
            seed: Random seed for reproducibility
            guidance_param: Classifier-free guidance scale (7.5 default for DiP)
            
        Returns:
            MotionData with generated joint positions
        """
        model_path = self.model_path or self.default_model_path

        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = self._build_command(
                prompt=prompt,
                model_path=model_path,
                output_dir=tmpdir,
                duration=duration,
                seed=seed,
                guidance_param=guidance_param,
            )

            print(f"Running DiP generation...")
            print(f"  Prompt: {prompt}")
            print(f"  Duration: {duration}s")

            result = self._run_subprocess(cmd)

            if result.returncode != 0:
                raise RuntimeError(f"DiP generation failed:\n{result.stderr}")

            motion_data = self._load_results(tmpdir, prompt)

        return motion_data

    def _build_command(
        self,
        prompt: str,
        model_path: Path,
        output_dir: str,
        duration: float,
        seed: int,
        guidance_param: float,
    ) -> str:
        """Build the DiP generation command."""
        cmd_parts = [
            f"cd {self.PROJECT_ROOT}",
            "&&",
            "python",
            "-m",
            "sample.generate",
            "--model_path",
            str(model_path),
            "--text_prompt",
            f'"{prompt}"',
            "--num_samples",
            "1",
            "--num_repetitions",
            "1",
            "--motion_length",
            str(duration),
            "--seed",
            str(seed),
            "--guidance_param",
            str(guidance_param),
            "--output_dir",
            output_dir,
            # DiP-specific flags
            "--autoregressive",
            "--context_len",
            str(self.context_len),
            "--pred_len",
            str(self.pred_len),
        ]
        return " ".join(cmd_parts)

    def _run_subprocess(self, cmd: str) -> subprocess.CompletedProcess:
        """Run command in the conda environment."""
        full_cmd = f"source $HOME/opt/anaconda3/bin/activate {self.conda_env} && {cmd}"
        return subprocess.run(
            full_cmd,
            shell=True,
            executable="/bin/zsh",
            capture_output=True,
            text=True,
            env={
                **os.environ, "PYTHONUNBUFFERED": "1"
            },
        )

    def _load_results(self, output_dir: str, prompt: str) -> MotionData:
        """Load DiP output and convert to MotionData."""
        output_path = Path(output_dir)

        # Find the results file
        npy_files = list(output_path.glob("**/results.npy"))
        if not npy_files:
            npy_files = list(output_path.glob("**/*.npy"))

        if not npy_files:
            raise FileNotFoundError(f"No .npy results found in {output_dir}")

        results_file = npy_files[0]
        results = np.load(results_file, allow_pickle=True)

        # Handle different result formats
        if isinstance(results, np.ndarray) and results.ndim == 0:
            results = results.item()

        if isinstance(results, dict):
            motion = results.get("motion", list(results.values())[0])
        else:
            motion = results

        # Motion shape: (n_samples, n_joints, 3, n_frames) or variations
        if motion.ndim == 4:
            motion = motion[0]  # Take first sample

        # Transpose to (T, J, 3) if needed
        if motion.shape[0] == 22:  # (J, 3, T)
            motion = motion.transpose(2, 0, 1)
        elif motion.shape[1] == 22 and motion.shape[2] != 3:
            motion = motion[:, :, :3]

        return MotionData(
            joint_positions=motion,
            fps=20.0,
            num_joints=22,
            text_prompt=prompt,
            model_name=self.name,
            metadata={
                "architecture": "transformer_decoder",
                "text_encoder": "distilbert",
                "diffusion_steps": 10,
                "context_len": self.context_len,
                "pred_len": self.pred_len,
                "guidance_param": 7.5,
            }
        )
