"""
MDM Wrapper - Clean Python API for Motion Diffusion Model.

Calls the original MDM code via subprocess to avoid modifying it.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from ..base import MotionData, MotionModel


class MDMWrapper(MotionModel):
    """
    Wrapper for Motion Diffusion Model (MDM).
    
    Key characteristics:
    - Transformer encoder architecture
    - CLIP text encoding
    - 50 diffusion steps (~1.5s/sample on GPU)
    - Trained on HumanML3D dataset
    """

    # Project root (MDM code lives in the parent repo)
    PROJECT_ROOT = Path(__file__).parent.parent.parent

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: str = "cpu",
        conda_env: str = "mdm",
    ):
        super().__init__(model_path, device)
        self.conda_env = conda_env

    @property
    def name(self) -> str:
        return "mdm"

    @property
    def default_model_path(self) -> Path:
        return self.PROJECT_ROOT / "save" / "humanml_enc_512_50steps" / "model000750000.pt"

    def generate(
        self,
        prompt: str,
        duration: float = 6.0,
        seed: int = 42,
        guidance_param: float = 2.5,
        **kwargs
    ) -> MotionData:
        """
        Generate motion using MDM.
        
        Args:
            prompt: Text description of the motion
            duration: Duration in seconds (max ~9.8s)
            seed: Random seed for reproducibility
            guidance_param: Classifier-free guidance scale (2.5 default)
            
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

            result = self._run_subprocess(cmd)

            if result.returncode != 0:
                raise RuntimeError(f"MDM generation failed:\n{result.stderr}")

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
        """Build the MDM generation command."""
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
                **os.environ, "HOME": os.path.expanduser("~")
            },
        )

    def _load_results(self, output_dir: str, prompt: str) -> MotionData:
        """Load motion data from MDM output."""
        results_path = Path(output_dir) / "results.npy"

        if not results_path.exists():
            raise FileNotFoundError(f"MDM output not found at {results_path}")

        data = np.load(results_path, allow_pickle=True).item()

        # MDM output shape: (N, 22, 3, T) -> we want (T, 22, 3)
        motion = data["motion"][0]  # (22, 3, T)
        num_frames = data["lengths"][0]

        # Transpose to (T, 22, 3)
        joint_positions = motion[:, :, :num_frames].transpose(2, 0, 1)

        return MotionData(
            joint_positions=joint_positions,
            fps=20.0,
            num_joints=22,
            text_prompt=prompt,
            model_name=self.name,
            metadata={
                "architecture": "transformer_encoder",
                "text_encoder": "clip",
                "diffusion_steps": 50,
                "guidance_param": 2.5,
            }
        )
