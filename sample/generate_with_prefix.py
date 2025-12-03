"""
Generate motion with a specific prefix motion file.
This allows using a neutral standing pose instead of random dataset samples.
"""
import argparse
import os
import sys

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loaders.get_data import get_dataset_loader
from data_loaders.humanml.scripts.motion_process import recover_from_ric
from data_loaders.tensors import collate
from utils import dist_util
from utils.fixseed import fixseed
from utils.model_util import create_model_and_diffusion, load_saved_model
from utils.sampler_util import AutoRegressiveSampler, ClassifierFreeSampleModel


def load_prefix_motion(prefix_path: str, context_len: int = 20):
    """Load a motion file to use as prefix."""
    motion = np.load(prefix_path)  # Shape: (T, 22, 3)

    # Take the first context_len frames
    if len(motion) < context_len:
        # Pad by repeating the last frame
        padding = np.tile(motion[-1:], (context_len - len(motion), 1, 1))
        motion = np.concatenate([motion, padding], axis=0)
    else:
        motion = motion[:context_len]

    return motion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--text_prompt", type=str, required=True)
    parser.add_argument(
        "--prefix_motion",
        type=str,
        default=None,
        help="Path to .npy file to use as prefix (optional)"
    )
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--motion_length", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance_param", type=float, default=7.5)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    fixseed(args.seed)

    # Set up output directory
    if args.output_dir == "":
        args.output_dir = os.path.join(
            os.path.dirname(args.model_path), f"samples_prefix_seed{args.seed}"
        )
    os.makedirs(args.output_dir, exist_ok=True)

    # Model parameters (DiP defaults)
    context_len = 20
    pred_len = 40
    n_frames = min(196, int(args.motion_length * 20))

    # Setup device
    dist_util.setup_dist(args.device)
    device = dist_util.dev()

    # Load dataset for model initialization
    print("Loading dataset...")
    from utils.parser_util import generate_args
    model_args = generate_args()
    model_args.model_path = args.model_path
    model_args.dataset = 'humanml'
    model_args.batch_size = 1
    model_args.num_samples = 1
    model_args.context_len = context_len
    model_args.pred_len = pred_len
    model_args.autoregressive = True

    data = get_dataset_loader(
        name=model_args.dataset,
        batch_size=1,
        num_frames=context_len + pred_len,
        split='test',
        hml_mode='train',
        fixed_len=context_len + pred_len,
        pred_len=pred_len,
        device=device
    )

    print("Creating model...")
    model, diffusion = create_model_and_diffusion(model_args, data)

    sample_fn = diffusion.p_sample_loop
    sample_cls = AutoRegressiveSampler(model_args, sample_fn, n_frames)
    sample_fn = sample_cls.sample

    print(f"Loading checkpoint from [{args.model_path}]...")
    load_saved_model(model, args.model_path, use_avg=True)

    model = ClassifierFreeSampleModel(model)
    model.to(device)
    model.eval()

    # Prepare model kwargs
    if args.prefix_motion:
        print(f"Loading prefix from: {args.prefix_motion}")
        prefix = load_prefix_motion(args.prefix_motion, context_len)
        print(f"  Prefix shape: {prefix.shape}")
        # TODO: Convert XYZ to HumanML3D representation
        # This requires the inverse of recover_from_ric
        print("  WARNING: Custom prefix not yet fully implemented")
        print("  Using dataset prefix instead...")
        use_custom_prefix = False
    else:
        use_custom_prefix = False

    # Get a sample from dataset for the prefix
    iterator = iter(data)
    input_motion, model_kwargs = next(iterator)
    input_motion = input_motion.to(device)

    # Override text prompt
    model_kwargs['y']['text'] = [args.text_prompt]
    model_kwargs['y'] = {
        key: val.to(device) if torch.is_tensor(val) else val
        for key, val in model_kwargs['y'].items()
    }

    # Add guidance scale
    model_kwargs['y']['scale'
                      ] = torch.ones(1, device=device) * args.guidance_param

    # Encode text
    model_kwargs['y']['text_embed'] = model.model.encode_text(
        model_kwargs['y']['text']
    )

    # Generate
    print(f"Generating motion for: '{args.text_prompt}'")
    motion_shape = (1, model.model.njoints, model.model.nfeats, n_frames)

    sample = sample_fn(
        model,
        motion_shape,
        clip_denoised=False,
        model_kwargs=model_kwargs,
        skip_timesteps=0,
        init_image=None,
        progress=True,
        dump_steps=None,
        noise=None,
        const_noise=False,
    )

    # Recover XYZ positions
    if model.model.data_rep == 'hml_vec':
        n_joints = 22 if sample.shape[1] == 263 else 21
        sample = data.dataset.t2m_dataset.inv_transform(
            sample.cpu().permute(0, 2, 3, 1)
        ).float()
        sample = recover_from_ric(sample, n_joints)
        sample = sample.view(-1, *sample.shape[2:]).permute(0, 2, 3, 1)

    sample = sample.cpu().numpy()[0]  # (22, 3, T)
    sample = sample.transpose(2, 0, 1)  # (T, 22, 3)

    # Save
    output_path = os.path.join(args.output_dir, "results.npy")
    np.save(output_path, sample)
    print(f"Saved motion to: {output_path}")
    print(f"Shape: {sample.shape}")

    return sample


if __name__ == "__main__":
    main()
