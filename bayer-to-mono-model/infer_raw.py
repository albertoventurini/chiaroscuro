#!/usr/bin/env python3
"""Reference inference: apply trained model to a real RAW file.

Usage:
    python infer_raw.py --model models/best.pt \\
        --raw-file test/samples/olympus_em10.ORF \\
        --output result.tiff

Loads a RAW file via rawpy, extracts the Bayer mosaic, applies the
trained BayerToMonoNet, and saves the result as a 16-bit TIFF.
"""

import argparse
from pathlib import Path

import numpy as np
import rawpy
import torch
from PIL import Image

from model import BayerToMonoNet
from data import pack_bayer_real


def infer_raw(model_path: str, raw_bayer: np.ndarray, height: int, width: int,
              filters: int, filter_weights: tuple,
              device: str = 'cpu', channels: int = 128,
              num_blocks: int = 4) -> np.ndarray:
    """Apply the trained model to a raw Bayer buffer.

    Args:
        model_path:     path to saved .pt weights
        raw_bayer:      (H, W) float32 array, the Bayer mosaic (after WB)
        height, width:  image dimensions
        filters:        LibRaw-style CFA pattern bitmask
        filter_weights: (w_R, w_G, w_B) colour filter
        device:         'cpu' or 'cuda'
        channels:       must match the --channels used during training
        num_blocks:     must match the --num-blocks used during training

    Returns:
        (H, W) float32 luminance image
    """
    mosaic = pack_bayer_real(raw_bayer[:height, :width], filters)
    mosaic_t = torch.from_numpy(mosaic).unsqueeze(0)  # (1, 4, H/2, W/2)

    w = np.array(filter_weights, dtype=np.float32)
    w = w / w.sum()
    cond_t = torch.tensor([[w[0], w[1], w[2]]])

    # Load model
    model = BayerToMonoNet(channels=channels, num_blocks=num_blocks)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        mosaic_t = mosaic_t.to(device)
        cond_t = cond_t.to(device)
        pred = model(mosaic_t, cond_t)  # (1, 1, H, W)

    return pred.squeeze().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description='Apply Bayer-to-Mono model to a RAW file')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to saved .pt model weights')
    parser.add_argument('--raw-file', type=str, required=True,
                        help='Path to RAW file')
    parser.add_argument('--filter-weights', type=float, nargs=3,
                        default=[0.2126, 0.7152, 0.0722],
                        help='R G B filter weights (default: Rec.709)')
    parser.add_argument('--channels', type=int, default=128)
    parser.add_argument('--num-blocks', type=int, default=4)
    parser.add_argument('--output', type=str, default='output.tiff',
                        help='Output file path (.tiff or .png)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'])

    args = parser.parse_args()

    # Load RAW file
    with rawpy.imread(args.raw_file) as raw:
        bayer = raw.raw_image_visible.astype(np.float32)
        # Normalise by black/white levels
        black = np.array(raw.black_level_per_channel,
                         dtype=np.float32).mean()
        white = float(raw.white_level)
        bayer = (bayer - black) / (white - black)
        bayer = np.clip(bayer, 0, 1)
        h, w = bayer.shape
        # Build filters int from raw_pattern
        filters_int = (int(raw.raw_pattern[0, 0]) << 0 |
                       int(raw.raw_pattern[0, 1]) << 2 |
                       int(raw.raw_pattern[1, 0]) << 4 |
                       int(raw.raw_pattern[1, 1]) << 6)

    print(f"RAW: {w}x{h}, filters=0x{filters_int:02x}")
    print(f"Filter weights: {args.filter_weights}")

    # Run inference
    result = infer_raw(
        args.model, bayer, h, w, filters_int,
        tuple(args.filter_weights),
        device=args.device,
        channels=args.channels,
        num_blocks=args.num_blocks,
    )

    # Save output
    result = np.clip(result, 0, 1)
    output_path = Path(args.output)

    if output_path.suffix.lower() in ('.tif', '.tiff'):
        # 16-bit TIFF
        result_16 = (result * 65535).astype(np.uint16)
        img = Image.fromarray(result_16, mode='I;16')
        img.save(output_path)
    else:
        # 8-bit PNG
        result_8 = (np.power(result, 1/2.2) * 255).astype(np.uint8)
        img = Image.fromarray(result_8, mode='L')
        img.save(output_path)

    print(f"Saved: {output_path} ({result.shape[1]}x{result.shape[0]})")


if __name__ == '__main__':
    main()
