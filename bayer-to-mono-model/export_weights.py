#!/usr/bin/env python3
"""Export model weights as a flat binary file for C++ inference.

Usage:
    python export_weights.py --model models/best.pt --output weights/model.bin

Format: all tensors concatenated as little-endian float32, in the order
they appear in state_dict. A companion header with offset/shape constants
is printed to stdout.
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def export_weights_binary(model_path: str, output_path: str):
    """Export model weights as a flat binary file for C++ inference.

    Format: all tensors concatenated as little-endian float32, in the
    order they appear in state_dict. A companion header file with
    offset/shape constants is printed to stdout.
    """
    state = torch.load(model_path, map_location='cpu', weights_only=True)

    offset = 0
    print("// Auto-generated weight layout")
    print("// Total tensors:", len(state))
    print()

    with open(output_path, 'wb') as f:
        for name, tensor in state.items():
            data = tensor.numpy().astype(np.float32)
            shape_str = '\u00d7'.join(str(s) for s in data.shape)
            print(f"// {name}: {shape_str} @ offset {offset}")
            f.write(data.tobytes())
            offset += data.nbytes

    print(f"\n// Total size: {offset} bytes ({offset / 1024:.1f} KB)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Export Bayer-to-Mono model weights for C++ inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to saved .pt model weights')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for binary weight file')

    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    export_weights_binary(args.model, args.output)
