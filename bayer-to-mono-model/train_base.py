#!/usr/bin/env python3
"""Synthetic pre-training of BayerToMonoNet on RGB images (Option A).

Usage:
    python train_base.py --data-dir div2k/ --output models/base_model.pt

Trains on synthetic Bayer mosaics generated from high-quality RGB images
(e.g. DIV2K). The network learns demosaic + channel mixing conditioned
on B&W filter weights, without any noise simulation.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import BayerToMonoNet
from data import SyntheticBayerDataset, worker_init_fn


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Dataset
    dataset = SyntheticBayerDataset(
        args.data_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.samples_per_epoch,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=4, pin_memory=True,
                        worker_init_fn=worker_init_fn)

    # Validation set (smaller)
    val_dataset = SyntheticBayerDataset(
        args.data_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.val_samples,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=2,
                            worker_init_fn=worker_init_fn)

    # Model
    model = BayerToMonoNet(
        channels=args.channels,
        cond_dim=3,
        num_blocks=args.num_blocks,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.num_blocks} ResBlocks, {args.channels} channels, "
          f"{num_params:,} parameters")

    # Optimiser
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-6)

    # Training
    best_val_psnr = 0.0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for mosaic, cond, gt in loader:
            mosaic = mosaic.to(device)
            cond = cond.to(device)
            gt = gt.to(device)

            pred = model(mosaic, cond)

            # L1 loss
            loss = F.l1_loss(pred, gt)

            # Optional gradient loss
            if args.grad_weight > 0:
                pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
                pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
                gt_dx = gt[:, :, :, 1:] - gt[:, :, :, :-1]
                gt_dy = gt[:, :, 1:, :] - gt[:, :, :-1, :]
                loss_grad = (F.l1_loss(pred_dx, gt_dx) +
                             F.l1_loss(pred_dy, gt_dy))
                loss = loss + args.grad_weight * loss_grad

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)

        # Validation
        if (epoch + 1) % args.val_every == 0:
            model.eval()
            val_mse = 0.0
            val_n = 0
            with torch.no_grad():
                for mosaic, cond, gt in val_loader:
                    mosaic = mosaic.to(device)
                    cond = cond.to(device)
                    gt = gt.to(device)
                    pred = model(mosaic, cond)
                    val_mse += F.mse_loss(pred, gt, reduction='sum').item()
                    val_n += gt.numel()

            val_mse /= val_n
            val_psnr = -10 * math.log10(val_mse + 1e-10)

            is_best = val_psnr > best_val_psnr
            if is_best:
                best_val_psnr = val_psnr
                torch.save(model.state_dict(), args.output / 'best.pt')

            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"val_PSNR {val_psnr:.2f} dB {'*' if is_best else ''} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")
        else:
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")

    # Save final model
    torch.save(model.state_dict(), args.output / 'final.pt')

    # Export to ONNX for potential C++ inference
    model.eval()
    dummy_mosaic = torch.randn(1, 4, 32, 32).to(device)
    dummy_cond = torch.tensor([[0.33, 0.33, 0.34]]).to(device)
    torch.onnx.export(
        model, (dummy_mosaic, dummy_cond),
        str(args.output / 'bayer_to_mono.onnx'),
        input_names=['mosaic', 'cond'],
        output_names=['luminance'],
        dynamic_axes={
            'mosaic': {0: 'batch', 2: 'height', 3: 'width'},
            'cond': {0: 'batch'},
            'luminance': {0: 'batch', 2: 'out_height', 3: 'out_width'},
        },
        opset_version=17,
    )
    print(f"\nSaved: {args.output / 'best.pt'}, {args.output / 'final.pt'}, "
          f"{args.output / 'bayer_to_mono.onnx'}")
    print(f"Best validation PSNR: {best_val_psnr:.2f} dB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Bayer-to-Mono CNN (synthetic pre-training)')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Directory of RGB training images (PNG/TIFF)')
    parser.add_argument('--output', type=Path, default=Path('models'),
                        help='Output directory for model checkpoints')
    parser.add_argument('--crop-size', type=int, default=64,
                        help='Training crop size (full-res pixels)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--channels', type=int, default=128,
                        help='Feature channels per conv layer')
    parser.add_argument('--num-blocks', type=int, default=4,
                        help='Number of residual blocks (2 conv layers each)')
    parser.add_argument('--grad-weight', type=float, default=0.1,
                        help='Weight of gradient loss (0 to disable)')
    parser.add_argument('--samples-per-epoch', type=int, default=10000)
    parser.add_argument('--val-samples', type=int, default=500)
    parser.add_argument('--val-every', type=int, default=5,
                        help='Validate every N epochs')

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train(args)
