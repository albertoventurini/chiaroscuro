#!/usr/bin/env python3
"""Camera-specific fine-tuning of BayerToMonoNet.

Usage (rawpy-only mode — uses AMaZE demosaic for ground truth):
    python finetune_camera.py --base models/base_model.pt \\
        --raw-dir cameras/olympus_em10/raw/ \\
        --output models/olympus_em10.pt

Usage (external TIFF mode — e.g. DxO PureRAW, Capture One):
    python finetune_camera.py --base models/base_model.pt \\
        --raw-dir cameras/olympus_em10/raw/ \\
        --ref-dir cameras/olympus_em10/ref/ \\
        --output models/olympus_em10.pt

Loads a pre-trained base model and fine-tunes on real RAW data from a
specific camera. Uses fixed Rec.709 neutral weights — the filter
conditioning was already learned during synthetic pre-training.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import BayerToMonoNet
from data import CameraFineTuneDataset, worker_init_fn


def finetune(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Model
    model = BayerToMonoNet(
        channels=args.channels,
        cond_dim=3,
        num_blocks=args.num_blocks,
    ).to(device)

    # Load base model weights
    state = torch.load(args.base, map_location=device, weights_only=True)
    model.load_state_dict(state)
    print(f"Loaded base model from {args.base}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.num_blocks} ResBlocks, {args.channels} channels, "
          f"{num_params:,} parameters")

    # Dataset
    dataset = CameraFineTuneDataset(
        args.raw_dir,
        ref_dir=args.ref_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.samples_per_epoch,
    )

    # Report mode and file count
    if dataset.ref_mode:
        all_files = dataset.pairs
        print(f"External TIFF mode: {len(all_files)} RAW+TIFF pairs")
    else:
        all_files = dataset.raw_files
        print(f"rawpy-only mode (AMaZE): {len(all_files)} RAW files")

    # 90/10 train/val split
    n_val = max(1, len(all_files) // 10)
    n_train = len(all_files) - n_val

    train_dataset = CameraFineTuneDataset(
        args.raw_dir,
        ref_dir=args.ref_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.samples_per_epoch,
    )
    val_dataset = CameraFineTuneDataset(
        args.raw_dir,
        ref_dir=args.ref_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.val_samples,
    )

    if dataset.ref_mode:
        train_dataset.pairs = all_files[:n_train]
        val_dataset.pairs = all_files[n_train:]
    else:
        train_dataset.raw_files = all_files[:n_train]
        val_dataset.raw_files = all_files[n_train:]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True,
                              worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=1,
                            worker_init_fn=worker_init_fn)

    # Optimiser — lower learning rate for fine-tuning
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-7)

    # Training
    best_val_psnr = 0.0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for mosaic, cond, gt in train_loader:
            mosaic = mosaic.to(device)
            cond = cond.to(device)
            gt = gt.to(device)

            pred = model(mosaic, cond)
            loss = F.l1_loss(pred, gt)

            # Gradient loss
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

            val_mse /= max(val_n, 1)
            val_psnr = -10 * math.log10(val_mse + 1e-10)

            is_best = val_psnr > best_val_psnr
            if is_best:
                best_val_psnr = val_psnr
                torch.save(model.state_dict(), args.output)

            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"val_PSNR {val_psnr:.2f} dB {'*' if is_best else ''} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")
        else:
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")

    # Save final model (best was already saved during training)
    final_path = args.output.parent / (args.output.stem + '_final.pt')
    torch.save(model.state_dict(), final_path)
    print(f"\nSaved: {args.output} (best), {final_path} (final)")
    print(f"Best validation PSNR: {best_val_psnr:.2f} dB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Fine-tune Bayer-to-Mono CNN on camera-specific data')
    parser.add_argument('--base', type=Path, required=True,
                        help='Path to pre-trained base model (.pt)')
    parser.add_argument('--raw-dir', type=str, required=True,
                        help='Directory of RAW files from target camera')
    parser.add_argument('--ref-dir', type=str, default=None,
                        help='Directory of reference linear TIFFs (optional; '
                             'if omitted, uses rawpy AMaZE demosaic for GT)')
    parser.add_argument('--output', type=Path,
                        default=Path('models/camera.pt'),
                        help='Output path for fine-tuned model')
    parser.add_argument('--channels', type=int, default=128,
                        help='Feature channels (must match base model)')
    parser.add_argument('--num-blocks', type=int, default=4,
                        help='Number of residual blocks (must match base)')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate (lower than pre-training)')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--crop-size', type=int, default=64)
    parser.add_argument('--grad-weight', type=float, default=0.1,
                        help='Weight of gradient loss (0 to disable)')
    parser.add_argument('--samples-per-epoch', type=int, default=5000)
    parser.add_argument('--val-samples', type=int, default=200)
    parser.add_argument('--val-every', type=int, default=5,
                        help='Validate every N epochs')

    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    finetune(args)
