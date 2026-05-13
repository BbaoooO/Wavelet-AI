"""
Resume training from existing checkpoint and run additional epochs.
"""
import argparse
import os
import re
from pathlib import Path
import torch

# Import model/trainer/loss from project
from video_super_resolution_1080p import (
    VideoSuperResolution1080p,
    SuperResolutionLoss,
    VideoSRTrainer,
    load_checkpoint,
)
from train_sr_1080p import VideoSRDataset, ValidationSRDataset


def infer_num_residual_blocks(state_dict):
    pattern = re.compile(r"^cnn_extractor\.residual_blocks\.(\d+)\.")
    indices = []
    for key in state_dict.keys():
        match = pattern.match(key)
        if match:
            indices.append(int(match.group(1)))
    return max(indices) + 1 if indices else 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--additional_epochs', type=int, default=6)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--patch_size', type=int, default=120)
    parser.add_argument('--base_channels', type=int, default=32)
    parser.add_argument('--num_residual_blocks', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--log_dir', type=str, default='logs_1080p_full')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--psnr_finetune', action='store_true', help='Disable perceptual loss and heavy augmentations')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print('Using device:', device)

    # datasets
    train_dataset = VideoSRDataset(
        str(Path(args.data_dir) / 'train' / 'low'),
        str(Path(args.data_dir) / 'train' / 'high'),
        low_res_size=None,
        high_res_size=None,
        patch_size=args.patch_size,
        augment=not args.psnr_finetune,
        augment_noise=not args.psnr_finetune,
        augment_jpeg=not args.psnr_finetune,
        augment_blur=not args.psnr_finetune,
        denoise=not args.psnr_finetune,
    )
    val_dataset = ValidationSRDataset(
        str(Path(args.data_dir) / 'val' / 'low'),
        str(Path(args.data_dir) / 'val' / 'high'),
        low_res_size=None,
        high_res_size=None,
        patch_size=args.patch_size,
    )

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # model
    # load checkpoint and infer architecture if possible
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        print('Loading checkpoint:', ckpt_path)
        state_dict = torch.load(str(ckpt_path), map_location=device)
        inferred_blocks = infer_num_residual_blocks(state_dict)
        if args.num_residual_blocks == 4:
            args.num_residual_blocks = inferred_blocks
        if args.base_channels == 32:
            args.base_channels = 64
        print('Using architecture:', f'base_channels={args.base_channels}, num_residual_blocks={args.num_residual_blocks}')
        model = VideoSuperResolution1080p(
            in_channels=3,
            out_channels=3,
            base_channels=args.base_channels,
            num_residual_blocks=args.num_residual_blocks,
            scale_factor=3,
        )
        model.load_state_dict(state_dict)
        print('✓ Loaded checkpoint:', ckpt_path)
    else:
        print('Checkpoint not found:', ckpt_path, '-> training will start from scratch')
        model = VideoSuperResolution1080p(
            in_channels=3,
            out_channels=3,
            base_channels=args.base_channels,
            num_residual_blocks=args.num_residual_blocks,
            scale_factor=3,
        )

    if args.psnr_finetune:
        os.environ['FINE_TUNE_PSNR'] = '1'
    loss_fn = SuperResolutionLoss(device, perceptual_weight=0.0 if args.psnr_finetune else 0.1)
    trainer = VideoSRTrainer(model, loss_fn, device, learning_rate=args.learning_rate, weight_decay=args.weight_decay)

    trainer.train(train_loader, val_loader, epochs=args.additional_epochs, model_dir=args.model_dir, log_dir=args.log_dir)


if __name__ == '__main__':
    main()
