"""
Training Script cho Video Super-Resolution 4K Model
====================================================

Script này cung cấp đầy đủ training pipeline với:
- Data loading
- Training loop
- Validation
- Checkpointing
- Learning rate scheduling
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import os
import sys
import numpy as np
from tqdm import tqdm
import argparse
from datetime import datetime
from typing import Dict, List, Optional

def _add_local_module_paths() -> None:
    """Ensure local project files are importable in Kaggle notebooks and scripts."""
    candidates = []

    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)

    candidates.extend([
        Path.cwd(),
        Path("/kaggle/working"),
    ])

    kaggle_input_root = Path("/kaggle/input")
    if kaggle_input_root.exists():
        candidates.append(kaggle_input_root)
        candidates.extend([child for child in kaggle_input_root.iterdir() if child.is_dir()])

    for candidate in candidates:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)


_add_local_module_paths()

try:
    from video_super_resolution_4k import (
        VideoSuperResolution4K,
        SuperResolutionLoss,
        VideoSRTrainer
    )
except ModuleNotFoundError as exc:
    notebook_symbols = {
        "VideoSuperResolution4K": globals().get("VideoSuperResolution4K"),
        "SuperResolutionLoss": globals().get("SuperResolutionLoss"),
        "VideoSRTrainer": globals().get("VideoSRTrainer"),
    }

    missing_symbols = [name for name, value in notebook_symbols.items() if value is None]
    if missing_symbols:
        raise ModuleNotFoundError(
            "Cannot import video_super_resolution_4k.py and notebook globals are not available. "
            "Either run the model cell first, or place train_sr_model.py and video_super_resolution_4k.py "
            "in the same Kaggle working folder. Missing: " + ", ".join(missing_symbols)
        ) from exc

    VideoSuperResolution4K = notebook_symbols["VideoSuperResolution4K"]
    SuperResolutionLoss = notebook_symbols["SuperResolutionLoss"]
    VideoSRTrainer = notebook_symbols["VideoSRTrainer"]


# ============================================================================
# CUSTOM DATASET
# ============================================================================
class VideoSRDataset(Dataset):
    """
    Custom Dataset cho Super-Resolution
    
    Chức năng:
    - Load pairs của ảnh (360p input, 4K target)
    - Apply augmentation
    - Return (input, target) pairs
    
    Cấu trúc thư mục dự kiến (Kaggle-friendly):
    /kaggle/input/<dataset-name>/
    ├── train/
    │   ├── low/     (360p images)
    │   └── high/    (4K images)
    ├── val/ hoặc valid/ hoặc validation/
    │   ├── low/
    │   └── high/
    """
    def __init__(self, 
                 low_res_dir: str,
                 high_res_dir: str,
                 low_res_size: tuple = (360, 360),
                 high_res_size: tuple = (720, 720),
                 augment: bool = False):
        """
        Args:
            low_res_dir: Path to 360p images
            high_res_dir: Path to 4K target images
            low_res_size: Target size for low-res (360, 360)
            high_res_size: Target size for high-res
            augment: Apply data augmentation
        """
        self.low_res_dir = Path(low_res_dir)
        self.high_res_dir = Path(high_res_dir)
        self.low_res_size = low_res_size
        self.high_res_size = high_res_size
        self.augment = augment

        self._valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.low_res_files = self._collect_image_files(self.low_res_dir)
        self.high_res_files = self._collect_image_files(self.high_res_dir)

        # Chỉ giữ các sample có ở cả low/high theo cùng stem.
        self.image_names = sorted(set(self.low_res_files.keys()) & set(self.high_res_files.keys()))

        if not self.image_names:
            raise ValueError(
                f"No paired images found in {self.low_res_dir} and {self.high_res_dir}. "
                "Check file names/stems and supported extensions."
            )
        
        print(f"Found {len(self.image_names)} image pairs")

    def _collect_image_files(self, directory: Path) -> Dict[str, Path]:
        files: Dict[str, Path] = {}
        for file_path in directory.glob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self._valid_exts:
                files[file_path.stem] = file_path
        return files
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        """Load và preprocess ảnh"""
        try:
            from PIL import Image
            import torchvision.transforms as transforms
            
            img_name = self.image_names[idx]
            
            # Load ảnh theo mapping stem -> path (không phụ thuộc đuôi .jpg/.png/...)
            low_res_path = self.low_res_files[img_name]
            high_res_path = self.high_res_files[img_name]
            
            low_res_img = Image.open(low_res_path).convert('RGB')
            high_res_img = Image.open(high_res_path).convert('RGB')
            
            # Resize
            low_res_img = low_res_img.resize(self.low_res_size, Image.BILINEAR)
            high_res_img = high_res_img.resize(self.high_res_size, Image.BILINEAR)
            
            # Augmentation
            if self.augment:
                low_res_img, high_res_img = self._augment(low_res_img, high_res_img)
            
            # Convert to tensor [0, 1]
            to_tensor = transforms.ToTensor()
            low_res_tensor = to_tensor(low_res_img)
            high_res_tensor = to_tensor(high_res_img)
            
            return low_res_tensor, high_res_tensor
        
        except Exception as e:
            print(f"Error loading {img_name}: {e}")
            return None, None
    
    def _augment(self, low_res_img, high_res_img):
        """
        Data augmentation:
        - Random flip (H/V)
        - Random rotation
        - Random brightness/contrast
        """
        from PIL import Image, ImageEnhance
        
        # Random horizontal flip
        if np.random.rand() > 0.5:
            low_res_img = low_res_img.transpose(Image.FLIP_LEFT_RIGHT)
            high_res_img = high_res_img.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Random brightness adjustment
        brightness_factor = np.random.uniform(0.8, 1.2)
        enhancer = ImageEnhance.Brightness(low_res_img)
        low_res_img = enhancer.enhance(brightness_factor)
        enhancer = ImageEnhance.Brightness(high_res_img)
        high_res_img = enhancer.enhance(brightness_factor)
        
        # Random contrast adjustment
        contrast_factor = np.random.uniform(0.9, 1.1)
        enhancer = ImageEnhance.Contrast(low_res_img)
        low_res_img = enhancer.enhance(contrast_factor)
        enhancer = ImageEnhance.Contrast(high_res_img)
        high_res_img = enhancer.enhance(contrast_factor)
        
        return low_res_img, high_res_img


# ============================================================================
# TRAINING CONFIG
# ============================================================================
class TrainingConfig:
    """
    Cấu hình training
    """
    # Model architecture
    in_channels = 3
    cnn_features = 128
    pca_features = 64
    latent_dim = 32
    num_cnn_blocks = 5
    num_kan_layers = 3
    
    # Training hyperparameters
    batch_size = 4
    learning_rate = 1e-4
    weight_decay = 1e-5
    epochs = 100
    warmup_epochs = 5
    early_stopping_patience = 15
    
    # Loss weights
    weight_l1 = 1.0
    weight_vgg = 0.1
    weight_kl = 0.01
    
    # Data
    low_res_size = (360, 360)
    high_res_size = (720, 720)
    num_workers = 4
    
    # Paths
    data_dir = "/kaggle/input"
    model_save_dir = "models"
    log_dir = "logs"
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_kaggle_runtime() -> bool:
    """Detect whether script is running inside a Kaggle notebook runtime."""
    return Path("/kaggle/input").exists() and (
        "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").exists()
    )


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def resolve_data_root(data_dir: str) -> Optional[Path]:
    """
    Resolve root chứa split train/val theo kiểu Kaggle.

    Hỗ trợ 2 kiểu:
    1) data_dir trỏ trực tiếp tới dataset root có train/...
    2) data_dir = /kaggle/input, script tự tìm dataset con đầu tiên có train/low + train/high
    """
    root = Path(data_dir)
    if not root.exists():
        return None

    direct_train_low = root / "train" / "low"
    direct_train_high = root / "train" / "high"
    if direct_train_low.exists() and direct_train_high.exists():
        return root

    # Kaggle: /kaggle/input/<dataset-name>/train/low
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        child_train_low = child / "train" / "low"
        child_train_high = child / "train" / "high"
        if child_train_low.exists() and child_train_high.exists():
            return child

    return None


def resolve_split_dir(data_root: Path, split_candidates: List[str]) -> Optional[Path]:
    for split_name in split_candidates:
        split_dir = data_root / split_name
        if (split_dir / "low").exists() and (split_dir / "high").exists():
            return split_dir
    return None


def main():
    kaggle_env = is_kaggle_runtime()
    default_data_dir = '/kaggle/input' if kaggle_env else 'data'
    default_model_dir = '/kaggle/working/models' if kaggle_env else 'models'
    default_log_dir = '/kaggle/working/logs' if kaggle_env else 'logs'

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    parser = argparse.ArgumentParser(description='Train Video SR Model')
    parser.add_argument('--batch_size', type=int, default=2 if kaggle_env else 4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument(
        '--data_dir',
        type=str,
        default=default_data_dir,
        help='Dataset root hoặc /kaggle/input để tự dò dataset con'
    )
    parser.add_argument('--model_dir', type=str, default=default_model_dir, help='Model save directory')
    parser.add_argument('--log_dir', type=str, default=default_log_dir, help='Training log directory')
    parser.add_argument('--list_kaggle_input', action='store_true', help='In toàn bộ file dưới /kaggle/input rồi thoát')
    args = parser.parse_args()

    if args.list_kaggle_input:
        input_root = Path('/kaggle/input')
        if not input_root.exists():
            print("/kaggle/input not found in current runtime.")
            return
        for dirname, _, filenames in os.walk(input_root):
            for filename in filenames:
                print(Path(dirname) / filename)
        return
    
    config = TrainingConfig()
    config.batch_size = args.batch_size
    config.epochs = args.epochs
    config.learning_rate = args.lr
    config.data_dir = args.data_dir
    config.model_save_dir = args.model_dir
    config.log_dir = args.log_dir
    config.num_workers = 2 if kaggle_env else config.num_workers
    
    # Create directories
    Path(config.model_save_dir).mkdir(exist_ok=True, parents=True)
    Path(config.log_dir).mkdir(exist_ok=True, parents=True)
    
    print("\n" + "="*70)
    print("VIDEO SUPER-RESOLUTION 4K - TRAINING")
    print("="*70)
    print(f"Device: {config.device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Epochs: {config.epochs}")
    print(f"Data dir: {config.data_dir}")
    print(f"Model dir: {config.model_save_dir}")
    print(f"Log dir: {config.log_dir}")
    print("="*70 + "\n")
    
    # ========================================
    # 1. LOAD DATA
    # ========================================
    print("[1/5] Loading data...")

    data_root = resolve_data_root(config.data_dir)
    if data_root is None:
        print("⚠️  Warning: Cannot resolve dataset root!")
        print("   If running on Kaggle, use one of:")
        print("   --data_dir /kaggle/input")
        print("   --data_dir /kaggle/input/<your-dataset-name>")
        print("   Required structure:")
        print("   <root>/train/low/ and <root>/train/high/")
        print("   Optional validation:")
        print("   <root>/val/low/ + <root>/val/high/")
        print("   or <root>/valid/..., <root>/validation/...")
        return

    train_data_dir = resolve_split_dir(data_root, ["train"])
    val_data_dir = resolve_split_dir(data_root, ["val", "valid", "validation"])
    print(f"✓ Resolved dataset root: {data_root}")
    
    # Create dummy data if not exists (for testing)
    if train_data_dir is None:
        print("⚠️  Warning: Training data not found!")
        print("   Please use structure:")
        print("   /kaggle/input/<dataset-name>/train/low/ - 360p images")
        print("   /kaggle/input/<dataset-name>/train/high/ - 4K target images")
        print("   (optional) /kaggle/input/<dataset-name>/val/low/ and val/high/")
        return
    
    train_dataset = VideoSRDataset(
        low_res_dir=str(train_data_dir / "low"),
        high_res_dir=str(train_data_dir / "high"),
        augment=True
    )

    val_dataset = None
    if val_data_dir is not None:
        try:
            val_dataset = VideoSRDataset(
                low_res_dir=str(val_data_dir / "low"),
                high_res_dir=str(val_data_dir / "high"),
                augment=False
            )
        except ValueError as exc:
            print(f"⚠️  Validation set skipped: {exc}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0
    ) if val_dataset else None
    
    print(f"✓ Train samples: {len(train_dataset)}")
    if val_dataset:
        print(f"✓ Val samples: {len(val_dataset)}")
    
    # ========================================
    # 2. CREATE MODEL
    # ========================================
    print("\n[2/5] Creating model...")
    
    model = VideoSuperResolution4K(
        in_channels=config.in_channels,
        cnn_features=config.cnn_features,
        pca_features=config.pca_features,
        latent_dim=config.latent_dim,
        num_cnn_blocks=config.num_cnn_blocks,
        num_kan_layers=config.num_kan_layers
    )
    
    loss_fn = SuperResolutionLoss(
        weight_l1=config.weight_l1,
        weight_vgg=config.weight_vgg,
        weight_kl=config.weight_kl
    )
    
    trainer = VideoSRTrainer(
        model=model,
        loss_fn=loss_fn,
        device=config.device,
        learning_rate=config.learning_rate
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    
    # ========================================
    # 3. TRAINING LOOP
    # ========================================
    print("\n[3/5] Starting training...")
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Log file
    log_file = Path(config.log_dir) / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    with open(log_file, 'w') as f:
        f.write("Epoch\tTrain_Loss\tTrain_L1\tTrain_VGG\tTrain_KL")
        if val_loader:
            f.write("\tVal_Loss\n")
        else:
            f.write("\n")
    
    for epoch in range(config.epochs):
        # Training phase
        train_losses = {'total': 0, 'l1': 0, 'vgg': 0, 'kl': 0}
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for batch_360p, batch_4k in pbar:
            # Skip bad batches
            if batch_360p is None or batch_4k is None:
                continue
            
            loss_dict = trainer.train_step(batch_360p, batch_4k)
            
            for key in train_losses:
                train_losses[key] += loss_dict[key]
            
            pbar.set_postfix({
                'loss': loss_dict['total'],
                'l1': loss_dict['l1'],
            })
        
        # Average training loss
        num_batches = max(1, len(train_loader))
        for key in train_losses:
            train_losses[key] /= num_batches
        
        # Validation phase
        val_loss_dict = None
        if val_loader:
            val_losses = {'total': 0, 'l1': 0, 'vgg': 0, 'kl': 0}
            
            with torch.no_grad():
                for batch_360p, batch_4k in val_loader:
                    if batch_360p is None or batch_4k is None:
                        continue
                    
                    loss_dict = trainer.validate_step(batch_360p, batch_4k)
                    for key in val_losses:
                        val_losses[key] += loss_dict[key]
            
            num_val_batches = max(1, len(val_loader))
            for key in val_losses:
                val_losses[key] /= num_val_batches
            
            val_loss_dict = val_losses
        
        # Logging
        log_line = f"{epoch+1}\t{train_losses['total']:.6f}\t{train_losses['l1']:.6f}\t{train_losses['vgg']:.6f}\t{train_losses['kl']:.6f}"
        
        if val_loss_dict:
            log_line += f"\t{val_loss_dict['total']:.6f}"
            print(f"\nEpoch {epoch+1}: Train Loss={train_losses['total']:.6f}, Val Loss={val_loss_dict['total']:.6f}")
            
            # Early stopping & checkpointing
            if val_loss_dict['total'] < best_val_loss:
                best_val_loss = val_loss_dict['total']
                patience_counter = 0
                # Save best model
                trainer.save_checkpoint(
                    str(Path(config.model_save_dir) / "sr_4k_best.pth"),
                    epoch
                )
            else:
                patience_counter += 1
                if patience_counter >= config.early_stopping_patience:
                    print(f"\nEarly stopping after {epoch+1} epochs")
                    break
        else:
            print(f"\nEpoch {epoch+1}: Train Loss={train_losses['total']:.6f}")
        
        # Write log
        with open(log_file, 'a') as f:
            f.write(log_line + "\n")
        
        # Learning rate scheduler
        trainer.scheduler.step()
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            trainer.save_checkpoint(
                str(Path(config.model_save_dir) / f"sr_4k_epoch_{epoch+1}.pth"),
                epoch
            )
    
    # ========================================
    # 4. FINAL EVALUATION (Optional)
    # ========================================
    print("\n[4/5] Saving final model...")
    trainer.save_checkpoint(
        str(Path(config.model_save_dir) / "sr_4k_final.pth"),
        config.epochs
    )
    
    # ========================================
    # 5. SUMMARY
    # ========================================
    print("\n[5/5] Training completed!")
    print("="*70)
    print(f"Best model saved to: {Path(config.model_save_dir) / 'sr_4k_best.pth'}")
    print(f"Training logs saved to: {log_file}")
    print("="*70)


if __name__ == "__main__":
    main()
