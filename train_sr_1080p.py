"""
Training Script cho Video Super-Resolution 1080p Model
======================================================

Script này cung cấp đầy đủ training pipeline cho model 360p → 1080p với:
- Data loading
- Training loop
- Validation
- Checkpointing
- Learning rate scheduling
script sẽ tạo ra bộ não
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import os
import sys
import numpy as np
import cv2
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
    from video_super_resolution_1080p import (
        VideoSuperResolution1080p,
        SuperResolutionLoss,
        VideoSRTrainer
    )
except ModuleNotFoundError as exc:
    notebook_symbols = {
        "VideoSuperResolution1080p": globals().get("VideoSuperResolution1080p"),
        "SuperResolutionLoss": globals().get("SuperResolutionLoss"),
        "VideoSRTrainer": globals().get("VideoSRTrainer"),
    }

    missing_symbols = [name for name, value in notebook_symbols.items() if value is None]
    if missing_symbols:
        raise ModuleNotFoundError(
            "Cannot import video_super_resolution_1080p.py. "
            "Either run the model cell first, or place train_sr_1080p.py and video_super_resolution_1080p.py "
            "in the same folder. Missing: " + ", ".join(missing_symbols)
        ) from exc

    VideoSuperResolution1080p = notebook_symbols["VideoSuperResolution1080p"]
    SuperResolutionLoss = notebook_symbols["SuperResolutionLoss"]
    VideoSRTrainer = notebook_symbols["VideoSRTrainer"]


# ============================================================================
# CUSTOM DATASET
# ============================================================================
class VideoSRDataset(Dataset):
    """
    Custom Dataset cho Super-Resolution 360p → 1080p
    
    Chức năng:
    - Load pairs của ảnh (360p input, 1080p target)
    - Apply augmentation
    - Return (input, target) pairs
    
    Cấu trúc thư mục dự kiến:
    /data/
    ├── train/
    │   ├── low/     (360p images)
    │   └── high/    (1080p images)
    ├── val/
    │   ├── low/
    │   └── high/
    """
    def __init__(self, 
                 low_res_dir: str,
                 high_res_dir: str,
                 low_res_size: tuple | None = None,
                 high_res_size: tuple | None = None,
                 patch_size: int | None = 120,
                 augment: bool = False,
                 augment_noise: bool = False,
                 augment_jpeg: bool = False,
                 augment_blur: bool = False,
                 denoise: bool = False):
        """
        Args:
            low_res_dir: Path to 360p images
            high_res_dir: Path to 1080p target images
            low_res_size: Target size for low-res (360, 360)
            high_res_size: Target size for high-res (1080, 1080)
            augment: Apply data augmentation
        """
        self.low_res_dir = Path(low_res_dir)
        self.high_res_dir = Path(high_res_dir)
        self.low_res_size = low_res_size
        self.high_res_size = high_res_size
        self.patch_size = patch_size
        self.augment = augment
        self.augment_noise = augment_noise
        self.augment_jpeg = augment_jpeg
        self.augment_blur = augment_blur
        self.denoise = denoise

        self._valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.low_res_files = self._collect_image_files(self.low_res_dir)
        self.high_res_files = self._collect_image_files(self.high_res_dir)

        # Only keep samples that exist in both low/high
        self.image_names = sorted(set(self.low_res_files.keys()) & set(self.high_res_files.keys()))

        if not self.image_names:
            raise ValueError(
                f"No paired images found in {self.low_res_dir} and {self.high_res_dir}. "
                "Check file names/stems and supported extensions."
            )
        
        print(f"[OK] Found {len(self.image_names)} image pairs")

    def _collect_image_files(self, directory: Path) -> Dict[str, Path]:
        files: Dict[str, Path] = {}
        for file_path in directory.glob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self._valid_exts:
                files[file_path.stem] = file_path
        return files
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        """Load and preprocess image"""
        try:
            from PIL import Image
            import torchvision.transforms as transforms

            img_name = self.image_names[idx]

            # Load images
            low_res_path = self.low_res_files[img_name]
            high_res_path = self.high_res_files[img_name]

            low_res_img = Image.open(low_res_path).convert('RGB')
            high_res_img = Image.open(high_res_path).convert('RGB')

            # Optional resize
            if self.low_res_size is not None:
                low_res_img = low_res_img.resize(self.low_res_size, Image.BILINEAR)
            if self.high_res_size is not None:
                high_res_img = high_res_img.resize(self.high_res_size, Image.BILINEAR)

            # Optional denoise
            if self.denoise:
                try:
                    import cv2
                    low_np = np.array(low_res_img)
                    low_np = cv2.cvtColor(low_np, cv2.COLOR_RGB2BGR)
                    denoised = cv2.fastNlMeansDenoisingColored(low_np, None, 10, 10, 7, 21)
                    denoised = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
                    low_res_img = Image.fromarray(denoised)
                except Exception:
                    pass

            # Patch-based crop
            if self.patch_size is not None:
                low_res_img, high_res_img = self._paired_random_crop(
                    low_res_img, high_res_img, self.patch_size
                )

            # Augmentation
            if self.augment:
                low_res_img, high_res_img = self._augment(low_res_img, high_res_img)

            # Convert to tensor
            to_tensor = transforms.ToTensor()
            low_res_tensor = to_tensor(low_res_img)
            high_res_tensor = to_tensor(high_res_img)

            return low_res_tensor, high_res_tensor

        except Exception as e:
            print(f"Error loading {img_name}: {e}")
            return None, None

    def _augment(self, low_res_img, high_res_img):
        """Extended data augmentation used in 1080p training."""
        from PIL import Image, ImageEnhance, ImageFilter
        import io

        # Random horizontal flip
        if np.random.rand() > 0.5:
            low_res_img = low_res_img.transpose(Image.FLIP_LEFT_RIGHT)
            high_res_img = high_res_img.transpose(Image.FLIP_LEFT_RIGHT)

        # Random vertical flip
        if np.random.rand() > 0.5:
            low_res_img = low_res_img.transpose(Image.FLIP_TOP_BOTTOM)
            high_res_img = high_res_img.transpose(Image.FLIP_TOP_BOTTOM)

        # Random 90-degree rotation
        if np.random.rand() > 0.75:
            k = np.random.choice([1, 2, 3])
            low_res_img = low_res_img.rotate(90 * k, expand=True)
            high_res_img = high_res_img.rotate(90 * k, expand=True)

        # Brightness
        brightness_factor = np.random.uniform(0.85, 1.15)
        enhancer = ImageEnhance.Brightness(low_res_img)
        low_res_img = enhancer.enhance(brightness_factor)
        enhancer = ImageEnhance.Brightness(high_res_img)
        high_res_img = enhancer.enhance(brightness_factor)

        # Contrast
        contrast_factor = np.random.uniform(0.9, 1.1)
        enhancer = ImageEnhance.Contrast(low_res_img)
        low_res_img = enhancer.enhance(contrast_factor)
        enhancer = ImageEnhance.Contrast(high_res_img)
        high_res_img = enhancer.enhance(contrast_factor)

        # Optional JPEG compression artifact augmentation (on low-res only)
        if getattr(self, 'augment_jpeg', False) and np.random.rand() > 0.5:
            q = int(np.random.uniform(40, 90))
            buf = io.BytesIO()
            low_res_img.save(buf, format='JPEG', quality=q)
            buf.seek(0)
            low_res_img = Image.open(buf).convert('RGB')

        # Optional gaussian noise (on low-res only)
        if getattr(self, 'augment_noise', False) and np.random.rand() > 0.5:
            low_np = np.array(low_res_img).astype(np.float32) / 255.0
            sigma = np.random.uniform(0.005, 0.02)
            noise = np.random.normal(0, sigma, low_np.shape).astype(np.float32)
            low_np = np.clip(low_np + noise, 0.0, 1.0)
            low_res_img = Image.fromarray((low_np * 255).astype(np.uint8))

        # Optional blur (on low-res only)
        if getattr(self, 'augment_blur', False) and np.random.rand() > 0.5:
            radius = np.random.uniform(0.5, 1.5)
            low_res_img = low_res_img.filter(ImageFilter.GaussianBlur(radius))

        return low_res_img, high_res_img

    def _paired_random_crop(self, low_res_img, high_res_img, patch_size: int):
        """Crop paired low/high images with consistent 3x spatial mapping."""
        low_w, low_h = low_res_img.size
        high_w, high_h = high_res_img.size

        # Infer scale from current pair (expected 3x)
        scale_x = max(1, high_w // max(1, low_w))
        scale_y = max(1, high_h // max(1, low_h))
        scale = min(scale_x, scale_y)

        crop_w = min(patch_size, low_w)
        crop_h = min(patch_size, low_h)

        if low_w == crop_w:
            x = 0
        else:
            x = np.random.randint(0, low_w - crop_w + 1)

        if low_h == crop_h:
            y = 0
        else:
            y = np.random.randint(0, low_h - crop_h + 1)

        low_crop = low_res_img.crop((x, y, x + crop_w, y + crop_h))

        hx = x * scale
        hy = y * scale
        hw = crop_w * scale
        hh = crop_h * scale
        high_crop = high_res_img.crop((hx, hy, hx + hw, hy + hh))

        return low_crop, high_crop


# ============================================================================
# VALIDATION DATASET (no augmentation)
#Khi huấn luyện, chúng ta dùng augment=True để làm khó mô hình, giúp nó thông minh hơn. 
# Tuy nhiên, khi kiểm tra (Validation), chúng ta cần kết quả ổn định và khách quan để đánh giá
# chính xác độ chính xác của mô hình. Lớp này đảm bảo augment luôn luôn là False.
# ============================================================================
class ValidationSRDataset(Dataset):
    """Same as VideoSRDataset but with augment=False always"""
    
    def __init__(self, 
                 low_res_dir: str,
                 high_res_dir: str,
                 low_res_size: tuple | None = None,
                 high_res_size: tuple | None = None,
                 patch_size: int | None = 120):
        
        self.dataset = VideoSRDataset(
            low_res_dir, high_res_dir,
            low_res_size=low_res_size,
            high_res_size=high_res_size,
            patch_size=patch_size,
            augment=False
        )
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]


# ============================================================================
# PREPARE DATASET FROM VIDEOS (optional)
# ============================================================================
def prepare_dataset_from_videos(
    video_dir: str,
    output_dir: str,
    frame_interval: int = 5,
    train_split: float = 0.8,
    target_height: int = 360
):
    """
    Extract frames from videos and create paired dataset
    
    Tạo low-res từ mỗi frame
    Tạo high-res bằng upscaling frame 3x (dùng INTER_CUBIC)
    """
    from pathlib import Path
    import cv2
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    train_low = output_path / 'train' / 'low'
    train_high = output_path / 'train' / 'high'
    val_low = output_path / 'val' / 'low'
    val_high = output_path / 'val' / 'high'
    
    for d in [train_low, train_high, val_low, val_high]:
        d.mkdir(exist_ok=True, parents=True)
    
    # Find all videos
    video_extensions = {'.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv'}
    video_files = []
    for ext in video_extensions:
        video_files.extend(Path(video_dir).glob(f'**/*{ext}'))
    
    if not video_files:
        print(f"✗ No videos found in {video_dir}")
        return
    
    print(f"✓ Found {len(video_files)} videos")
    
    frame_count = 0
    
    for video_path in tqdm.tqdm(video_files, desc="Processing videos"):
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"✗ Cannot open {video_path}")
            continue
        
        frame_idx = 0
        extracted_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract every frame_interval frames
            if frame_idx % frame_interval == 0:
                # Resize to target height maintaining aspect ratio
                h, w = frame.shape[:2]
                aspect_ratio = w / h
                new_h = target_height
                new_w = int(new_h * aspect_ratio)
                
                # Low-res: 360p
                low_res = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                
                # High-res: 1080p (upscale 3x)
                high_res = cv2.resize(low_res, (new_w * 3, new_h * 3), interpolation=cv2.INTER_CUBIC)
                
                # Save
                filename = f"frame_{frame_count:06d}.jpg"
                
                # Random train/val split
                if np.random.rand() < train_split:
                    cv2.imwrite(str(train_low / filename), low_res)
                    cv2.imwrite(str(train_high / filename), high_res)
                else:
                    cv2.imwrite(str(val_low / filename), low_res)
                    cv2.imwrite(str(val_high / filename), high_res)
                
                frame_count += 1
                extracted_frames += 1
            
            frame_idx += 1
        
        cap.release()
        print(f"  Extracted {extracted_frames} frames from {video_path.name}")
    
    print(f"[OK] Dataset prepared!")
    print(f"  Total frames extracted: {frame_count}")
    print(f"  Train samples: {len(list(train_low.glob('*.jpg')))}")
    print(f"  Val samples: {len(list(val_low.glob('*.jpg')))}")


# ============================================================================
# MAIN TRAINING
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='Train Video Super-Resolution 1080p Model')
    
    # Dataset arguments
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--prepare_from_videos', action='store_true', help='Prepare dataset from videos')
    parser.add_argument('--video_dir', type=str, help='Path to video directory (for --prepare_from_videos)')
    parser.add_argument('--frame_interval', type=int, default=5, help='Frame extraction interval')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--patch_size', type=int, default=120, help='Low-res patch size for training/validation')
    parser.add_argument('--augment_noise', action='store_true', help='Enable gaussian noise augmentation on low-res')
    parser.add_argument('--augment_jpeg', action='store_true', help='Enable JPEG compression augmentation on low-res')
    parser.add_argument('--augment_blur', action='store_true', help='Enable gaussian blur augmentation on low-res')
    parser.add_argument('--denoise', action='store_true', help='Apply denoising pre-filter to low-res inputs')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    
    # Model arguments
    parser.add_argument('--base_channels', type=int, default=64, help='Base channels')
    parser.add_argument('--num_residual_blocks', type=int, default=16, help='Number of residual blocks')
    
    # Output arguments
    parser.add_argument('--model_dir', type=str, default='models', help='Model save directory')
    parser.add_argument('--log_dir', type=str, default='logs', help='Log save directory')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Device setup
    if args.device.lower() == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[OK] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("[OK] Using CPU")
    
    # Prepare dataset if needed
    if args.prepare_from_videos:
        if not args.video_dir:
            raise ValueError("--video_dir required when --prepare_from_videos is set")
        print("\n" + "="*60)
        print("Preparing dataset from videos...")
        print("="*60)
        prepare_dataset_from_videos(
            args.video_dir,
            args.data_dir,
            frame_interval=args.frame_interval,
            train_split=args.train_split
        )
    
    psnr_finetune = os.environ.get('FINE_TUNE_PSNR', '0') == '1'

    # Load datasets
    print("\n" + "="*60)
    print("Loading datasets...")
    print("="*60)
    
    train_dataset = VideoSRDataset(
        str(Path(args.data_dir) / 'train' / 'low'),
        str(Path(args.data_dir) / 'train' / 'high'),
        low_res_size=None,
        high_res_size=None,
        patch_size=args.patch_size,
        augment=not psnr_finetune,
        augment_noise=(args.augment_noise and not psnr_finetune),
        augment_jpeg=(args.augment_jpeg and not psnr_finetune),
        augment_blur=(args.augment_blur and not psnr_finetune),
        denoise=(args.denoise and not psnr_finetune)
    )
    
    val_dataset = ValidationSRDataset(
        str(Path(args.data_dir) / 'val' / 'low'),
        str(Path(args.data_dir) / 'val' / 'high'),
        low_res_size=None,
        high_res_size=None
        ,patch_size=args.patch_size
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True, #Shuffle: Ở tập train, dữ liệu được xáo trộn (shuffle=True) sau mỗi vòng để 
        #AI không học thuộc lòng thứ tự ảnh. Tập val thì không cần xáo trộn để đảm bảo kết quả 
        # kiểm tra nhất quán
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
        #Nếu dùng GPU, thông số này giúp việc chuyển dữ liệu từ RAM lên bộ nhớ GPU nhanh hơn
    )
    
    print(f"[OK] Train dataset: {len(train_dataset)} samples")
    print(f"[OK] Val dataset: {len(val_dataset)} samples")
    
    # Create model
    print("\n" + "="*60)
    print("Creating model...")
    print("="*60)
    
    #Khởi tạo mô hình (Model Creation)
    model = VideoSuperResolution1080p(
        in_channels=3,#số kênh (rgb) 
        out_channels=3,
        base_channels=args.base_channels, #số lượng "bộ lọc" (filters) mà mô hình sử dụng ở mỗi lớp trung gian.
        num_residual_blocks=args.num_residual_blocks, #Các khối này cho phép thông tin từ lớp trước 
        #truyền trực tiếp sang lớp sau (skip connection), giúp AI không bị "quên" chi tiết gốc của 
        # video trong quá trình xử lý quá sâu.
        scale_factor=3 #Đặt cố định là 3 để khớp với mục tiêu nâng cấp từ 360p lên 1080p.
    )
    
    print(f"[OK] Model created")
    print(f"  Base channels: {args.base_channels}")
    print(f"  Residual blocks: {args.num_residual_blocks}")
    print(f"  Scale factor: 3x (360p -> 1080p)")
    
    # Create loss and trainer
    perceptual_weight = 0.1 if device.type == 'cuda' else 0.0
    # Fine-tune PSNR mode: prioritize pixel accuracy over perceptual detail.
    if psnr_finetune:
        print("[FINE-TUNE] PSNR mode enabled: disabling perceptual loss (VGG) and heavy augmentations")
        perceptual_weight = 0.0
        if args.learning_rate >= 1e-4:
            args.learning_rate = 1e-5
            print("[FINE-TUNE] Lowering learning rate to 1e-5 for PSNR fine-tune")
        if args.weight_decay != 0.0:
            args.weight_decay = 0.0
            print("[FINE-TUNE] Setting weight decay to 0.0 for PSNR fine-tune")

    loss_fn = SuperResolutionLoss(device, perceptual_weight=perceptual_weight)
    trainer = VideoSRTrainer( #Đối tượng này sẽ quản lý các kỹ thuật nâng cao như: tối ưu hóa trọng số (Optimizer),
        # lịch trình giảm tốc độ học (LR Scheduler), và lưu lại tiến trình (Checkpointing).
        model,
        loss_fn,
        device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    trainer.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        model_dir=args.model_dir,
        log_dir=args.log_dir
    )


if __name__ == '__main__':
    main()
