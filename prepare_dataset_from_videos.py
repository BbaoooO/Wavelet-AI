"""
Video Frame Extraction & Dataset Preparation
==============================================
Tách frames từ video files và tổ chức thành cấu trúc train/val phù hợp cho training.

Cấu trúc output:
video_dataset_prepared/
├── train/
│   ├── low/     (360p downscaled images)
│   └── high/    (Original resolution images)
├── val/
│   ├── low/
│   └── high/
"""

import cv2
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from typing import Tuple, List
import argparse


def _normalize_video_names(*value_groups) -> List[str] | None:
    names: List[str] = []

    for value_group in value_groups:
        if not value_group:
            continue

        for value in value_group:
            if value is None:
                continue

            if isinstance(value, (list, tuple, set)):
                candidates = value
            else:
                candidates = str(value).split(",")

            for candidate in candidates:
                name = str(candidate).strip()
                if name:
                    names.append(name)

    if not names:
        return None

    return list(dict.fromkeys(names))


class VideoFrameExtractor:
    """Extract frames từ video files và downscale appropriately"""
    
    def __init__(self, 
                 video_dir: str = "video_dataset",
                 output_dir: str = "video_dataset_prepared",
                 train_split: float = 0.8, #chia thành 80/20 để train/test
                 frame_interval: int = 5,  # Extract every 5th frame để giảm redundancy
                 target_360p_size: Tuple[int, int] = (360, 360), #kích thước mục tiêu của lowres
                 video_names: List[str] | None = None,
                 frame_level_split: bool = True,
                 scale_factor: int = 3):
        """
        Args:
            video_dir: Thư mục chứa video files
            output_dir: Thư mục output cho prepared dataset
            train_split: Tỷ lệ train/val (0.8 = 80% train, 20% val)
            frame_interval: Số frame cách nhau để extract (skip frames)
            target_360p_size: Target size cho "low" resolution images
        """
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.train_split = train_split
        self.frame_interval = frame_interval
        self.target_360p_size = target_360p_size
        self.video_names = set(video_names) if video_names else None
        self.frame_level_split = frame_level_split
        self.scale_factor = scale_factor
        
        # Create output directories
        self._create_directories()
    
    def _create_directories(self):
        """Tạo cấu trúc thư mục output"""
        dirs = [
            self.output_dir / "train" / "low",
            self.output_dir / "train" / "high",
            self.output_dir / "val" / "low",
            self.output_dir / "val" / "high",
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Created output directories at {self.output_dir}")
    
    def _get_optimal_downscale(self, frame_shape: Tuple[int, int]) -> Tuple[int, int]:
        """
        Tính optimal size cho low resolution image
        Giữ aspect ratio, downscale tới ~360p
        """
        h, w = frame_shape
        aspect_ratio = w / h
        
        # Target height = 360
        target_h = 360
        target_w = int(target_h * aspect_ratio)
        
        # Ensure dimensions are even (required by DWT)
        if target_h % 2 != 0:
            target_h -= 1
        if target_w % 2 != 0:
            target_w -= 1
        
        return (target_w, target_h)  # OpenCV uses (width, height)
    
    def extract_frames_from_video(self, video_path: Path, is_train: bool = True) -> int:
        """
        Extract frames từ một video file
        
        Returns:
            Number of frames extracted
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"✗ Could not open video: {video_path}")
            return 0
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Determine split (train/val)
        split = "train" if is_train else "val"
        
        # Get target sizes
        low_w, low_h = self._get_optimal_downscale((frame_height, frame_width))
        
        extracted = 0
        frame_idx = 0
        
        print(f"\n📹 Processing {video_path.name}")
        print(f"   Original size: {frame_width}x{frame_height}")
        print(f"   Low-res target: {low_w}x{low_h}")
        print(f"   Total frames: {frame_count}, extracting every {self.frame_interval}th frame")
        
        pbar = tqdm(total=frame_count // self.frame_interval, desc=f"   Extracting frames")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_idx % self.frame_interval == 0:
                if self.frame_level_split:
                    split = "train" if np.random.rand() < self.train_split else "val"

                # Save high resolution target as 3x upscale of the low-res frame
                frame_name = f"{video_path.stem}_frame_{extracted:05d}.jpg"
                # Save low resolution (downscaled to ~360p)
                low_frame = cv2.resize(frame, (low_w, low_h), interpolation=cv2.INTER_LANCZOS4)
                #thuật tóan LANC (thuật toán nội suy)
                high_frame = cv2.resize(
                    low_frame,
                    (low_w * self.scale_factor, low_h * self.scale_factor),
                    interpolation=cv2.INTER_CUBIC,
                    #thuật toán cubic 
                )

                high_path = self.output_dir / split / "high" / frame_name
                low_path = self.output_dir / split / "low" / frame_name
                
                cv2.imwrite(str(high_path), high_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(low_path), low_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                extracted += 1
                pbar.update(1)
            
            frame_idx += 1
        
        pbar.close()
        cap.release()
        
        print(f"   ✓ Extracted {extracted} frames")
        return extracted
    
    def prepare_dataset(self):
        """
        Main function: Extract frames từ tất cả videos và chia train/val
        """
        # Find all video files
        video_files = sorted(list(self.video_dir.glob("*.mp4")))

        if self.video_names is not None:
            video_files = [video for video in video_files if video.name in self.video_names]
        
        if not video_files:
            print(f"✗ No .mp4 files found in {self.video_dir}")
            return
        
        print(f"\n{'='*70}")
        print(f"VIDEO FRAME EXTRACTION & DATASET PREPARATION")
        print(f"{'='*70}")
        print(f"Found {len(video_files)} video files")
        
        # Determine train/val split
        num_train = max(1, int(len(video_files) * self.train_split))
        train_videos = video_files[:num_train]
        val_videos = video_files[num_train:]

        print(f"Train videos: {len(train_videos)}, Val videos: {len(val_videos)}")

        # Extract frames
        total_train_frames = 0
        total_val_frames = 0

        if self.frame_level_split:
            print(f"\n{'─'*70}")
            print(f"EXTRACTING FRAMES WITH FRAME-LEVEL TRAIN/VAL SPLIT")
            print(f"{'─'*70}")

            for video in video_files:
                frames = self.extract_frames_from_video(video, is_train=True)
                # Count files after extraction because frame-level split can send frames to either folder
                total_train_frames = len(list((self.output_dir / 'train' / 'low').glob('*.jpg')))
                total_val_frames = len(list((self.output_dir / 'val' / 'low').glob('*.jpg')))
        else:
            print(f"\n{'─'*70}")
            print(f"EXTRACTING TRAINING FRAMES")
            print(f"{'─'*70}")

            for video in train_videos:
                frames = self.extract_frames_from_video(video, is_train=True)
                total_train_frames += frames

            print(f"\n{'─'*70}")
            print(f"EXTRACTING VALIDATION FRAMES")
            print(f"{'─'*70}")

            for video in val_videos:
                frames = self.extract_frames_from_video(video, is_train=False)
                total_val_frames += frames
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"DATASET PREPARATION COMPLETE")
        print(f"{'='*70}")
        print(f"Total training frames: {total_train_frames}")
        print(f"Total validation frames: {total_val_frames}")
        print(f"Output directory: {self.output_dir.absolute()}")
        
        # Verify structure
        self._verify_dataset_structure()
    
    def _verify_dataset_structure(self):
        """Kiểm tra và hiển thị cấu trúc dataset"""
        print(f"\n{'─'*70}")
        print(f"DATASET STRUCTURE VERIFICATION")
        print(f"{'─'*70}")
        
        for split in ["train", "val"]:
            for res_type in ["low", "high"]:
                path = self.output_dir / split / res_type
                files = list(path.glob("*.jpg"))
                print(f"{split}/{res_type}: {len(files)} files")
        
        return True


def main():
    parser = argparse.ArgumentParser(description="Extract frames from videos for SR training")
    parser.add_argument("--video_dir", type=str, default="video_dataset",
                       help="Directory containing video files")
    parser.add_argument("--output_dir", type=str, default="video_dataset_prepared",
                       help="Output directory for prepared dataset")
    parser.add_argument("--train_split", type=float, default=0.8,
                       help="Train/val split ratio")
    parser.add_argument("--frame_interval", type=int, default=5,
                       help="Extract every Nth frame")
    parser.add_argument("--video_name", action="append", default=None,
                       help="Optional video filename to include. Repeat this flag for multiple clips.")
    parser.add_argument("--video_names", nargs="+", default=None,
                       help="Optional list of video filenames to include in one flag.")
    parser.add_argument("--frame_level_split", action="store_true", default=True,
                       help="Split frames into train/val by frame instead of by video (default: true)")
    parser.add_argument("--scale_factor", type=int, default=3,
                       help="Upscale factor for high-res targets")
    
    args = parser.parse_args()
    
    video_names = _normalize_video_names(args.video_name, args.video_names)

    extractor = VideoFrameExtractor(
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        train_split=args.train_split,
        frame_interval=args.frame_interval,
        video_names=video_names,
        frame_level_split=args.frame_level_split,
        scale_factor=args.scale_factor
    )
    
    extractor.prepare_dataset()


if __name__ == "__main__":
    main()
