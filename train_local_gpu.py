"""
COMPLETE TRAINING PIPELINE - Local GPU (RTX3070Ti)
===================================================
- Install dependencies
- Extract frames from videos
- Prepare train/val dataset
- Train model on GPU
- Estimate training time
"""

import subprocess
import sys
import os
from pathlib import Path
import time
import shutil


def run_command(cmd, description=""):
    """Run shell command and track time"""
    if description:
        print(f"\n{'='*70}")
        print(f"📦 {description}")
        print(f"{'='*70}")
    
    start = time.time()
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
        elapsed = time.time() - start
        if description:
            print(f"✓ Completed in {elapsed:.1f}s")
        return result.returncode == 0
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("🚀 VIDEO SUPER-RESOLUTION 4K - LOCAL GPU TRAINING SETUP")
    print("="*70)
    print("GPU: RTX3070Ti (8GB VRAM)")
    print("Location:", Path(__file__).resolve().parent)
    
    # ============================================================================
    # STEP 1: Install dependencies
    # ============================================================================
    print("\n" + "="*70)
    print("[STEP 1/4] Installing Dependencies...")
    print("="*70)
    
    requirements_file = Path(__file__).parent / "requirements_sr.txt"
    if requirements_file.exists():
        cmd = f"{sys.executable} -m pip install -r {requirements_file}"
        if not run_command(cmd, "Installing PyTorch, OpenCV, tqdm..."):
            print("⚠️ Warning: Some packages may not have installed. Continuing anyway...")
    else:
        print(f"⚠️ Warning: {requirements_file} not found")
    
    # ============================================================================
    # STEP 2: Extract frames from videos
    # ============================================================================
    print("\n" + "="*70)
    print("[STEP 2/4] Preparing Dataset from Videos...")
    print("="*70)
    
    video_dir = Path(__file__).parent / "video_dataset"
    dataset_prepared_dir = Path(__file__).parent / "video_dataset_prepared"
    
    if not video_dir.exists():
        print(f"✗ Error: {video_dir} not found!")
        return
    
    video_files = list(video_dir.glob("*.mp4"))
    print(f"Found {len(video_files)} video files")
    
    # Import and run dataset preparation
    try:
        import cv2
        from tqdm import tqdm
        import numpy as np
        
        print("\n📹 Extracting frames from videos...")
        
        # Create output directories
        output_dirs = {
            'train_low': dataset_prepared_dir / "train" / "low",
            'train_high': dataset_prepared_dir / "train" / "high",
            'val_low': dataset_prepared_dir / "val" / "low",
            'val_high': dataset_prepared_dir / "val" / "high",
        }
        
        for dir_path in output_dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Determine train/val split
        train_split = 0.8
        num_train = max(1, int(len(video_files) * train_split))
        train_videos = sorted(video_files)[:num_train]
        val_videos = sorted(video_files)[num_train:]
        
        print(f"Train videos: {len(train_videos)}, Val videos: {len(val_videos)}")
        
        total_frames = 0
        frame_interval = 5  # Extract every 5th frame
        
        for video_path in train_videos + val_videos:
            split = "train" if video_path in train_videos else "val"
            
            cap = cv2.VideoCapture(str(video_path))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Calculate target size (360p aspect-aware)
            aspect = frame_width / frame_height
            low_h = 360
            low_w = int(low_h * aspect)
            if low_h % 2 != 0:
                low_h -= 1
            if low_w % 2 != 0:
                low_w -= 1
            
            print(f"\n  📽️  {video_path.name} → {split}/")
            print(f"      Original: {frame_width}x{frame_height}")
            print(f"      Low-res target: {low_w}x{low_h}")
            
            extracted = 0
            frame_idx = 0
            pbar = tqdm(total=frame_count // frame_interval, desc=f"     Frames")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx % frame_interval == 0:
                    frame_name = f"{video_path.stem}_f{extracted:05d}.jpg"
                    
                    # Save high-res
                    high_path = output_dirs[f'{split}_high'] / frame_name
                    cv2.imwrite(str(high_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    
                    # Save low-res
                    low_frame = cv2.resize(frame, (low_w, low_h), interpolation=cv2.INTER_LANCZOS4)
                    low_path = output_dirs[f'{split}_low'] / frame_name
                    cv2.imwrite(str(low_path), low_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    
                    extracted += 1
                    total_frames += 1
                    pbar.update(1)
                
                frame_idx += 1
            
            pbar.close()
            cap.release()
            print(f"      ✓ Extracted {extracted} frames")
        
        print(f"\n✓ Total frames extracted: {total_frames}")
        print(f"✓ Dataset prepared at: {dataset_prepared_dir}")
        
        # Show structure
        print("\n📁 Dataset structure:")
        for split in ["train", "val"]:
            for res in ["low", "high"]:
                path = output_dirs[f'{split}_{res}']
                count = len(list(path.glob("*.jpg")))
                print(f"   {split}/{res}: {count} files")
    
    except Exception as e:
        print(f"✗ Error during frame extraction: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ============================================================================
    # STEP 3: Train model on GPU
    # ============================================================================
    print("\n" + "="*70)
    print("[STEP 3/4] Starting Training on GPU...")
    print("="*70)
    
    try:
        import torch
        print(f"\n✓ PyTorch version: {torch.__version__}")
        print(f"✓ CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Run training script
        train_cmd = f"{sys.executable} train_sr_model.py --data_dir {dataset_prepared_dir} --batch_size 4 --epochs 10"
        
        print(f"\nCommand: {train_cmd}\n")
        
        start_time = time.time()
        run_command(train_cmd, "Running Training Loop")
        elapsed = time.time() - start_time
        
        print(f"\n✓ Training completed in {elapsed/3600:.1f} hours")
        
    except Exception as e:
        print(f"✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
    
    # ============================================================================
    # STEP 4: Training time estimation
    # ============================================================================
    print("\n" + "="*70)
    print("[STEP 4/4] Training Time Estimation")
    print("="*70)
    
    try:
        import torch
        
        # Dataset stats
        train_low = list((dataset_prepared_dir / "train" / "low").glob("*.jpg"))
        val_low = list((dataset_prepared_dir / "val" / "low").glob("*.jpg"))
        
        num_train = len(train_low)
        num_val = len(val_low)
        
        print(f"\n📊 Dataset Stats:")
        print(f"   Training samples: {num_train}")
        print(f"   Validation samples: {num_val}")
        print(f"   Total samples: {num_train + num_val}")
        
        # Hardware specs
        print(f"\n🖥️  Hardware Specs (RTX3070Ti):")
        print(f"   CUDA Cores: 5888")
        print(f"   Memory: 8GB GDDR6X")
        print(f"   Tensor Performance (FP32): ~25 TFLOPS")
        print(f"   Tensor Performance (TF32/AMP): ~160 TFLOPS")
        
        # Training parameters
        batch_size = 4
        epochs = 10  # Test run
        full_epochs = 100  # Full training
        
        print(f"\n⚙️  Training Config:")
        print(f"   Batch size: {batch_size}")
        print(f"   Epochs (test): {epochs}")
        print(f"   Epochs (full): {full_epochs}")
        
        # Estimate throughput
        estimated_throughput = 20  # samples/sec with AMP on RTX3070Ti
        
        # Time estimation
        samples_per_epoch = num_train
        batches_per_epoch = (samples_per_epoch + batch_size - 1) // batch_size
        
        # Include validation (typically ~20% overhead)
        time_per_batch = batch_size / estimated_throughput + 0.1  # +0.1s overhead
        time_per_epoch = batches_per_epoch * time_per_batch * 1.2  # +20% for validation
        
        total_time_test = time_per_epoch * epochs
        total_time_full = time_per_epoch * full_epochs
        
        print(f"\n⏱️  Time Estimation:")
        print(f"\n   Test training ({epochs} epochs):")
        print(f"      {total_time_test/60:.1f} minutes ({total_time_test/3600:.2f} hours)")
        
        print(f"\n   Full training ({full_epochs} epochs):")
        print(f"      {total_time_full/3600:.1f} hours ({total_time_full/3600/24:.1f} days)")
        
        print(f"\n   Per epoch average: {time_per_epoch/60:.1f} minutes")
        
        print(f"\n📈 Training Progress Indicators:")
        print(f"   After epoch 10: {10*time_per_epoch/3600:.1f} hours")
        print(f"   After epoch 30: {30*time_per_epoch/3600:.1f} hours")
        print(f"   After epoch 50: {50*time_per_epoch/3600:.1f} hours")
        
        print(f"\n💡 Tips for faster training:")
        print(f"   ✓ Using Mixed Precision (AMP) - Already enabled")
        print(f"   ✓ Using batch_size=4 - Optimal for RTX3070Ti (8GB)")
        print(f"   ✓ Using CudaAmp - Enabled")
        print(f"   ✓ Gradient accumulation - Can be added if needed")
        
    except Exception as e:
        print(f"Could not estimate time: {e}")
    
    print("\n" + "="*70)
    print("✅ SETUP COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Check logs/ folder for training progress")
    print("2. Models are saved in models/ folder")
    print("3. Best model: models/sr_4k_best.pth")
    print("4. View logs: cat logs/training_*.txt")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
