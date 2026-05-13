from PIL import Image
from pathlib import Path
import os

# Sizes target (3x upscale)
LOW_SIZE = (360, 360)    # Input (upscaled to this)
HIGH_SIZE = (1080, 1080) # Output (3x)

train_low = Path("video_dataset_prepared_clip7/train/low")
train_high = Path("video_dataset_prepared_clip7/train/high")
val_low = Path("video_dataset_prepared_clip7/val/low")
val_high = Path("video_dataset_prepared_clip7/val/high")

def resize_dir(src_dir, target_size):
    """Resize all images in directory to target size"""
    files = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png"))
    for f in files:
        img = Image.open(f)
        resized = img.resize(target_size, Image.LANCZOS)
        resized.save(f)
        print(f"  Resized {f.name} → {target_size}")

print("Resizing LOW-RES to 360x360...")
resize_dir(train_low, LOW_SIZE)
resize_dir(val_low, LOW_SIZE)

print("Resizing HIGH-RES to 1080x1080...")
resize_dir(train_high, HIGH_SIZE)
resize_dir(val_high, HIGH_SIZE)

print("[OK] Dataset resized successfully!")
