from PIL import Image
from pathlib import Path

train_low = Path("video_dataset_prepared_clip7/train/low")
train_high = Path("video_dataset_prepared_clip7/train/high")

# Get first file
low_files = sorted(train_low.glob("*.jpg")) + sorted(train_low.glob("*.png"))
high_files = sorted(train_high.glob("*.jpg")) + sorted(train_high.glob("*.png"))

if low_files and high_files:
    low_img = Image.open(low_files[0])
    high_img = Image.open(high_files[0])
    print(f"Low-res ({low_files[0].name}): {low_img.size}")
    print(f"High-res ({high_files[0].name}): {high_img.size}")
else:
    print("No files found")
