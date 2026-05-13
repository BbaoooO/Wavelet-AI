import os
import shutil
from pathlib import Path
import random

# Config
train_dir = Path("video_dataset_prepared_clip7/train")
val_dir = Path("video_dataset_prepared_clip7/val")

# Create val dirs
(val_dir / "low").mkdir(parents=True, exist_ok=True)
(val_dir / "high").mkdir(parents=True, exist_ok=True)

# Get all files from train
low_files = sorted((train_dir / "low").glob("*.jpg")) + sorted((train_dir / "low").glob("*.png"))
high_files = sorted((train_dir / "high").glob("*.jpg")) + sorted((train_dir / "high").glob("*.png"))

# Create mapping by stem
low_map = {f.stem: f for f in low_files}
high_map = {f.stem: f for f in high_files}

# Get common stems
common_stems = sorted(set(low_map.keys()) & set(high_map.keys()))

print(f"Total paired samples: {len(common_stems)}")

# Split 80-20 (val = 20%)
val_count = max(1, len(common_stems) // 5)  # At least 1 validation sample
random.seed(42)
val_stems = random.sample(common_stems, val_count)

# Copy to val
for stem in val_stems:
    low_src = low_map[stem]
    high_src = high_map[stem]
    
    shutil.copy(str(low_src), str(val_dir / "low" / low_src.name))
    shutil.copy(str(high_src), str(val_dir / "high" / high_src.name))
    
    # Remove from train
    low_src.unlink()
    high_src.unlink()

print(f"[OK] Split dataset: {len(common_stems) - val_count} train, {val_count} val")
