# 📋 KAGGLE COMMANDS - COPY & PASTE READY

## **STEP 1: PowerShell Commands (Local Machine)**

### Command 1A: Create ZIP
```powershell
cd "d:\visual studio code\LopAINangCao"
$files = @("train_sr_model.py", "video_super_resolution_4k.py", "inference_sr_model.py", "requirements_sr.txt")
Compress-Archive -Path $files -DestinationPath sr_4k_kaggle.zip -Force
Write-Host "✅ sr_4k_kaggle.zip created!"
```

### Command 1B: Install Kaggle CLI
```powershell
pip install kaggle
```

### Command 1C: Upload Dataset (Optional - CLI version)
```powershell
# Make sure kaggle.json is at: C:\Users\<YourUsername>\.kaggle\kaggle.json

# Upload videos
kaggle datasets create `
  -p "d:\visual studio code\LopAINangCao\video_dataset" `
  --dataset-slug=your-username/video-sr-4k-source `
  --dir-mode tar

# Upload code
kaggle datasets create `
  -p "d:\visual studio code\LopAINangCao" `
  --file-pattern="sr_4k_kaggle.zip" `
  --dataset-slug=your-username/video-sr-4k-code `
  --dir-mode tar
```

---

## **STEP 2: Kaggle Notebook Cells**

### CELL 1: Install & Extract
```python
import os, sys
from pathlib import Path

!mkdir -p /kaggle/working/extracted_code
!mkdir -p /kaggle/working/video_dataset_prepared

!unzip -q /kaggle/input/video-sr-4k-code/sr_4k_kaggle.zip -d /kaggle/working/extracted_code
print("✅ Code extracted")

!pip install -q torch torchvision PyWavelets tqdm pillow opencv-python

sys.path.insert(0, "/kaggle/working/extracted_code")
print("✅ Dependencies installed")
```

### CELL 2: Prepare Dataset
```python
import subprocess

cmd = [
    "python",
    "/kaggle/working/extracted_code/train_sr_model.py",
    "--data_dir", "/kaggle/input/video-sr-4k-source",
    "--prepare_from_videos",
    "--prepared_dir", "/kaggle/working/video_dataset_prepared",
    "--batch_size", "2",
    "--epochs", "30",
    "--frame_interval", "5",
    "--train_split", "0.8",
    "--model_dir", "/kaggle/working/models",
    "--log_dir", "/kaggle/working/logs"
]

print("🚀 Starting Dataset Preparation...")
result = subprocess.run(cmd)
print(f"✅ Dataset preparation finished (exit code: {result.returncode})")
```

### CELL 3A: Train (Single GPU - T4 x1)
```python
import subprocess

cmd = [
    "python",
    "/kaggle/working/extracted_code/train_sr_model.py",
    "--data_dir", "/kaggle/working/video_dataset_prepared",
    "--batch_size", "2",
    "--epochs", "30",
    "--model_dir", "/kaggle/working/models",
    "--log_dir", "/kaggle/working/logs"
]

print("🎯 Training 30 Epochs on T4 x1...")
result = subprocess.run(cmd)
print(f"✅ Training finished (exit code: {result.returncode})")
print("\n⏱️ Estimated time: 7-11 hours")
```

### CELL 3B: Train (Dual GPU - T4 x2) ⭐ FASTER
```python
import subprocess
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

cmd = [
    "python",
    "/kaggle/working/extracted_code/train_sr_model.py",
    "--data_dir", "/kaggle/working/video_dataset_prepared",
    "--batch_size", "4",
    "--epochs", "30",
    "--model_dir", "/kaggle/working/models",
    "--log_dir", "/kaggle/working/logs"
]

print("🚀 Training 30 Epochs on T4 x2...")
result = subprocess.run(cmd)
print(f"✅ Training finished (exit code: {result.returncode})")
print("\n⏱️ Estimated time: 4-6 hours")
```

### CELL 4: List Models & Logs
```python
from pathlib import Path

model_dir = Path("/kaggle/working/models")
log_dir = Path("/kaggle/working/logs")

if model_dir.exists():
    models = list(model_dir.glob("*.keras"))
    print(f"✅ Found {len(models)} model(s):")
    for m in sorted(models):
        size_mb = m.stat().st_size / (1024*1024)
        print(f"  - {m.name} ({size_mb:.2f} MB)")
else:
    print("❌ No models found")

if log_dir.exists():
    logs = list(log_dir.glob("*.txt"))
    print(f"\n✅ Found {len(logs)} log(s):")
    for l in logs:
        print(f"  - {l.name}")
```

---

## **STEP 3: Local Inference (After Download)**

### Command 3A: Single Image
```bash
python inference_sr_model.py \
  --checkpoint artifacts/sr_4k_30epoch.keras \
  --input_dir demo_inputs \
  --output_dir demo_outputs \
  --mode single_image
```

### Command 3B: Batch Processing
```bash
python inference_sr_model.py \
  --checkpoint artifacts/sr_4k_30epoch.keras \
  --input_dir demo_inputs \
  --output_dir demo_outputs \
  --mode batch
```

---

## **STEP 4: Fine-Tune (Optional - Resume Training)**

```bash
python train_sr_model.py \
  --data_dir "video_dataset_prepared" \
  --batch_size 2 \
  --epochs 50 \
  --resume_from_checkpoint \
  --model_dir models \
  --log_dir logs
```

---

## **QUICK DECISION TABLE**

| GPU | Command | Time | Speed | VRAM |
|-----|---------|------|-------|------|
| **T4 x1** | CELL 3A | 7-11h | Baseline | 16GB |
| **T4 x2** | CELL 3B | 4-6h | 🚀 3x faster | 32GB |

**Recommend: T4 x2 if available, else T4 x1**

---

## **TROUBLESHOOTING COMMANDS**

### Check GPU
```python
import torch
print(f"GPUs available: {torch.cuda.device_count()}")
print(f"GPU 0: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"CUDA version: {torch.version.cuda}")
```

### Check Dataset Size
```python
from pathlib import Path
train_dir = Path("/kaggle/working/video_dataset_prepared/train/low")
val_dir = Path("/kaggle/working/video_dataset_prepared/val/low")

train_count = len(list(train_dir.glob("*.png")))
val_count = len(list(val_dir.glob("*.png")))

print(f"Training images: {train_count}")
print(f"Validation images: {val_count}")
```

### Check GPU Memory Usage
```python
import torch
print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

---

## **FILE LOCATION REFERENCE**

| Item | Path |
|------|------|
| **Local Code** | `d:\visual studio code\LopAINangCao\` |
| **Local ZIP** | `d:\visual studio code\LopAINangCao\sr_4k_kaggle.zip` |
| **Local Videos** | `d:\visual studio code\LopAINangCao\video_dataset\` |
| **Local Artifacts** | `d:\visual studio code\LopAINangCao\artifacts\` |
| **Kaggle Dataset 1** | `/kaggle/input/video-sr-4k-source/` |
| **Kaggle Dataset 2** | `/kaggle/input/video-sr-4k-code/` |
| **Kaggle Working** | `/kaggle/working/` |
| **Kaggle Output** | `/kaggle/working/models/` |

---

**Done! Copy & paste commands as needed! 🚀**
