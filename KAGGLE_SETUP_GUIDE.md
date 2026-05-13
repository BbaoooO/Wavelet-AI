# 🚀 HƯỚNG DẪN UPLOAD & TRAINING KAGGLE (T4x2 GPU)

> **Cập nhật**: 30 Epoch, T4x2 GPU, ~7-11 giờ training

---

## **PHẦN 1: CHUẨN BỊ FILE (5 PHÚT)**

### File Cần Upload

```
📁 Project Files (Zip thành sr_4k_kaggle.zip):
├── train_sr_model.py              ✅ Training script
├── video_super_resolution_4k.py   ✅ Model architecture
├── inference_sr_model.py          ✅ Inference (nếu cần sau)
├── requirements_sr.txt            ✅ Dependencies
└── TRAINING_LOG.txt               ℹ️ (tùy chọn, ghi chú)
```

### Cách Tạo ZIP

**Windows PowerShell:**
```powershell
cd "d:\visual studio code\LopAINangCao"
$files = @(
    "train_sr_model.py",
    "video_super_resolution_4k.py",
    "inference_sr_model.py",
    "requirements_sr.txt"
)
Compress-Archive -Path $files -DestinationPath sr_4k_kaggle.zip -Force
Write-Host "✅ ZIP created: sr_4k_kaggle.zip"
```

---

## **PHẦN 2: UPLOAD VIDEO & TẠO DATASET (10 PHÚT)**

### 2A. Upload Video MP4 lên Kaggle Dataset

1. **Vào Kaggle** → https://kaggle.com/settings/account
   - Tìm API Token → Download `kaggle.json`
   - Lưu vào: `C:\Users\<YourUsername>\.kaggle\kaggle.json`

2. **Upload Video bằng Terminal:**
   ```powershell
   # Windows PowerShell
   pip install kaggle
   
   # Copy video files (9 MP4 của bạn)
   cd "d:\visual studio code\LopAINangCao\video_dataset"
   ls *.mp4  # Check file
   
   # Create Kaggle dataset
   kaggle datasets create -p "."  `
     --dataset-slug=your-username/video-sr-4k-source  `
     --dir-mode tar
   ```
   
   **Nếu error**, tạo manual tại: https://kaggle.com/datasets/create
   - Title: `video-sr-4k-source`
   - Upload folder chứa 9 MP4

### 2B. Verify Dataset Created

```
https://kaggle.com/datasets/your-username/video-sr-4k-source
```

---

## **PHẦN 3: UPLOAD CODE ZIP LÊN KAGGLE (5 PHÚT)**

1. **Vào Kaggle** → https://kaggle.com/settings/account
2. **"Create" → "Dataset"**
3. **Upload file:**
   - File: `sr_4k_kaggle.zip` (tạo ở Bước 1)
   - Dataset name: `video-sr-4k-code`
4. **Make public** (nếu muốn dễ access)

---

## **PHẦN 4: TẠO KAGGLE NOTEBOOK (10 PHÚT)**

1. **Vào** → https://kaggle.com/code/create/notebook
2. **Đổi tên:** `Video-SR-4K-Training-30Epoch`
3. **Chọn GPU:** 
   - Accelerator: **GPU (T4 x2)** ✅ (nếu có)
   - Nếu không có T4x2, dùng T4 x1 cũng được
4. **Enable Internet:** ON (để download model weights)

---

## **PHẦN 5: NOTEBOOK CODE**

**Copy-paste toàn bộ code dưới đây vào Kaggle Notebook:**

```python
# ============================================================================
# CELL 1: Mount & Install
# ============================================================================
import os
import sys
from pathlib import Path

# Mount Kaggle datasets
!mkdir -p /kaggle/working/extracted_code
!mkdir -p /kaggle/working/video_dataset_prepared

# Unzip code
!unzip -q /kaggle/input/video-sr-4k-code/sr_4k_kaggle.zip -d /kaggle/working/extracted_code
print("✅ Code extracted")

# Install dependencies
!pip install -q torch torchvision PyWavelets tqdm pillow opencv-python

# Add paths
sys.path.insert(0, "/kaggle/working/extracted_code")
print("✅ Dependencies installed")

# ============================================================================
# CELL 2: Prepare Dataset from Videos (Auto)
# ============================================================================
import subprocess

# Prepare dataset from MP4 videos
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

**Nếu cần "an tâm" hơn (ít frame hơn), dùng `frame_interval 8`:**
```python
# ... replace "--frame_interval", "5" with:
    "--frame_interval", "8",
```

---

## **PHẦN 6: CHẠY TRAINING**

### **Option A: Single GPU (T4 x1)**

```python
# ============================================================================
# CELL 3: Train (Single GPU - Default)
# ============================================================================
import subprocess

cmd = [
    "python",
    "/kaggle/working/extracted_code/train_sr_model.py",
    "--data_dir", "/kaggle/working/video_dataset_prepared",
    "--batch_size", "2",
    "--epochs", "30",
    "--model_dir", "/kaggle/working/models",
    "--log_dir", "/kaggle/working/logs",
    "--resume_from_checkpoint"  # Nếu muốn resume
]

print("🎯 Training 30 Epochs on T4...")
result = subprocess.run(cmd)
print(f"✅ Training finished (exit code: {result.returncode})")
```

**Ước tính:**
- ~7-11 giờ (phụ thuộc frame_interval)
- Output: Model saved tại `/kaggle/working/models/`

### **Option B: Dual GPU (T4 x2) - NHANH HƠN** 🚀

```python
# ============================================================================
# CELL 3: Train (Multi-GPU - Faster)
# ============================================================================
import subprocess
import os

# Enable multi-GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

cmd = [
    "python",
    "/kaggle/working/extracted_code/train_sr_model.py",
    "--data_dir", "/kaggle/working/video_dataset_prepared",
    "--batch_size", "4",  # Bigger batch with 2 GPUs
    "--epochs", "30",
    "--model_dir", "/kaggle/working/models",
    "--log_dir", "/kaggle/working/logs"
]

print("🚀 Training 30 Epochs on T4x2 (Dual GPU)...")
result = subprocess.run(cmd)
print(f"✅ Training finished (exit code: {result.returncode})")
```

**Ước tính:**
- ~4-6 giờ (nhanh hơn vì chia 2 GPU)
- Batch size 4 → tính toán nhanh hơn

---

## **PHẦN 7: DOWNLOAD & SAVE MODEL**

```python
# ============================================================================
# CELL 4: Download Best Model
# ============================================================================
from pathlib import Path
import shutil

model_dir = Path("/kaggle/working/models")
log_dir = Path("/kaggle/working/logs")

# List models
if model_dir.exists():
    models = list(model_dir.glob("*.keras"))
    print(f"✅ Found {len(models)} model(s):")
    for m in sorted(models):
        size_mb = m.stat().st_size / (1024*1024)
        print(f"  - {m.name} ({size_mb:.2f} MB)")
else:
    print("❌ No models found")

# Logs
if log_dir.exists():
    logs = list(log_dir.glob("*.txt"))
    print(f"\n✅ Found {len(logs)} log(s):")
    for l in logs:
        print(f"  - {l.name}")
```

---

## **PHẦN 8: CHECKLIST TRƯỚC CHẠY**

- [ ] Kaggle API token saved (`C:\Users\<You>\.kaggle\kaggle.json`)
- [ ] 9 video MP4 uploaded as Dataset: `video-sr-4k-source`
- [ ] Code ZIP uploaded as Dataset: `video-sr-4k-code`
- [ ] Kaggle Notebook created & GPU (T4x2) selected
- [ ] Internet enabled in Notebook settings
- [ ] All 5 code cells copied into Notebook
- [ ] Notebook runs without error (test Cell 1-2 first)

---

## **PHẦN 9: THỜI GIAN DỰA KIẾN**

| Phase | Thời Gian |
|-------|-----------|
| Cell 1: Install + Extract | ~1-2 phút |
| Cell 2: Prepare Dataset | ~5-10 phút |
| Cell 3: Train 30 Epoch | **~4-6h** (T4x2) hoặc **~7-11h** (T4x1) |
| Cell 4: Download | ~1 phút |
| **TOTAL** | **~4-6 giờ** (T4x2) hoặc **~7-11 giờ** (T4x1) |

✅ **All safe within 30h Kaggle quota**

---

## **PHẦN 10: TROUBLESHOOTING**

### **Error: Dataset not found**
```
→ Check: https://kaggle.com/datasets/your-username/video-sr-4k-source
→ Make sure dataset is LISTED (may take 1-2 minutes)
→ Try referencing `/kaggle/input/<exact-dataset-id>/`
```

### **Error: Out of Memory (OOM)**
```
→ Reduce batch_size from 4 to 2
→ Increase frame_interval from 5 to 8 (fewer frames)
→ Use single T4 instead of dual
```

### **Error: Training too slow**
```
→ Increase batch_size: 2 → 4
→ Use T4x2 instead of T4x1
→ Reduce frame_interval: 8 → 5 (more frames, faster per-epoch)
```

### **Training interrupted / Timeout**
```
→ Save checkpoint: Model auto-saves every epoch
→ Resume: Add "--resume_from_checkpoint" flag
→ Request more GPU quota in Kaggle settings
```

---

## **PHẦN 11: SAU KHI TRAINING XONG**

1. **Download model:**
   - Vào Notebook → Output → Download `models/sr_4k_30epoch.keras`

2. **Chạy inference locally:**
   ```bash
   python inference_sr_model.py \
     --checkpoint models/sr_4k_30epoch.keras \
     --input_dir demo_inputs \
     --output_dir demo_outputs \
     --mode single_image
   ```

3. **Fine-tune (tuỳ chọn):**
   - Load checkpoint 30-epoch → Train thêm 20 epoch
   - Command: `--resume_from_checkpoint --epochs 50`

---

## **QUICK REFERENCE: Lệnh Tóm Tắt**

```bash
# 1. Tạo ZIP local
Compress-Archive -Path train_sr_model.py, video_super_resolution_4k.py, inference_sr_model.py, requirements_sr.txt -DestinationPath sr_4k_kaggle.zip

# 2. Upload dataset (nếu dùng CLI)
kaggle datasets create -p "d:\visual studio code\LopAINangCao\video_dataset" --dataset-slug=your-username/video-sr-4k-source --dir-mode tar

# 3. Kaggle Notebook → Run 5 cells (copy từ PHẦN 5)

# 4. Download model & Done! ✅
```

---

**Bạn hỏi gì chưa hiểu được không? Tôi sẽ hướng dẫn chi tiết từng bước! 🚀**
