# ============================================================
# KAGGLE INFERENCE NOTEBOOK — Video Super-Resolution 4K
# ============================================================
# Copy từng cell vào Kaggle Notebook (Python).
# Attach 3 datasets:
#   1. video-sr-4k-model   → chứa sr_4k_best.pth
#   2. video-sr-4k-code    → chứa sr_4k_kaggle_inference.zip
#   3. video-sr-4k-source  → chứa các video input (clip_1..9.mp4)
# GPU: T4 x1 hoặc T4 x2 | Internet: ON
# ============================================================


# ─────────────────────────────────────────────────────────────
# CELL 1 — Kiểm tra GPU & discover input paths
# ─────────────────────────────────────────────────────────────
import os, sys
from pathlib import Path

import torch
print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.version.cuda}")
print(f"GPU count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

print("\n── /kaggle/input datasets ──")
for d in sorted(Path("/kaggle/input").iterdir()):
    files = list(d.rglob("*"))
    print(f"  {d.name}/  ({len(files)} files)")


# ─────────────────────────────────────────────────────────────
# CELL 2 — Thiết lập đường dẫn (tự động phát hiện)
# ─────────────────────────────────────────────────────────────
def find_input(keywords, pattern="*"):
    """Find first file/dir in /kaggle/input whose parent name matches any keyword."""
    base = Path("/kaggle/input")
    for d in base.iterdir():
        if any(k in d.name.lower() for k in keywords):
            hits = list(d.rglob(pattern)) if pattern != "*" else [d]
            if hits:
                return str(hits[0])
    return None

# ── Model ──────────────────────────────────────────────────
MODEL_PATH = find_input(["model", "sr-4k-model", "sr4k"], "*.pth")
if MODEL_PATH is None:
    # Fallback: tìm bất kỳ .pth nào trong /kaggle/input
    hits = list(Path("/kaggle/input").rglob("*.pth"))
    MODEL_PATH = str(hits[0]) if hits else None
print(f"MODEL_PATH  : {MODEL_PATH}")

# ── Code ZIP ───────────────────────────────────────────────
CODE_ZIP = find_input(["code", "sr-4k-code"], "*.zip")
if CODE_ZIP is None:
    hits = list(Path("/kaggle/input").rglob("*.zip"))
    CODE_ZIP = str(hits[0]) if hits else None
print(f"CODE_ZIP    : {CODE_ZIP}")

# ── Video input directory ──────────────────────────────────
VIDEO_DIR = find_input(["source", "video", "sr-4k-source"], "*.mp4")
if VIDEO_DIR:
    VIDEO_DIR = str(Path(VIDEO_DIR).parent)
else:
    # Thư mục chứa video nếu không tìm thấy file .mp4
    for d in Path("/kaggle/input").iterdir():
        if any(k in d.name.lower() for k in ["source", "video"]):
            VIDEO_DIR = str(d); break
print(f"VIDEO_DIR   : {VIDEO_DIR}")

# ── Output ─────────────────────────────────────────────────
OUTPUT_DIR = "/kaggle/working/output_videos"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
print(f"OUTPUT_DIR  : {OUTPUT_DIR}")

assert MODEL_PATH and Path(MODEL_PATH).exists(), "❌ Model .pth không tìm thấy!"
assert CODE_ZIP   and Path(CODE_ZIP).exists(),   "❌ Code ZIP không tìm thấy!"
assert VIDEO_DIR  and Path(VIDEO_DIR).exists(),  "❌ Video input directory không tìm thấy!"
print("\n✅ All paths validated!")


# ─────────────────────────────────────────────────────────────
# CELL 3 — Cài đặt thư viện & giải nén code
# ─────────────────────────────────────────────────────────────
import subprocess, shutil

# Cài thư viện
print("Installing dependencies...")
subprocess.run(
    ["pip", "install", "-q", "PyWavelets", "opencv-python", "tqdm", "Pillow"],
    check=True
)
print("✅ Dependencies installed")

# Giải nén code
CODE_ROOT = "/kaggle/working/sr_code"
shutil.rmtree(CODE_ROOT, ignore_errors=True)
Path(CODE_ROOT).mkdir(parents=True, exist_ok=True)
subprocess.run(["unzip", "-q", "-o", CODE_ZIP, "-d", CODE_ROOT], check=True)

# Kiểm tra các file cần thiết
required = ["video_super_resolution_4k.py", "inference_sr_model.py"]
for fname in required:
    found = list(Path(CODE_ROOT).rglob(fname))
    if not found:
        raise FileNotFoundError(f"❌ Không tìm thấy {fname} trong ZIP!")
    # Di chuyển lên root nếu nằm trong subfolder
    if found[0].parent != Path(CODE_ROOT):
        shutil.copy(found[0], CODE_ROOT)
    print(f"  ✓ {fname}")

sys.path.insert(0, CODE_ROOT)
print(f"\n✅ Code extracted to {CODE_ROOT}")
print(f"   Files: {[f.name for f in Path(CODE_ROOT).glob('*.py')]}")


# ─────────────────────────────────────────────────────────────
# CELL 4 — Chạy inference trên tất cả video
# ─────────────────────────────────────────────────────────────
import subprocess

result = subprocess.run(
    [
        "python", f"{CODE_ROOT}/inference_sr_model.py",
        "--model",      MODEL_PATH,
        "--mode",       "video",
        "--input",      VIDEO_DIR,
        "--output",     OUTPUT_DIR,
        "--scale",      "2.0",        # ← 2× upscale (thay bằng 4.0 nếu muốn 4K)
        "--frame_skip", "1",          # ← xử lý mọi frame (tăng lên 2/3 để nhanh hơn)
        "--recursive",
    ],
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)

print(result.stdout)
print(f"\nReturn code: {result.returncode}")
if result.returncode != 0:
    print("❌ Inference failed! Xem log ở trên để debug.")
else:
    print("✅ Inference hoàn tất!")


# ─────────────────────────────────────────────────────────────
# CELL 5 — Kiểm tra output & thống kê
# ─────────────────────────────────────────────────────────────
out_dir = Path(OUTPUT_DIR)
videos  = sorted(out_dir.glob("*.mp4"))

print(f"=== Output Videos ({len(videos)} files) ===")
total_mb = 0
for v in videos:
    mb = v.stat().st_size / (1024 * 1024)
    total_mb += mb
    print(f"  {v.name:<35}  {mb:6.1f} MB")

print(f"\nTotal: {total_mb:.1f} MB")
print(f"\nDownload từ: Notebook → Output tab → output_videos/")


# ─────────────────────────────────────────────────────────────
# CELL 6 (OPTIONAL) — Quick test: chỉ 30 frames của clip_1
# ─────────────────────────────────────────────────────────────
# Bỏ comment cell này để test nhanh trước khi chạy full batch
#
# test_video = sorted(Path(VIDEO_DIR).glob("*.mp4"))[0]
# result = subprocess.run(
#     [
#         "python", f"{CODE_ROOT}/inference_sr_model.py",
#         "--model",      MODEL_PATH,
#         "--mode",       "video",
#         "--input",      str(test_video),
#         "--output",     "/kaggle/working/test_30frames_sr.mp4",
#         "--scale",      "2.0",
#         "--max_frames", "30",
#     ],
#     text=True,
#     stdout=subprocess.PIPE,
#     stderr=subprocess.STDOUT,
# )
# print(result.stdout)
