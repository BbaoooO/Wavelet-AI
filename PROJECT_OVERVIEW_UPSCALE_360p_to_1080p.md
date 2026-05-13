# Tổng quan dự án: Upscale 360p → 1080p

Mục đích: tài liệu này mô tả toàn bộ dự án `LopAINangCao`, cấu trúc thư mục, workflow cụ thể để upscale video/ảnh từ 360p lên 1080p, và giải thích chi tiết từng file, script, thư mục liên quan.

---

## 1. Mục tiêu và phạm vi
- Mục tiêu chính: chuyển đổi video/khung ảnh 360p (low-res) thành phiên bản 1080p (high-res) chất lượng cao.
- Phạm vi tài liệu: mô tả kiến trúc model, quy trình chuẩn bị dữ liệu, huấn luyện (nếu cần), inference (chạy tăng cỡ thực tế), kiểm tra chất lượng, và nội dung từng file scripts có trong repo.

---

## 2. Tổng quan cấu trúc thư mục (cấp cao)
- LopAINangCao/
  - 00_START_HERE.md
  - FILE_INDEX.md
  - PROJECT_SUMMARY.md
  - README_SR_4K.md
  - HUONG_DAN_SR_4K.md
  - requirements_sr.txt
  - prepare_dataset_from_videos.py
  - train_sr_model.py
  - train_sr_1080p.py
  - train_local_gpu.py
  - resume_train.py
  - inference_sr_model.py
  - inference_sr_model.py
  - inference_sr_model.py
  - inference_sr_model.py
  - run_infer_1080p_demo.py
  - inference_sr_model.py
  - evaluate.py
  - test_model.py
  - video_super_resolution_1080p.py
  - video_super_resolution_4k.py
  - video_super_resolution_1080p.py
  - video_super_resolution_4k.py
  - video_dataset/ (nguyên gốc videos)
  - video_dataset_prepared/ (dataset đã tách frame và downscale)
  - demo_inputs/
  - demo_outputs/
  - models/ (checkpoint, .pth/.keras/...)
  - logs/
  - artifacts/

Ghi chú: một số file model (4k vs 1080p) cùng tồn tại; cho task 360p→1080p ta tập trung vào file `video_super_resolution_1080p.py`, script inference `run_infer_1080p_demo.py` và `inference_sr_model.py`, cùng các script chuẩn bị dữ liệu và training cho cấu hình 1080p.

---

## 3. Quy trình tổng quát (Workflow) để upscale 360p → 1080p
1. Chuẩn bị môi trường
   - Cài dependencies:

```bash
pip install -r requirements_sr.txt
```

2. Chuẩn bị dữ liệu (từ video gốc)
   - Bỏ video vào `video_dataset/`.
   - Chạy `prepare_dataset_from_videos.py` để tách frame, tạo `video_dataset_prepared/` với cấu trúc `train/low`, `train/high`, `val/low`, `val/high`.

Ví dụ:

```bash
python prepare_dataset_from_videos.py --video_dir video_dataset --output_dir video_dataset_prepared --frame_interval 5 --train_split 0.8
```

- File này tạo ảnh low-res (~360p) bằng method downscale, và tạo target high-res bằng upscale nội suy (để làm ground-truth cho training nếu muốn) hoặc giữ bản gốc để huấn luyện supervised.

3. (Tùy chọn) Huấn luyện model 1080p
   - Nếu bạn muốn huấn luyện từ đầu hoặc fine-tune: chạy `train_sr_1080p.py` hoặc `train_sr_model.py` (cấu hình tương ứng cho 1080p) hoặc `train_local_gpu.py` để chạy trên máy local.

Ví dụ:

```bash
python train_sr_1080p.py --data_dir video_dataset_prepared --batch_size 4 --epochs 100 --model_dir models_1080p
```

4. Inference (chạy upscale 360p → 1080p)
   - Nếu đã có checkpoint pretrained: dùng `run_infer_1080p_demo.py` hoặc `inference_sr_model.py --mode video`.

Ví dụ (video):

```bash
python run_infer_1080p_demo.py --model models_1080p/sr_1080p_best.pth --input demo_inputs/input_video.mp4 --output demo_outputs/output_video.mp4 --frame_skip 1
```

Ví dụ (batch ảnh):

```bash
python inference_sr_model.py --model models_1080p/sr_1080p_best.pth --mode batch --input demo_inputs/frames_low --output demo_outputs/frames_sr
```

5. Post-processing
   - Merge frames thành video (ffmpeg), xử lý màu, cân bằng, tạo bitrate mong muốn.

Ví dụ:

```bash
ffmpeg -framerate 30 -i demo_outputs/frames_sr/%05d.png -c:v libx264 -pix_fmt yuv420p demo_outputs/output_video.mp4
```

6. Đánh giá chất lượng
   - Chạy `evaluate.py` hoặc `test_model.py` để tính PSNR/SSIM/LPIPS giữa output và ground-truth.

```bash
python evaluate.py --pred_dir demo_outputs/frames_sr --gt_dir video_dataset_prepared/val/high
```

7. Lặp, tinh chỉnh hyperparameters, hoặc resume training với `resume_train.py`.

---

## 4. Mô tả chi tiết từng file chính (Top-level)
> Lưu ý: dưới đây mô tả chi tiết mục đích, input/outputs, tham số phổ biến và cách dùng từng file. Nếu muốn mô tả hàm/ lớp bên trong file, tôi có thể mở file tương ứng và mô tả thêm.

- `prepare_dataset_from_videos.py`
  - Mục đích: tách frame từ video, downscale để tạo bộ dữ liệu low-res (360p) và lưu bản high-res tương ứng (dùng cubic interpolation hoặc giữ bản gốc), chia train/val.
  - Tham số chính: `--video_dir`, `--output_dir`, `--frame_interval`, `--train_split`, `--target_360p_size`.
  - Output: thư mục `video_dataset_prepared/` có cấu trúc `train/low`, `train/high`, `val/low`, `val/high`.
  - Ghi chú: script đảm bảo kích thước chẵn (even) để tương thích với DWT.

- `video_super_resolution_1080p.py`
  - Mục đích: định nghĩa kiến trúc model & helpers chuyên cho upscale tới 1080p (scale x3 hoặc x2 tùy cấu hình).
  - Nội dung: các lớp model (DWT/IDWT nếu dùng wavelet), backbone CNN, block residual, upsampling modules, patch-based inference helper.
  - Output: model class (`VideoSuperResolution1080p`) có method `forward` và utilities `PatchBasedInference`.

- `video_super_resolution_4k.py`
  - Mục đích: phiên bản mô hình lớn hơn (hỗ trợ 4K) — chứa kiến trúc phức tạp hơn (VAE/PCA/convKAN...) — tham khảo khi cần cải thiện chi tiết.

- `train_sr_1080p.py` / `train_sr_model.py`
  - Mục đích: scripts training chung. `train_sr_1080p.py` tập trung cấu hình cho target 1080p; `train_sr_model.py` là pipeline training chung dùng `video_super_resolution_4k.py` hoặc `video_super_resolution_1080p.py` tùy tham số.
  - Tham số chính: `--data_dir`, `--batch_size`, `--epochs`, `--lr`, `--model_dir`, `--log_dir`, `--resume_from_checkpoint`.
  - Behavior: tải dataset từ `video_dataset_prepared/`, khởi tạo DataLoader, training loop, validation loop, checkpointing (save best model & periodic), hỗ trợ AMP (mixed precision), scheduler, early stopping.

- `resume_train.py`
  - Mục đích: helper để load checkpoint và tiếp tục huấn luyện với tham số mới (ví dụ tăng epochs, điều chỉnh lr).

- `train_local_gpu.py`
  - Mục đích: script rút gọn để huấn luyện trên máy local (không phụ thuộc Kaggle), cấu hình batch nhỏ hơn, dùng GPU single-card.

- `inference_sr_model.py`
  - Mục đích: script inference đa năng (image / batch / patch / video). Là wrapper tiện dụng dùng model class.
  - Tham số chính: `--model` (checkpoint), `--mode` (image|batch|patch|video), `--input`, `--output`, `--patch_size`, `--overlap`, `--frame_skip`.
  - Behavior: load checkpoint, khởi tạo model class (VideoSuperResolution1080p), chạy inference, save frames/ảnh kết quả.

- `run_infer_1080p_demo.py`
  - Mục đích: demo wrapper cho quy trình inference video 360p→1080p (cấu hình sẵn các tham số real-world). Thường gọi `inference_sr_model.py` bên trong.

- `evaluate.py`
  - Mục đích: so sánh kết quả SR với ground-truth, tính PSNR/SSIM/LPIPS, output summary CSV hoặc print.
  - Tham số: `--pred_dir`, `--gt_dir`, `--out_csv`.

- `test_model.py`
  - Mục đích: unit/integration tests nhỏ — kiểm tra forward pass, patch inference, IO pipeline.

- `requirements_sr.txt`
  - Mục đích: liệt kê dependencies. Cài bằng `pip install -r requirements_sr.txt`.

- `README_SR_4K.md`, `HUONG_DAN_SR_4K.md`, `PROJECT_SUMMARY.md`, `FILE_INDEX.md`
  - Mục đích: tài liệu hướng dẫn, tổng quan project, chỉ dẫn Kaggle, index file.

- `demo_inputs/` và `demo_outputs/`
  - `demo_inputs/`: chứ video/ảnh mẫu để chạy thử.
  - `demo_outputs/`: đầu ra inference (frames hoặc videos) để xem kết quả.

- `models/`, `models_1080p/`, `models_1080p_demo/`
  - Chứa checkpoints, best models, checkpoints trung gian. Đặt tên rõ ràng: `sr_1080p_best.pth`, `sr_epoch_*.pth`.

- `logs/`, `logs_1080p/`
  - Lưu các file log training, TensorBoard logs, hoặc text logs.

- `artifacts/`
  - Lưu model nén, ví dụ file .keras hoặc weight exports cho IoT / production.

---

## 5. Chi tiết workflow từng bước (rất cụ thể) để chạy từ 360p → 1080p
- Bước 0 — Kiểm tra môi trường
  1. Đảm bảo Python >= 3.8, GPU driver + CUDA tương thích.
  2. Cài dependencies:

```bash
pip install -r requirements_sr.txt
```

- Bước 1 — Chuẩn bị video gốc
  1. Copy các file .mp4 (hoặc .mov) vào `video_dataset/`.
  2. Kiểm tra file bằng `ffprobe` (tuỳ chọn) để biết fps/size.

- Bước 2 — Extract frames & tạo dataset
  1. Chạy script:

```bash
python prepare_dataset_from_videos.py --video_dir video_dataset --output_dir video_dataset_prepared --frame_interval 5 --train_split 0.8
```

  2. Kết quả: `video_dataset_prepared/train/low` (360p), `video_dataset_prepared/train/high` (tương ứng 1080p target hoặc nội suy), và `val` tương ứng.

- Bước 3 — (Nếu cần) Tạo paired dataset cho training supervised
  - Nếu target high-res không có sẵn ở 1080p, script tạo high bằng upscale từ low dùng cubic (chỉ dùng cho pretraining). Tốt nhất là có nguồn 1080p/4K gốc làm GT.

- Bước 4 — Cấu hình training (tập trung cho 1080p)
  - Chỉnh `TrainingConfig` (ở `train_sr_1080p.py` hoặc `train_sr_model.py`): batch size, lr, epochs, kích thước input (`low_res_size=(360,360)`, `high_res_size=(1080,1080)` hoặc scale_factor=3).

- Bước 5 — Chạy huấn luyện (hoặc fine-tune)

```bash
python train_sr_1080p.py --data_dir video_dataset_prepared --batch_size 4 --epochs 80 --model_dir models_1080p --log_dir logs_1080p
```

- Bước 6 — Theo dõi training
  - Kiểm tra file `logs_1080p/` (text hoặc TensorBoard). Có thể mở TensorBoard:

```bash
tensorboard --logdir logs_1080p
```

- Bước 7 — Inference trên video 360p

```bash
python run_infer_1080p_demo.py --model models_1080p/sr_1080p_best.pth --input demo_inputs/sample_360p.mp4 --output demo_outputs/sample_1080p.mp4
```

  - Script sẽ: đọc video, extract frames, chạy model trên mỗi frame (hoặc patch-based nếu memory hạn chế), lưu frame SR, sau đó gom lại thành video.

- Bước 8 — Đánh giá và xuất báo cáo

```bash
python evaluate.py --pred_dir demo_outputs/frames_sr --gt_dir video_dataset_prepared/val/high --out_csv results.csv
```

  - Thống kê PSNR/SSIM trung bình, per-frame, và lưu `results.csv`.

---

## 6. Tips & Best-practices cụ thể cho 360p → 1080p
- Patch-based inference: dùng khi GPU VRAM < required for full 1080p. Patch size 512/768, overlap 32-64, Gaussian blending.
- Mixed precision (AMP): bật để giảm VRAM, tăng batch size.
- Preprocessing: normalize inputs [0,1], convert RGB, giữ aspect ratio.
- Data augmentations: horizontal flip, random brightness/contrast, small rotation.
- Checkpointing: save best model theo metric PSNR trên validation.
- Resume training: dùng `resume_train.py` và tham số `--resume_from_checkpoint path`.

---

## 7. Giao diện lệnh (CLI) quan trọng — tóm tắt tham số phổ biến
- `prepare_dataset_from_videos.py`:
  - `--video_dir`, `--output_dir`, `--frame_interval`, `--train_split`, `--target_360p_size`, `--scale_factor`
- `train_sr_1080p.py` / `train_sr_model.py`:
  - `--data_dir`, `--batch_size`, `--epochs`, `--lr`, `--model_dir`, `--log_dir`, `--resume_from_checkpoint`, `--num_workers`
- `inference_sr_model.py` / `run_infer_1080p_demo.py`:
  - `--model`, `--mode`, `--input`, `--output`, `--patch_size`, `--overlap`, `--frame_skip`, `--device`
- `evaluate.py`:
  - `--pred_dir`, `--gt_dir`, `--out_csv`

---

## 8. Gợi ý debug khi gặp lỗi thường gặp
- Lỗi OOM (out-of-memory): giảm `--batch_size`, dùng patch-based inference, bật AMP, giảm `patch_size`.
- Lỗi không tìm module: kiểm tra `PYTHONPATH`, chạy script từ root project hoặc thêm `sys.path.insert(0, '.')`.
- Kết quả bị artifact (nhiễu hoặc seams): tăng overlap, dùng Gaussian blending, thêm Laplacian sharpening nhẹ sau SR.

---

## 9. Nơi để tiếp tục mở rộng
- Fine-tune model trên dataset domain-specific (ví dụ: phim, hoạt hình) để cải thiện chi tiết.
- Thử các loss perceptual khác (LPIPS) hoặc GAN-based discriminator để cải thiện chi tiết.
- Tối ưu hoá inference speed: TorchScript / ONNX export, TensorRT.

---

## 10. Tài liệu tham khảo nhanh — file liên quan (liệt kê ngắn gọn)
- `prepare_dataset_from_videos.py` — tách frame & chuẩn hoá dataset
- `video_super_resolution_1080p.py` — định nghĩa model 1080p
- `video_super_resolution_4k.py` — mô hình 4K (tham khảo)
- `train_sr_1080p.py`, `train_sr_model.py`, `train_local_gpu.py` — training pipelines
- `resume_train.py` — resume checkpoint
- `inference_sr_model.py`, `run_infer_1080p_demo.py` — inference & demo
- `evaluate.py`, `test_model.py` — đánh giá & test
- `requirements_sr.txt` — dependencies
- `demo_inputs/`, `demo_outputs/`, `models/`, `logs/` — dữ liệu & artifacts

---

Nếu bạn muốn, tôi có thể mở từng file cụ thể và bổ sung mô tả hàm/ lớp chi tiết (signature, input/outputs, code snippets). Bạn cần tôi liệt kê chi tiết nội dung hàm cho file nào trước? 
