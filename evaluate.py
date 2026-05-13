import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
except ModuleNotFoundError:
    psnr = None
    ssim = None


def calculate_psnr(frame_a, frame_b):
    if psnr is not None:
        return psnr(frame_a, frame_b)
    return cv2.PSNR(frame_a, frame_b)


def calculate_ssim(frame_a, frame_b):
    if ssim is not None:
        return ssim(frame_a, frame_b, channel_axis=2)

    # Fallback đơn giản nếu skimage chưa được cài.
    frame_a = frame_a.astype(np.float32) / 255.0
    frame_b = frame_b.astype(np.float32) / 255.0
    diff = np.mean((frame_a - frame_b) ** 2)
    if diff == 0:
        return 1.0
    return max(0.0, 1.0 - diff)

def calculate_metrics(video_original, video_generated, output_csv="results.csv"):
    # Mở 2 video
    cap_orig = cv2.VideoCapture(video_original)
    cap_gen = cv2.VideoCapture(video_generated)
    
    results = []
    frame_idx = 0
    
    print(f"🚀 Đang bắt đầu chấm điểm...")

    while True:
        ret_o, frame_o = cap_orig.read()
        ret_g, frame_g = cap_gen.read()
        
        if not ret_o or not ret_g:
            break
            
        # Đảm bảo cùng kích thước (nếu video gốc và output lệch size)
        if frame_o.shape != frame_g.shape:
            frame_g = cv2.resize(frame_g, (frame_o.shape[1], frame_o.shape[0]))
            
        # Tính toán các chỉ số
        p_val = calculate_psnr(frame_o, frame_g)
        s_val = calculate_ssim(frame_o, frame_g)
        
        results.append({
            "Frame": frame_idx,
            "PSNR (dB)": p_val,
            "SSIM": s_val
        })
        
        if frame_idx % 50 == 0:
            print(f"✅ Đã xử lý frame {frame_idx} | PSNR: {p_val:.2f}")
            
        frame_idx += 1

    cap_orig.release()
    cap_gen.release()
    
    # Lưu kết quả ra file để làm báo cáo
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    
    print("\n" + "="*40)
    print(f"📊 KẾT QUẢ TRUNG BÌNH CHO ĐỒ ÁN")
    print(f"🔹 PSNR trung bình: {df['PSNR (dB)'].mean():.2f} dB")
    print(f"🔹 SSIM trung bình: {df['SSIM'].mean():.4f}")
    print(f"📂 Đã lưu chi tiết từng frame vào: {output_csv}")
    print("="*40)

if __name__ == "__main__":
    # THAY ĐỔI ĐƯỜNG DẪN FILE CỦA BẠN TẠI ĐÂY
    path_4k_goc = Path(r"D:\visual studio code\LopAINangCao\video_dataset\clip_7.mp4")
    path_ai_output = Path(r"D:\visual studio code\LopAINangCao\demo_outputs\clip_7_sr_1080p_psnr.mp4")

    calculate_metrics(str(path_4k_goc), str(path_ai_output))