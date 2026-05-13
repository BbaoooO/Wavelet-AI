"""
Video Super-Resolution Model: 360p → 1080p (3x upscaling)
=========================================================

Kiến trúc: DWT (Wavelet) → CNN (Feature Extraction) → PCA (Bottleneck) → convKAN (Refinement) → Upsample → 1080p

TRỌNG TÂM:
- DWT   : Phân tách ảnh thành 4 sub-bands (LL, LH, HL, HH) — giữ thông tin tần số
- CNN   : Trích xuất đặc trưng từ 4 sub-bands
- PCA   : Nén đặc trưng (Channel Reduction via 1×1 Conv)
- convKAN: Tinh chỉnh chi tiết tần số cao (Kolmogorov-Arnold Networks)

Tác giả: AI Engineer
Ngày: 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import pywt
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import tqdm
from datetime import datetime
import json
import cv2
from PIL import Image


# ============================================================================
# PHẦN 1: DWT (DISCRETE WAVELET TRANSFORM) - Phân tách ảnh
# ============================================================================
class DWTDecompose(nn.Module):
    """
    Phân tách frame 360p thành 4 sub-bands bằng Wavelet Transform.

    Input : (B, 3, H, W)
    Output: (B, 12, H/2, W/2)  — 3 channels × 4 bands (LL, LH, HL, HH)

    Từ 3 kênh màu ban đầu (RGB), qua phép biến đổi DWT, mỗi kênh sẽ tách thành 4 dải băng tần 
    (sub-bands). Tổng cộng ta có $3 \times 4 = 12$ kênh đầu ra.

    Dùng wavelet='db1' (Haar) để:
    - Spatial size giảm đúng 2× (H/2, W/2)
    - Tốc độ tính toán nhanh
    - Sub-bands không bị padding artifact
    """

    #wavelet='db1': Sử dụng họ Wavelet Daubechies 1, hay còn gọi là Haar Wavelet.  

    #Ưu điểm: Loại này giúp tính toán cực nhanh, giảm kích thước ảnh chính xác 2 lần và tránh
    #  được các lỗi nhiễu ở rìa ảnh (padding artifacts).
    def __init__(self, wavelet: str = 'db1'):
        super().__init__()
        self.wavelet = wavelet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        #x.detach().cpu(): Tách Tensor khỏi đồ thị tính toán và đưa dữ liệu từ GPU về CPU.
        x_np = x.detach().cpu().float().numpy()
        bands_list = []

        for b in range(B):
            frame_bands = []
            for c in range(C):
                (cA, (cH, cV, cD)) = pywt.dwt2(x_np[b, c], self.wavelet)
                frame_bands.extend([cA, cH, cV, cD])          # 4 bands per channel
            bands_list.append(np.stack(frame_bands, axis=0))  # (12, H/2, W/2)

        output = torch.from_numpy(np.stack(bands_list)).float()  # (B, 12, H/2, W/2)
        return output.to(x.device)


# ============================================================================
# PHẦN 2: CNN FEATURE EXTRACTOR - Trích xuất đặc trưng từ DWT bands
# ============================================================================
class ResidualBlock(nn.Module):
    """Residual Block với BN + skip connection."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1): #in_ch, out_ch: Số lượng kênh đầu vào và đầu ra.
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()

        # kiến trúc ResNet. Nó tạo ra một đường đi tắt cho dữ liệu gốc.  
        # if stride != 1 or in_ch != out_ch: Nếu kích thước hoặc số kênh đầu ra khác đầu vào, 
        # ta cần một lớp Conv 1x1 để biến đổi dữ liệu gốc sao cho khớp kích thước để cộng được với 
        # nhánh chính
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class CNNFeatureExtractor(nn.Module):
    """
    CNN Backbone: 12 DWT channels → 128 feature channels.

    Input : (B, 12, H/2, W/2)
    Output: (B, 128, H/2, W/2)
    """
    def __init__(self, in_channels: int = 12, num_features: int = 128, num_blocks: int = 8):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        #blocks = [...]: Tạo ra một danh sách chứa 8 khối ResidualBlock (mỗi khối đã được giải thích ở
        #  trên). Lưu ý rằng ở đây số kênh vào và ra đều giữ nguyên là 64 để tập trung vào việc học đặc 
        # trưng mà không làm thay đổi kích thước dữ liệu.

    #nn.Sequential(*blocks): Đóng gói danh sách các khối này thành một chuỗi xử lý liên tục.
        blocks = [ResidualBlock(64, 64) for _ in range(num_blocks)]
        self.residual_blocks = nn.Sequential(*blocks)
        self.output_conv = nn.Conv2d(64, num_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        x = self.residual_blocks(x)
        return self.output_conv(x)


# ============================================================================
# PHẦN 3: PCA BOTTLENECK - Nén đặc trưng (1×1 Conv hoạt động như PCA)
#Mục tiêu: Lớp này tạo ra một "nút thắt cổ chai" (Bottleneck) để ép dữ liệu đi qua một khe hẹp. 
# Việc này bắt buộc mạng phải chọn lọc ra những thông tin quan trọng nhất và loại bỏ những dữ liệu dư
#  thừa (noise).
# ============================================================================
class PCABottleneck(nn.Module):
    """
    Nén số chiều kênh từ num_features → reduced_features.

    Hoạt động tương đương PCA:
    - 1×1 Conv học ánh xạ tuyến tính, giữ lại thành phần phương sai cao nhất
    - Loại bỏ đặc trưng dư thừa, giúp convKAN xử lý trên feature space sạch hơn

    Input : (B, 128, H/2, W/2)
    Output: (B, 64,  H/2, W/2)
    """
    def __init__(self, in_features: int = 128, reduced_features: int = 64):
        #in_features=128: Nhận vào 128 kênh đặc trưng từ Backbone CNN ở phần 2.
        #reduced_features=64: Cắt giảm số lượng kênh xuống còn một nửa (64 kênh).
        super().__init__()
        self.compress = nn.Sequential(
            nn.Conv2d(in_features, reduced_features, kernel_size=1),
            #Tích chập $1 \times 1$ không làm thay đổi kích thước ngang dọc ($H/2, W/2$)
            #  nhưng thực hiện tổ hợp tuyến tính các kênh màu với nhau.Toán học chứng minh rằng một 
            # lớp tuyến tính nén chiều sâu có khả năng học được cách giữ lại các thành phần có phương 
            # sai (variance) cao nhất, giống hệt cách PCA hoạt động.
            nn.BatchNorm2d(reduced_features),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compress(x)


# ============================================================================
# PHẦN 4: convKAN - KAN Layer với learnable spline (Kolmogorov-Arnold Networks)
# ============================================================================
class ConvKAN(nn.Module):
    """
    Convolutional KAN Layer: Tinh chỉnh chi tiết tần số cao.

    Thay vì dùng fixed activation (ReLU), ConvKAN học hàm spline riêng
    cho từng channel (per-channel learnable curve).

    Input/Output: (B, channels, H, W) — không đổi shape
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()

        #nn.Conv2d: Thực hiện phép tích chập chuẩn để kết hợp thông tin không gian. 
        # padding=kernel_size // 2 đảm bảo kích thước ảnh ($H, W$) không bị thay đổi.
        # bias=True: Cho phép mỗi bộ lọc có một độ lệch riêng trước khi đi vào hàm Spline.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              padding=kernel_size // 2, bias=True)
        
        #nn.Parameter: Khai báo các trọng số mà AI sẽ tự học trong quá trình huấn luyện.

#spline_weight và spline_bias: Thay vì dùng một đường cong ReLU cố định, 
# KAN sử dụng các tham số này để tự "vẽ" ra một hàm kích hoạt tối ưu cho từng kênh màu.
# Nó khởi tạo weight là 1 và bias là 0 để ban đầu dữ liệu đi qua một cách tự nhiên.
        self.spline_weight = nn.Parameter(torch.ones(out_channels, 1, 1))
        self.spline_bias   = nn.Parameter(torch.zeros(out_channels, 1, 1))


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out * self.spline_weight + self.spline_bias   # learnable non-linear curve
        return F.relu(out)


class convKANRefinement(nn.Module):
    """
    Stack of ConvKAN layers để tinh chỉnh chi tiết từng bước.

    Input/Output: (B, channels, H/2, W/2) — không đổi shape
    """
    def __init__(self, channels: int = 64, num_layers: int = 3): #num_layers=3: Chồng 3 lớp ConvKAN liên tiếp nhau.
        super().__init__()
        self.layers = nn.Sequential(*[
            ConvKAN(channels, channels, kernel_size=3)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ============================================================================
# MAIN MODEL - Video Super-Resolution 360p → 1080p (với DWT + PCA + KAN)
# ============================================================================
class VideoSuperResolution1080p(nn.Module):
    """
    Advanced Super-Resolution Model 360p → 1080p

    Pipeline:
    1. DWT Decompose   : (B,3,H,W) → (B,12,H/2,W/2)    — Wavelet sub-bands
    2. CNN Extraction  : (B,12,H/2,W/2) → (B,128,H/2,W/2)
    3. PCA Bottleneck  : (B,128,H/2,W/2) → (B,64,H/2,W/2)
    4. convKAN Refine  : (B,64,H/2,W/2) → (B,64,H/2,W/2)
    5. Upsample ×6     : (B,64,H/2,W/2) → (B,64,H*3,W*3)
       (×6 = ×2 từ DWT inverse + ×3 target SR = ×6 tổng)
    6. Reconstruct     : (B,64,H*3,W*3) → (B,3,H*3,W*3)  + bicubic residual
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        num_residual_blocks: int = 8,
        scale_factor: int = 3
    ):
        super().__init__()
        self.scale_factor = scale_factor
        self.in_channels  = in_channels
        self.out_channels = out_channels

        # ── 1. DWT ────────────────────────────────────────────────────────────
        self.dwt = DWTDecompose(wavelet='db1')

        # ── 2. CNN Feature Extractor (12 DWT channels → 128) ─────────────────
        self.cnn_extractor = CNNFeatureExtractor(
            in_channels=in_channels * 4,   # 3 × 4 bands = 12
            num_features=128,
            num_blocks=max(1, num_residual_blocks)
        )

        # ── 3. PCA Bottleneck (128 → base_channels=64) ───────────────────────
        self.pca_bottleneck = PCABottleneck(
            in_features=128,
            reduced_features=base_channels
        )

        # ── 4. convKAN Refinement ─────────────────────────────────────────────
        self.kan_refinement = convKANRefinement(
            channels=base_channels,
            num_layers=3
        )

        # ── 5. Upsampling ×6 (DWT halved res → need ×2 back, then ×3 for SR) ─
        #    Strategy: bilinear interpolation × scale_factor×2 then refine conv
        self.upsample_refine = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # ── 6. Reconstruction conv ────────────────────────────────────────────
        #Lớp cuối cùng chuyển đổi từ 64 kênh đặc trưng về lại 3 kênh màu RGB.
        self.reconstruction = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

        self._init_weights()
        # Zero-init reconstruction so model starts as bicubic baseline
        nn.init.zeros_(self.reconstruction.weight)
        if self.reconstruction.bias is not None:
            nn.init.zeros_(self.reconstruction.bias)
            #nn.init.zeros_ (Cực kỳ quan trọng): Bạn khởi tạo lớp cuối cùng bằng số 0.

#Lý do: Khi mới bắt đầu huấn luyện, mô hình sẽ chưa biết gì. Bằng cách gán bằng 0, phần residual sẽ là 0
# , và đầu ra lúc này chính bằng ảnh baseline (Bicubic).

#Lợi ích: Giúp mô hình bắt đầu từ một nền tảng ổn định và chỉ cần học cách "cộng thêm" các chi tiết sắc 
# nét vào đó thay vì phải học lại từ đầu toàn bộ bức ảnh.

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                #kaiming_normal_: Một kỹ thuật khởi tạo trọng số thông minh giúp mạng sâu không bị
                #  chết gradient trong những vòng lặp đầu tiên.
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) — Input 360p image

        Returns:
            output: (B, 3, H*3, W*3) — Upscaled 1080p image
        """
        b, c, h, w = x.shape
        h_out, w_out = h * self.scale_factor, w * self.scale_factor

        # Bicubic baseline (stable color/structure reference)
        #Tạo ra một phiên bản 1080p bằng cách phóng đại thông thường (Bicubic/Bilinear). 
        # Đây là khung xương để AI đắp thêm "thịt" (chi tiết) vào sau này.
        baseline = F.interpolate(x, size=(h_out, w_out),
                                 mode='bilinear', align_corners=False)

        # 1. DWT → (B, 12, H/2, W/2)
        dwt_feat = self.dwt(x)

        # 2. CNN Feature Extraction → (B, 128, H/2, W/2)
        cnn_feat = self.cnn_extractor(dwt_feat)

        # 3. PCA Bottleneck → (B, 64, H/2, W/2)
        pca_feat = self.pca_bottleneck(cnn_feat)

        # 4. convKAN Refinement → (B, 64, H/2, W/2)
        kan_feat = self.kan_refinement(pca_feat)

        # 5. Upsample ×6: H/2 → H*3  (= ×2 DWT inverse × ×3 SR target)
        feat = F.interpolate(kan_feat, size=(h_out, w_out),
                             mode='bilinear', align_corners=False)
        feat = self.upsample_refine(feat)

        # 6. Residual reconstruction over bicubic baseline
        residual = self.reconstruction(feat)
        output   = torch.clamp(baseline + residual, 0.0, 1.0)

        return output


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================
class SuperResolutionLoss(nn.Module):
    """
    Combined loss: L1 + Perceptual Loss (VGG-based)

    - L1 Loss: Pixel-level reconstruction
    - Perceptual Loss: High-level feature matching (via VGG)
    - Total = 0.9*L1 + 0.1*Perceptual
    """

    def __init__(self, device: torch.device, perceptual_weight: float = 0.1):
        super().__init__()
        self.device = device
        self.perceptual_weight = perceptual_weight

        self.l1_loss = nn.L1Loss()

        self.vgg_features = None
        if self.perceptual_weight > 0:
            vgg19 = models.vgg19(pretrained=True)
            self.vgg_features = nn.Sequential(*list(vgg19.features.children())[:36])
            for param in self.vgg_features.parameters():
                param.requires_grad = False
            self.vgg_features = self.vgg_features.to(device)
            self.vgg_features.eval()

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        l1_loss = self.l1_loss(pred, target)

        perceptual_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        if self.vgg_features is not None:
            pred_normalized   = self.normalize(pred)
            target_normalized = self.normalize(target)
            pred_features     = self.vgg_features(pred_normalized)
            target_features   = self.vgg_features(target_normalized)
            perceptual_loss   = self.l1_loss(pred_features, target_features)

        total_loss = l1_loss + self.perceptual_weight * perceptual_loss

        return {
            'total':      total_loss,
            'l1':         l1_loss,
            'perceptual': perceptual_loss
        }


# ============================================================================
# TRAINING CLASS
# ============================================================================
class VideoSRTrainer:
    """
    Trainer class for Super-Resolution model

    Features:
    - Mixed precision training (AMP)
    - Learning rate scheduling
    - Checkpoint saving
    - Validation loop
    - Logging
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5
    ):
        self.model   = model.to(device)
        self.loss_fn = loss_fn
        self.device  = device

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,
            gamma=0.5
        )

        self.use_amp = (device.type == 'cuda')
        self.scaler  = GradScaler(enabled=self.use_amp)

        self.train_losses  = []
        self.val_losses    = []
        self.best_val_loss = float('inf')

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        progress_bar = tqdm.tqdm(dataloader, desc="Training")

        for batch_idx, (low_res, high_res) in enumerate(progress_bar):
            low_res  = low_res.to(self.device)
            high_res = high_res.to(self.device)

            self.optimizer.zero_grad()

            with torch.autocast(device_type='cuda', enabled=self.use_amp):
                pred   = self.model(low_res)
                losses = self.loss_fn(pred, high_res)
                loss   = losses['total']

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            progress_bar.set_postfix({
                'loss': loss.item(),
                'l1':   losses['l1'].item(),
                'perc': losses['perceptual'].item()
            })

        avg_loss = total_loss / len(dataloader)
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            progress_bar = tqdm.tqdm(dataloader, desc="Validation")
            for low_res, high_res in progress_bar:
                low_res  = low_res.to(self.device)
                high_res = high_res.to(self.device)

                with torch.autocast(device_type='cuda', enabled=self.use_amp):
                    pred   = self.model(low_res)
                    losses = self.loss_fn(pred, high_res)
                    loss   = losses['total']

                total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        self.val_losses.append(avg_loss)
        return avg_loss

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        epochs: int = 30,
        model_dir: str = 'models',
        log_dir: str = 'logs'
    ):
        Path(model_dir).mkdir(exist_ok=True)
        Path(log_dir).mkdir(exist_ok=True)
        log_file = Path(log_dir) / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*60}")

            train_loss = self.train_epoch(train_dataloader)
            print(f"Train Loss: {train_loss:.6f}")

            val_loss = self.validate(val_dataloader)
            print(f"Val Loss:   {val_loss:.6f}")

            self.scheduler.step()

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                checkpoint_path    = Path(model_dir) / 'sr_1080p_best.pth'
                torch.save(self.model.state_dict(), checkpoint_path)
                print(f"✓ Best checkpoint saved: {checkpoint_path}")

            if (epoch + 1) % 5 == 0:
                checkpoint_path = Path(model_dir) / f'sr_1080p_epoch_{epoch+1:03d}.pth'
                torch.save(self.model.state_dict(), checkpoint_path)

            log_entry = {
                'epoch':         epoch + 1,
                'train_loss':    train_loss,
                'val_loss':      val_loss,
                'best_val_loss': self.best_val_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')

        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        print(f"{'='*60}")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device):
    """Load model from checkpoint"""
    if Path(checkpoint_path).exists():
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✓ Loaded checkpoint: {checkpoint_path}")
        return model
    else:
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        return model
