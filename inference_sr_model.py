"""
Inference Script for Video Super-Resolution 4K Model
=====================================================

Supports:
  - Single image inference       (--mode image)
  - Batch image inference        (--mode batch)
  - Patch-based image inference  (--mode patch)
  - Video inference              (--mode video  --input video.mp4)
  - Video directory inference    (--mode video  --input folder/)

Usage examples:
  python inference_sr_model.py --model models/sr_4k_best.pth --mode image  --input test.jpg
  python inference_sr_model.py --model models/sr_4k_best.pth --mode video  --input video.mp4 --scale 2.0
  python inference_sr_model.py --model models/sr_4k_best.pth --mode video  --input video_dataset/ --output out/ --scale 2.0
"""

import argparse
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import re
from tqdm import tqdm

from video_super_resolution_4k import PatchBasedInference
from video_super_resolution_1080p import VideoSuperResolution1080p


# ============================================================================
# HELPERS
# ============================================================================

def get_autocast_ctx(device: torch.device):
    """Return autocast context only when CUDA is available."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda")
    return nullcontext()


def _infer_num_residual_blocks(state_dict) -> int:
    """Infer the trained residual-block count from checkpoint keys."""
    block_indices = []
    pattern = re.compile(r"^cnn_extractor\.residual_blocks\.(\d+)\.")

    for key in state_dict.keys():
        match = pattern.match(key)
        if match:
            block_indices.append(int(match.group(1)))

    if not block_indices:
        return 8

    return max(block_indices) + 1


def load_model(model_path: str, device: torch.device, base_channels: int = 64, num_residual_blocks: int = None) -> nn.Module:
    """Load a trained VideoSuperResolution1080p checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if num_residual_blocks is None:
        num_residual_blocks = _infer_num_residual_blocks(state_dict)

    model = VideoSuperResolution1080p(
        in_channels=3,
        out_channels=3,
        base_channels=base_channels,
        num_residual_blocks=num_residual_blocks,
        scale_factor=3,
    )

    model.load_state_dict(state_dict)

    model.to(device).eval()
    print(f"[OK] Model loaded from {model_path}  [device={device}, blocks={num_residual_blocks}]")
    return model


def run_model(model: nn.Module, input_tensor: torch.Tensor):
    """Handle models that return either a tensor or a tuple/list."""
    output = model(input_tensor)
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def load_image(path: str, device: torch.device) -> torch.Tensor:
    """Load image → normalised [0,1] tensor (1, C, H, W)."""
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)


def save_image(tensor: torch.Tensor, path: str):
    """Save (1, C, H, W) [0,1] tensor to image file."""
    arr = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    print(f"  ✓ Saved → {path}")


def _resize_if_needed(frame_np: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize numpy HWC frame to (out_h, out_w) if dimensions differ."""
    if frame_np.shape[1] != out_w or frame_np.shape[0] != out_h:
        frame_np = cv2.resize(frame_np, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return frame_np


# ============================================================================
# INFERENCE CLASS
# ============================================================================

class SRInference:
    """Wrapper around VideoSuperResolution4K for easy inference."""

    def __init__(self, model_path: str, device: str = "cuda", use_tta: bool = False, base_channels: int = 64, num_residual_blocks: int = None):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = load_model(model_path, self.device, base_channels=base_channels, num_residual_blocks=num_residual_blocks)
        self.use_tta = use_tta

    # ------------------------------------------------------------------
    # Single image
    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_single_image(self, image_path: str, output_path: str = None) -> torch.Tensor:
        """Run SR on a single image file."""
        print(f"\n[image] {image_path}")
        img = load_image(image_path, self.device)
        print(f"  Input  shape: {tuple(img.shape)}")

        if not self.use_tta:
            with get_autocast_ctx(self.device):
                output = run_model(self.model, img)
        else:
            # Simple TTA: identity, hflip, vflip, rot90 (avg results)
            transforms = [
                lambda x: x,
                lambda x: torch.flip(x, dims=[3]),  # H flip (width)
                lambda x: torch.flip(x, dims=[2]),  # V flip (height)
                lambda x: x.permute(0,1,3,2).flip(dims=[2])  # transpose+flip ~ rot90
            ]
            outputs = []
            with get_autocast_ctx(self.device):
                for fn in transforms:
                    inp = fn(img)
                    out = run_model(self.model, inp)
                    # invert transform on output
                    if fn is transforms[0]:
                        out_inv = out
                    elif fn is transforms[1]:
                        out_inv = torch.flip(out, dims=[3])
                    elif fn is transforms[2]:
                        out_inv = torch.flip(out, dims=[2])
                    else:
                        out_inv = out.flip(dims=[2]).permute(0,1,3,2)
                    outputs.append(out_inv)
            output = torch.stack(outputs, dim=0).mean(dim=0)

        print(f"  Output shape: {tuple(output.shape)}")

        if output_path is None:
            p = Path(image_path)
            output_path = str(p.parent / f"{p.stem}_sr.png")

        save_image(output, output_path)
        return output

    # ------------------------------------------------------------------
    # Batch images
    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_batch(self, image_dir: str, output_dir: str = None):
        """Run SR on all images in a directory."""
        src = Path(image_dir)
        dst = Path(output_dir) if output_dir else src / "sr_output"
        dst.mkdir(parents=True, exist_ok=True)

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
        print(f"\n[batch] Found {len(paths)} images in {src}")

        for p in tqdm(paths, desc="Processing images"):
            try:
                if not self.use_tta:
                    img = load_image(str(p), self.device)
                    with get_autocast_ctx(self.device):
                        out = run_model(self.model, img)
                else:
                    # reuse single-image TTA path
                    out = self.infer_single_image(str(p), output_path=str(dst / f"{p.stem}_sr.png"))
                    continue

                save_image(out, str(dst / f"{p.stem}_sr.png"))
            except Exception as exc:
                print(f"  ✗ Error on {p.name}: {exc}")

        print(f"✓ Batch done → {dst}")

    # ------------------------------------------------------------------
    # Patch-based (large images)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_patch_based(
        self,
        image_path: str,
        output_path: str = None,
        patch_size: int = 512,
        overlap: int = 64,
    ):
        """Run SR on a large image using sliding-window patches."""
        print(f"\n[patch] {image_path}  patch={patch_size}  overlap={overlap}")

        img = load_image(image_path, self.device)
        print(f"  Input shape: {tuple(img.shape)}")

        patcher = PatchBasedInference(self.model, patch_size=patch_size, overlap=overlap)
        output = patcher.forward(img)
        print(f"  Output shape: {tuple(output.shape)}")

        if output_path is None:
            p = Path(image_path)
            output_path = str(p.parent / f"{p.stem}_sr_patch.png")

        save_image(output, output_path)

    # ------------------------------------------------------------------
    # Single video
    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_video(
        self,
        video_path: str,
        output_path: str = None,
        frame_skip: int = 1,
        max_frames: int = None,
        output_scale: float = 1.0,
    ):
        """
        Run SR frame-by-frame on a single video.

        Args:
            video_path:    Input video file.
            output_path:   Output mp4 path. Auto-generated if None.
            frame_skip:    Process every Nth frame; others copied as-is.
            max_frames:    Stop after this many frames (None = all).
            output_scale:  Resize output frames by this factor (1.0 = no resize).
        """
        print(f"\n[video] {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        in_w         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        in_h         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_w = max(1, round(in_w * output_scale))
        out_h = max(1, round(in_h * output_scale))

        print(f"  Input:  {in_w}×{in_h} @ {fps:.2f} fps  ({total_frames} frames)")
        print(f"  Output: {out_w}×{out_h}  scale={output_scale}x  frame_skip={frame_skip}")

        if output_path is None:
            p = Path(video_path)
            output_path = str(p.parent / f"{p.stem}_sr.mp4")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open VideoWriter for: {output_path}")

        frame_idx = 0
        try:
            with tqdm(total=total_frames, desc=f"  {Path(video_path).name}") as pbar:
                while cap.isOpened():
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break
                    if max_frames and frame_idx >= max_frames:
                        break

                    if frame_idx % frame_skip == 0:
                        # BGR → RGB float tensor
                        frame_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        frame_f32  = frame_rgb.astype(np.float32) / 255.0
                        frame_t    = torch.from_numpy(frame_f32).permute(2, 0, 1).unsqueeze(0).to(self.device)

                        with get_autocast_ctx(self.device):
                            out_t = run_model(self.model, frame_t)

                        out_np  = out_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
                        out_np  = np.clip(out_np * 255, 0, 255).astype(np.uint8)
                        out_np  = _resize_if_needed(out_np, out_w, out_h)
                        out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
                    else:
                        # Skip frame → just resize original
                        out_bgr = _resize_if_needed(frame_bgr, out_w, out_h)

                    writer.write(out_bgr)
                    frame_idx += 1
                    pbar.update(1)
        finally:
            cap.release()
            writer.release()

        print(f"  ✓ Saved → {output_path}")

    # ------------------------------------------------------------------
    # Video directory
    # ------------------------------------------------------------------
    def infer_video_directory(
        self,
        input_root: str,
        output_dir: str = None,
        recursive: bool = True,
        output_scale: float = 1.0,
        frame_skip: int = 1,
        max_frames: int = None,
    ):
        """Process every video under a directory tree."""
        root = Path(input_root)
        video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

        if recursive:
            video_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in video_exts)
        else:
            video_paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in video_exts)

        out_root = Path(output_dir) if output_dir else root / "sr_output"
        out_root.mkdir(parents=True, exist_ok=True)

        print(f"\n[video-dir] Found {len(video_paths)} videos in {root}")

        for video_path in video_paths:
            out_path = out_root / f"{video_path.stem}_sr.mp4"
            try:
                self.infer_video(
                    str(video_path),
                    str(out_path),
                    frame_skip=frame_skip,
                    max_frames=max_frames,
                    output_scale=output_scale,
                )
            except Exception as exc:
                print(f"  ✗ Error on {video_path.name}: {exc}")

        print(f"\n✓ All videos processed → {out_root}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Video Super-Resolution 4K — Inference")

    p.add_argument("--model",      required=True,  help="Path to .pth checkpoint")
    p.add_argument("--mode",       required=True,  choices=["image", "batch", "patch", "video"],
                   help="Inference mode")
    p.add_argument("--input",      required=True,  help="Input file or directory")
    p.add_argument("--output",     default=None,   help="Output path (auto-generated if omitted)")
    p.add_argument("--device",     default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--base_channels", type=int, default=64, help="Base channels for the 1080p model")
    p.add_argument("--num_residual_blocks", type=int, default=None, help="Residual blocks for the 1080p model (auto-detect if omitted)")
    p.add_argument("--scale",      type=float, default=2.0,
                   help="Upscale factor for video mode (default: 2.0). "
                        "1.0 = same resolution, 2.0 = 2× size, 4.0 = 4× size")
    p.add_argument("--patch_size", type=int,   default=512)
    p.add_argument("--tta", action='store_true', help='Enable simple test-time augmentation (TTA) averaging')
    p.add_argument("--overlap",    type=int,   default=64)
    p.add_argument("--frame_skip", type=int,   default=1,
                   help="Process every Nth frame; skipped frames are copied/resized")
    p.add_argument("--max_frames", type=int,   default=None,
                   help="Limit total frames processed (useful for quick testing)")
    p.add_argument("--recursive",  action="store_true",
                   help="Recursively scan input directory for videos")

    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 65)
    print("  VIDEO SUPER-RESOLUTION 4K  —  Inference")
    print("=" * 65)
    print(f"  Model : {args.model}")
    print(f"  Mode  : {args.mode}")
    print(f"  Input : {args.input}")
    print(f"  Scale : {args.scale}x")
    print("=" * 65)

    sr = SRInference(
        args.model,
        device=args.device,
        use_tta=args.tta,
        base_channels=args.base_channels,
        num_residual_blocks=args.num_residual_blocks,
    )

    if args.mode == "image":
        sr.infer_single_image(args.input, args.output)

    elif args.mode == "batch":
        sr.infer_batch(args.input, args.output)

    elif args.mode == "patch":
        sr.infer_patch_based(
            args.input, args.output,
            patch_size=args.patch_size,
            overlap=args.overlap,
        )

    elif args.mode == "video":
        inp = Path(args.input)
        if inp.is_dir():
            sr.infer_video_directory(
                str(inp),
                args.output,
                recursive=args.recursive,
                output_scale=args.scale,
                frame_skip=args.frame_skip,
                max_frames=args.max_frames,
            )
        else:
            sr.infer_video(
                str(inp),
                args.output,
                frame_skip=args.frame_skip,
                max_frames=args.max_frames,
                output_scale=args.scale,
            )

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
