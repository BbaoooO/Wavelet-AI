"""
Progressive Wavelet Clip Reconstruction
=======================================

Creates a step-by-step reconstruction video for a clip by:
- using a 5-frame temporal window
- decomposing each frame with DWT
- averaging coefficients across the window
- cumulatively adding the strongest wavelet detail coefficients
- rendering each step as a montage panel
- exporting step metadata to JSON

This is a visualization companion for the 1080p wavelet pipeline. It does not
train the model itself; it makes the cumulative wavelet buildup visible frame
by frame and records the cumsum values for review.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import pywt
from tqdm import tqdm


@dataclass(frozen=True)
class WaveletProgressConfig:
    wavelet: str = "db1"
    window_size: int = 5
    ratios: Tuple[float, ...] = (0.0, 0.01, 0.03, 0.07, 0.15, 0.30, 0.50, 0.75, 1.0)
    frame_skip: int = 1
    max_frames: int | None = None
    output_scale: float = 1.0


def parse_ratios(raw: str) -> Tuple[float, ...]:
    values = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        value = float(text)
        if value < 0.0 or value > 1.0:
            raise ValueError("Each ratio must be between 0 and 1.")
        values.append(value)

    if not values:
        raise ValueError("At least one ratio is required.")

    values = sorted(set(values))
    if values[0] != 0.0:
        values.insert(0, 0.0)
    if values[-1] != 1.0:
        values.append(1.0)

    return tuple(values)


def read_video_frames(video_path: Path, frame_skip: int = 1, max_frames: int | None = None) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames: List[np.ndarray] = []
    frame_idx = 0

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)

                if max_frames is not None and len(frames) >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from {video_path}")

    return frames, fps / max(1, frame_skip)


def crop_even_frame(frame_rgb: np.ndarray) -> np.ndarray:
    height, width = frame_rgb.shape[:2]
    even_height = height - (height % 2)
    even_width = width - (width % 2)
    return frame_rgb[:even_height, :even_width]


def resize_frame(frame_rgb: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame_rgb

    height, width = frame_rgb.shape[:2]
    out_width = max(1, round(width * scale))
    out_height = max(1, round(height * scale))
    return cv2.resize(frame_rgb, (out_width, out_height), interpolation=cv2.INTER_CUBIC)


def parse_window_size(raw: int) -> int:
    if raw < 1 or raw % 2 == 0:
        raise ValueError("window_size must be an odd positive number, e.g. 5")
    return raw


def frame_to_coeffs(frame_rgb: np.ndarray, wavelet: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-channel DWT coefficients as (LL, LH, HL, HH)."""
    frame = crop_even_frame(frame_rgb).astype(np.float32) / 255.0
    channels = []

    for channel_idx in range(frame.shape[2]):
        c_a, (c_h, c_v, c_d) = pywt.dwt2(frame[:, :, channel_idx], wavelet)
        channels.append(
            (
                c_a.astype(np.float32),
                c_h.astype(np.float32),
                c_v.astype(np.float32),
                c_d.astype(np.float32),
            )
        )

    ll = np.stack([item[0] for item in channels], axis=0)
    lh = np.stack([item[1] for item in channels], axis=0)
    hl = np.stack([item[2] for item in channels], axis=0)
    hh = np.stack([item[3] for item in channels], axis=0)
    return ll, lh, hl, hh


def average_coeffs(coeffs_list: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ll = np.mean(np.stack([item[0] for item in coeffs_list], axis=0), axis=0)
    lh = np.mean(np.stack([item[1] for item in coeffs_list], axis=0), axis=0)
    hl = np.mean(np.stack([item[2] for item in coeffs_list], axis=0), axis=0)
    hh = np.mean(np.stack([item[3] for item in coeffs_list], axis=0), axis=0)
    return ll, lh, hl, hh


def reconstruct_from_coeffs(coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], wavelet: str) -> np.ndarray:
    ll, lh, hl, hh = coeffs
    channels = []

    for channel_idx in range(ll.shape[0]):
        channel = pywt.idwt2(
            (ll[channel_idx], (lh[channel_idx], hl[channel_idx], hh[channel_idx])),
            wavelet,
        )
        channels.append(channel)

    recon = np.stack(channels, axis=2)
    return np.clip(recon, 0.0, 1.0)


def build_detail_order(detail_coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    detail_flat = np.concatenate([band.reshape(-1) for band in detail_coeffs], axis=0)
    order = np.argsort(np.abs(detail_flat))[::-1]
    return order


def flatten_details(detail_coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return np.concatenate([band.reshape(-1) for band in detail_coeffs], axis=0)


def cumulative_stats(detail_flat: np.ndarray, order: np.ndarray, keep_count: int) -> dict:
    selected = detail_flat[order[:keep_count]] if keep_count > 0 else np.asarray([], dtype=detail_flat.dtype)
    full_abs_sum = float(np.sum(np.abs(detail_flat)))
    full_energy = float(np.sum(detail_flat ** 2))
    cumulative_abs_sum = float(np.sum(np.abs(selected)))
    cumulative_energy = float(np.sum(selected ** 2))

    return {
        "keep_count": int(keep_count),
        "total_coeffs": int(detail_flat.size),
        "cumulative_abs_sum": cumulative_abs_sum,
        "cumulative_energy": cumulative_energy,
        "full_abs_sum": full_abs_sum,
        "full_energy": full_energy,
        "abs_sum_ratio": float(cumulative_abs_sum / full_abs_sum) if full_abs_sum > 0 else 0.0,
        "energy_ratio": float(cumulative_energy / full_energy) if full_energy > 0 else 0.0,
    }


def apply_cumulative_detail_mask(
    detail_coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    order: np.ndarray,
    keep_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = order.size
    keep_count = int(round(total * keep_ratio))

    flat = np.concatenate([band.reshape(-1) for band in detail_coeffs], axis=0)
    masked = np.zeros_like(flat)
    if keep_count > 0:
        masked[order[:keep_count]] = flat[order[:keep_count]]

    size = detail_coeffs[0].size
    lh = masked[:size].reshape(detail_coeffs[0].shape)
    hl = masked[size: size * 2].reshape(detail_coeffs[1].shape)
    hh = masked[size * 2:].reshape(detail_coeffs[2].shape)
    return lh, hl, hh


def reconstruct_cumulative_steps(
    averaged_coeffs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    wavelet: str,
    ratios: Sequence[float],
) -> Tuple[List[np.ndarray], List[str], List[dict]]:
    ll, lh, hl, hh = averaged_coeffs
    detail_coeffs = (lh, hl, hh)
    detail_flat = flatten_details(detail_coeffs)
    detail_order = build_detail_order(detail_coeffs)

    panels: List[np.ndarray] = []
    labels: List[str] = []
    step_stats: List[dict] = []

    zero_detail = (np.zeros_like(lh), np.zeros_like(hl), np.zeros_like(hh))
    base_recon = reconstruct_from_coeffs((ll, zero_detail[0], zero_detail[1], zero_detail[2]), wavelet)
    panels.append(to_uint8_rgb(base_recon))
    labels.append("LL only")
    step_stats.append({
        "ratio": 0.0,
        "step": 0,
        **cumulative_stats(detail_flat, detail_order, 0),
    })

    for step_idx, ratio in enumerate(ratios, start=1):
        keep_count = int(round(detail_flat.size * ratio))
        masked_detail = apply_cumulative_detail_mask(detail_coeffs, detail_order, ratio)
        recon = reconstruct_from_coeffs((ll, masked_detail[0], masked_detail[1], masked_detail[2]), wavelet)
        panels.append(to_uint8_rgb(recon))
        labels.append(f"cumsum {int(round(ratio * 100)):02d}%")
        step_stats.append({
            "ratio": float(ratio),
            "step": int(step_idx),
            **cumulative_stats(detail_flat, detail_order, keep_count),
        })

    return panels, labels, step_stats


def to_uint8_rgb(frame_rgb_float: np.ndarray) -> np.ndarray:
    return np.clip(frame_rgb_float * 255.0, 0, 255).astype(np.uint8)


def put_label(panel_rgb: np.ndarray, label: str) -> np.ndarray:
    panel_bgr = cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(panel_bgr, (0, 0), (panel_bgr.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(
        panel_bgr,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)


def make_montage(panels: Sequence[np.ndarray], labels: Sequence[str], cols: int = 3) -> np.ndarray:
    if len(panels) != len(labels):
        raise ValueError("Panels and labels must have the same length.")

    annotated = [put_label(panel, label) for panel, label in zip(panels, labels)]
    height, width = annotated[0].shape[:2]
    rows = int(np.ceil(len(annotated) / cols))

    blank = np.zeros((height, width, 3), dtype=np.uint8)
    while len(annotated) < rows * cols:
        annotated.append(blank.copy())

    row_images = []
    for row_idx in range(rows):
        start = row_idx * cols
        row = np.concatenate(annotated[start:start + cols], axis=1)
        row_images.append(row)

    return np.concatenate(row_images, axis=0)


def get_window(frames: Sequence[np.ndarray], center_idx: int, window_size: int) -> List[np.ndarray]:
    half = window_size // 2
    indices = []
    max_idx = len(frames) - 1

    for offset in range(-half, half + 1):
        idx = min(max(center_idx + offset, 0), max_idx)
        indices.append(idx)

    return [frames[idx] for idx in indices]


def build_progressive_panels(
    window_frames: Sequence[np.ndarray],
    wavelet: str,
    ratios: Sequence[float],
) -> Tuple[List[np.ndarray], List[str], List[dict]]:
    coeffs_list = [frame_to_coeffs(frame, wavelet) for frame in window_frames]
    averaged = average_coeffs(coeffs_list)

    original = crop_even_frame(window_frames[len(window_frames) // 2])
    original_rgb = resize_frame(original, 1.0)

    cumsum_panels, cumsum_labels, cumsum_stats = reconstruct_cumulative_steps(averaged, wavelet, ratios)
    panels = [original_rgb] + cumsum_panels
    labels = ["original"] + cumsum_labels
    return panels, labels, cumsum_stats


def process_clip(
    input_path: Path,
    output_path: Path,
    json_output_path: Path,
    config: WaveletProgressConfig,
):
    frames, fps = read_video_frames(input_path, frame_skip=config.frame_skip, max_frames=config.max_frames)
    if len(frames) < 1:
        raise ValueError("Not enough frames to process.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample_window = get_window(frames, 0, config.window_size)
    sample_panels, _, _ = build_progressive_panels(sample_window, config.wavelet, config.ratios)
    montage = make_montage(sample_panels, ["" for _ in sample_panels], cols=3)
    height, width = montage.shape[:2]

    if config.output_scale != 1.0:
        width = max(1, round(width * config.output_scale))
        height = max(1, round(height * config.output_scale))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open output writer: {output_path}")

    json_payload = {
        "input": str(input_path),
        "output": str(output_path),
        "wavelet": config.wavelet,
        "window_size": config.window_size,
        "frame_skip": config.frame_skip,
        "max_frames": config.max_frames,
        "ratios": list(config.ratios),
        "frames": [],
    }

    try:
        for center_idx in tqdm(range(len(frames)), desc=f"Wavelet cumsum {input_path.name}"):
            window_frames = get_window(frames, center_idx, config.window_size)
            panels, labels, cumsum_stats = build_progressive_panels(window_frames, config.wavelet, config.ratios)
            montage = make_montage(panels, labels, cols=3)

            if config.output_scale != 1.0:
                montage = cv2.resize(montage, (width, height), interpolation=cv2.INTER_CUBIC)

            writer.write(cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))

            json_payload["frames"].append({
                "center_frame_index": int(center_idx),
                "window_indices": [int(x) for x in range(max(0, center_idx - config.window_size // 2), min(len(frames), center_idx + config.window_size // 2 + 1))],
                "steps": cumsum_stats,
            })
    finally:
        writer.release()

    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    print(f"Saved progressive wavelet clip to: {output_path}")
    print(f"Saved cumsum metadata to: {json_output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Progressive wavelet reconstruction for video clips")
    parser.add_argument("--input", required=True, help="Input video file")
    parser.add_argument("--output", default=None, help="Output video path")
    parser.add_argument("--json_output", default=None, help="JSON metadata output path")
    parser.add_argument("--wavelet", default="db1", help="Wavelet name, e.g. db1, db4")
    parser.add_argument("--window_size", type=int, default=5, help="Temporal window size (default: 5)")
    parser.add_argument("--ratios", default="0.0,0.01,0.03,0.07,0.15,0.30,0.50,0.75,1.0", help="Comma-separated cumulative ratios")
    parser.add_argument("--frame_skip", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max_frames", type=int, default=None, help="Limit number of decoded frames")
    parser.add_argument("--scale", type=float, default=1.0, help="Output montage scale factor")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    parse_window_size(args.window_size)

    config = WaveletProgressConfig(
        wavelet=args.wavelet,
        window_size=args.window_size,
        ratios=parse_ratios(args.ratios),
        frame_skip=max(1, args.frame_skip),
        max_frames=args.max_frames,
        output_scale=args.scale,
    )

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input video: {input_path}")

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(f"{input_path.stem}_wavelet_steps.mp4")

    if args.json_output:
        json_output_path = Path(args.json_output)
    else:
        json_output_path = input_path.with_name(f"{input_path.stem}_wavelet_steps.json")

    print("=" * 72)
    print("Progressive Wavelet Reconstruction")
    print("=" * 72)
    print(f"Input      : {input_path}")
    print(f"Output     : {output_path}")
    print(f"Wavelet    : {config.wavelet}")
    print(f"Window     : {config.window_size} frames")
    print(f"Ratios     : {config.ratios}")
    print(f"Frame skip : {config.frame_skip}")
    print(f"Scale      : {config.output_scale}")
    print(f"JSON      : {json_output_path}")
    print("=" * 72)

    process_clip(input_path, output_path, json_output_path, config)


if __name__ == "__main__":
    main()