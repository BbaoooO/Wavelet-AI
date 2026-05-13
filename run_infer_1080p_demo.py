import cv2
import torch
import numpy as np
import argparse
from pathlib import Path
from video_super_resolution_1080p import VideoSuperResolution1080p
import time

def main():
    parser = argparse.ArgumentParser(description='Run 1080p SR inference on a single video')
    parser.add_argument('--model', default='models_1080p_full/sr_1080p_best.pth')
    parser.add_argument('--input', default='video_dataset/clip_1.mp4')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    model_path = Path(args.model)
    input_video = Path(args.input)
    out_video = Path(args.output) if args.output else Path('demo_outputs') / f'{input_video.stem}_sr_1080p_full.mp4'
    out_video.parent.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f'Missing model: {model_path}')
    if not input_video.exists():
        raise FileNotFoundError(f'Missing input video: {input_video}')

    model = VideoSuperResolution1080p(in_channels=3, out_channels=3, base_channels=32, num_residual_blocks=4, scale_factor=3)
    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state)
    model.eval()

    dev = torch.device('cpu')
    model.to(dev)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {input_video}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # model scale 3x -> 1080p from 360p
    out_w, out_h = in_w * 3, in_h * 3
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open writer: {out_video}')

    max_frames = None
    idx = 0
    frame_times = []
    start_time = time.time()
    
    with torch.no_grad():
        while cap.isOpened() and (max_frames is None or idx < max_frames):
            frame_start = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(dev)
            
            # Model inference
            out = model(t)
            out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_np = (np.clip(out_np, 0, 1) * 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
            writer.write(out_bgr)
            
            frame_time = time.time() - frame_start
            frame_times.append(frame_time)
            idx += 1
            
            if idx % 10 == 0:
                avg_time = np.mean(frame_times[-10:])
                fps = 1.0 / avg_time if avg_time > 0 else 0
                print(f'  Frame {idx:4d} | {fps:6.2f} FPS | {avg_time*1000:6.1f}ms/frame')

    cap.release()
    writer.release()
    
    total_time = time.time() - start_time
    avg_frame_time = np.mean(frame_times)
    avg_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
    
    print(f'\n{'='*60}')
    print(f'Processing Summary:')
    print(f'{'='*60}')
    print(f'Frames processed: {idx}')
    print(f'Total time: {total_time:.2f}s')
    print(f'Average FPS: {avg_fps:.2f}')
    print(f'Avg time/frame: {avg_frame_time*1000:.1f}ms')
    print(f'Wrote {idx} frames to {out_video}')
    print(f'Output resolution: {out_w}x{out_h}')
    print(f'{'='*60}')


if __name__ == '__main__':
    main()
