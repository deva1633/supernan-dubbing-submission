"""
utils/enhancer.py
──────────────────
Optional post-processing: restores face quality after Wav2Lip.

Why do we need this?
  Wav2Lip pastes a synthesized mouth region onto the original frame.
  The pasted region can appear slightly blurry or mismatched in lighting.
  GFPGAN (Generative Facial Prior GAN) sharpens faces frame-by-frame.

Alternatives:
  - CodeFormer (better at extreme degradation, slightly slower)
  - Real-ESRGAN  (general upscaling, not face-specific)

This step is optional but HIGHLY recommended for the submission
since Visual Fidelity is 40% of the score.

Setup:
  pip install gfpgan
  # Weights are auto-downloaded on first run (~350MB)
"""

import logging
import subprocess
import shutil
from pathlib import Path

log = logging.getLogger(__name__)


def restore_face(video_path: Path, work_dir: Path) -> Path:
    """
    Apply GFPGAN face restoration frame-by-frame to a video.

    Strategy:
      1. Extract frames as PNG
      2. Run GFPGAN on frame folder
      3. Reassemble video with original audio

    Args:
        video_path : lip-synced video
        work_dir   : working directory

    Returns:
        Path to face-restored video.
    """
    frames_dir   = work_dir / "frames_raw"
    restored_dir = work_dir / "frames_restored"
    frames_dir.mkdir(exist_ok=True)
    restored_dir.mkdir(exist_ok=True)

    # Step A: Extract frames
    log.info("  Extracting frames for GFPGAN …")
    cmd_extract = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-q:v", "1",           # max JPEG quality
        str(frames_dir / "frame_%05d.png"),
    ]
    subprocess.run(cmd_extract, check=True, capture_output=True)
    n_frames = len(list(frames_dir.glob("*.png")))
    log.info(f"  → {n_frames} frames extracted")

    # Step B: Run GFPGAN
    log.info("  Running GFPGAN …")
    try:
        from gfpgan import GFPGANer
        import cv2
        import numpy as np

        restorer = GFPGANer(
            model_path  = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
            upscale     = 1,        # no upscale — keep original resolution
            arch        = "clean",
            channel_multiplier = 2,
            bg_upsampler = None,
        )

        for frame_path in sorted(frames_dir.glob("*.png")):
            img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            _, _, restored = restorer.enhance(
                img,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
            )
            out_path = restored_dir / frame_path.name
            cv2.imwrite(str(out_path), restored)

        log.info(f"  → GFPGAN done on {n_frames} frames")

    except ImportError:
        log.warning("  gfpgan not installed. Skipping face restoration.")
        log.warning("  Install with: pip install gfpgan")
        return video_path

    # Step C: Reassemble video
    log.info("  Reassembling video …")
    output_path = work_dir / "final_restored.mp4"

    # Get FPS from original video
    fps_result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1",
         str(video_path)],
        capture_output=True, text=True
    )
    fps_str = fps_result.stdout.strip()  # e.g. "25/1"
    fps = eval(fps_str) if fps_str else 25

    cmd_reassemble = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(restored_dir / "frame_%05d.png"),
        "-i", str(video_path),    # source for audio
        "-map", "0:v",
        "-map", "1:a",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "slow",
        "-c:a", "copy",
        str(output_path),
    ]
    subprocess.run(cmd_reassemble, check=True)
    log.info(f"  → Face-restored video: {output_path}")
    return output_path
