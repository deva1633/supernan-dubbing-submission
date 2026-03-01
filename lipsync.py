"""
utils/lipsync.py
─────────────────
Runs Wav2Lip to synchronize lip movements with Hindi audio.

Why Wav2Lip over VideoReTalking?
  - Wav2Lip is simpler to set up locally
  - VideoReTalking produces better full-face results but needs more VRAM
  - On free Colab T4 GPU: Wav2Lip runs in ~2 min for 15s clip
  - We use Wav2Lip_GAN checkpoint (sharper output vs base Wav2Lip)

Setup Required (done once):
  git clone https://github.com/Rudrabha/Wav2Lip
  cd Wav2Lip
  pip install -r requirements.txt
  # Download checkpoint:
  # wav2lip_gan.pth → https://iiitaphyd-my.sharepoint.com/... (see Wav2Lip repo)
  # Place in: Wav2Lip/checkpoints/wav2lip_gan.pth

Face Detection:
  Wav2Lip uses a face detection model (s3fd).
  It's downloaded automatically on first run.

Known Limitation:
  Wav2Lip blurs the mouth region slightly. Fix: apply GFPGAN after.
"""

import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

WAV2LIP_DIR  = Path("Wav2Lip")                           # cloned repo location
WAV2LIP_CKPT = WAV2LIP_DIR / "checkpoints/wav2lip_gan.pth"


def run_wav2lip(video_path: Path, audio_path: Path, output_dir: Path) -> Path:
    """
    Run Wav2Lip inference to generate lip-synced video.

    Args:
        video_path : input video (segment, no audio needed)
        audio_path : Hindi audio aligned to video duration
        output_dir : folder for output

    Returns:
        Path to lip-synced video.
    """
    if not WAV2LIP_DIR.exists():
        raise FileNotFoundError(
            "Wav2Lip repo not found. Run:\n"
            "  git clone https://github.com/Rudrabha/Wav2Lip\n"
            "  cd Wav2Lip && pip install -r requirements.txt"
        )

    if not WAV2LIP_CKPT.exists():
        raise FileNotFoundError(
            f"Wav2Lip checkpoint not found at {WAV2LIP_CKPT}\n"
            "Download wav2lip_gan.pth from the Wav2Lip GitHub releases\n"
            "and place it in Wav2Lip/checkpoints/"
        )

    output_path = output_dir / "lipsynced.mp4"

    cmd = [
        "python", str(WAV2LIP_DIR / "inference.py"),
        "--checkpoint_path", str(WAV2LIP_CKPT),
        "--face",            str(video_path),
        "--audio",           str(audio_path),
        "--outfile",         str(output_path),
        "--pads",            "0", "10", "0", "0",   # top/bottom/left/right padding
        "--resize_factor",   "1",
        "--nosmooth",                                 # disable temporal smoothing for sharper lips
    ]

    log.info("  Running Wav2Lip inference …")
    log.info(f"  Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=False)   # show output live
    if result.returncode != 0:
        raise RuntimeError("Wav2Lip inference failed. Check output above.")

    if not output_path.exists():
        raise FileNotFoundError(f"Wav2Lip did not produce output at {output_path}")

    log.info(f"  → Lip-synced video: {output_path}")
    return output_path
