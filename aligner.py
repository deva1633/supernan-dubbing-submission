"""
utils/aligner.py — Force audio to exactly match video duration
"""

import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def align_audio_duration(audio_path: Path, target_duration: float, work_dir: Path) -> Path:
    import soundfile as sf
    import numpy as np

    data, sr = sf.read(str(audio_path))
    current_duration = len(data) / sr

    log.info(f"  Audio duration : {current_duration:.2f}s")
    log.info(f"  Video duration : {target_duration:.2f}s")

    output_path = work_dir / "hindi_audio_aligned.wav"

    # Calculate exact speed ratio
    ratio = current_duration / target_duration
    log.info(f"  Stretch ratio  : {ratio:.3f}x")

    if ratio == 1.0:
        import shutil
        shutil.copy(audio_path, output_path)
        return output_path

    # Use ffmpeg atempo to stretch/compress audio to EXACTLY match video
    # atempo only supports 0.5–2.0, so we chain filters for extreme ratios
    filters = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r /= 0.5
    filters.append(f"atempo={r:.6f}")
    filter_str = ",".join(filters)

    log.info(f"  Applying ffmpeg atempo filter: {filter_str}")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(audio_path),
        "-filter:a", filter_str,
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg atempo failed:\n{result.stderr}")

    # Final verification — hard trim/pad to EXACT duration
    data, sr = sf.read(str(output_path))
    target_samples = int(target_duration * sr)

    if len(data) > target_samples:
        log.info(f"  Trimming {len(data)/sr:.2f}s -> {target_duration:.2f}s")
        data = data[:target_samples]
    elif len(data) < target_samples:
        pad = target_samples - len(data)
        log.info(f"  Padding {pad/sr:.2f}s of silence at end")
        data = np.pad(data, (0, pad))

    sf.write(str(output_path), data, sr)
    log.info(f"  -> Aligned audio: {output_path} ({len(data)/sr:.2f}s)")
    return output_path